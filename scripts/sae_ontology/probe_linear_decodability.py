"""Is the ontology in the residual stream at all? A linear probe says.

Why this exists
---------------
The width ladder can only find what layer 25 carries. If a linear probe cannot
read a transmission principle off the residual stream, then no SAE of any width
will either, and a null ladder is a fact about the representation rather than
about the dictionary. This is the ceiling the ladder is measured against.

The probe is deliberately generous where the SAE is not: it is supervised, it is
dense, and it sees the label. If it also fails, the labels or the layer are the
problem.

Design
------
* **Split by BOOK.** Train on 90 books, test on 10. A position-level split would
  put neighbouring tokens of one sentence on both sides.
* **Macro-F1 against a majority baseline.** Accuracy is meaningless here — one
  label covers most positions, so predicting it always looks strong.
* **One label family at a time.** `L3:tp` (transmission principle) is the
  cleanest: a fixed extraction vocabulary, no clustering applied to it.

Run from .venv-sae-cu129.
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from collections import Counter

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from datasets import load_from_disk


def main() -> int:
    ap = argparse.ArgumentParser()
    for field in ("cache", "token-index", "label-spans", "ontology", "out"):
        ap.add_argument(f"--{field}", required=True)
    ap.add_argument("--hook", default="model.language_model.layers.25")
    ap.add_argument("--level", default="L3", help="ontology level to decode")
    ap.add_argument(
        "--family",
        default="",
        help="label_id prefix, e.g. L3:tp. ⚠️ ALWAYS set this for L3 — the level "
        "holds two families and only L3:tp is a fixed cross-book vocabulary. "
        "L3:attr is free text and some of its labels name one book's characters, "
        "so a book-split test on it is unanswerable by construction.",
    )
    ap.add_argument(
        "--test-books",
        type=int,
        default=2,
        help="how many books to hold out. ⚠️ the labelled corpus is only 10 books "
        "wide, so this is a coarse split and the test set is small.",
    )
    ap.add_argument(
        "--pool",
        default="token",
        choices=("token", "span"),
        help="token: one example per labelled token. span: one example per "
        "labelled SPAN, activations mean-pooled over it. ⚠️ token is weakly "
        "powered BY CONSTRUCTION — a label covers a ~30-token span and most of "
        "those tokens carry none of the information, so the ceiling it measures "
        "is partly an artefact of the unit, not of the layer.",
    )
    ap.add_argument("--min-count", type=int, default=200, help="drop rarer labels")
    ap.add_argument("--max-classes", type=int, default=15)
    ap.add_argument("--max-positions", type=int, default=200_000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--shuffle-labels",
        action="store_true",
        help="THE control. Permute the labels and refit. Macro-F1 against a "
        "MAJORITY baseline is not a null — majority predicts one class, so its "
        "macro-F1 is near zero by construction and any probe beats it. The "
        "shuffled-label fit is what says whether 0.115 means anything.",
    )
    ap.add_argument("--device", default="cuda",
                    help="cpu keeps this off a GPU that is busy training")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    ds = load_from_disk(args.cache)
    ctx = len(ds[0]["token_ids"])
    token_index = pd.read_parquet(args.token_index)
    spans = pd.read_parquet(args.label_spans)
    onto = pd.read_parquet(args.ontology).set_index("label_id")

    spans = spans[spans["level"] == args.level]
    if args.family:
        spans = spans[spans["label_id"].str.startswith(args.family)]
    if spans.empty:
        raise SystemExit(f"no spans at level {args.level} family {args.family!r}")

    # ---- one label per position: the rarest covering label ---------------------
    # Rarest rather than first, because a position covered by both a common and a
    # rare label is more informative as the rare one, and because "first" would
    # depend on span order in the parquet.
    token_index = token_index.assign(flat=token_index["row"] * ctx + token_index["pos"])
    groups = {k: g for k, g in token_index.groupby("chunk_key", sort=False)}
    freq = Counter(spans["label_id"])
    best: dict[int, tuple[int, str]] = {}
    for chunk_key, chunk_spans in spans.groupby("chunk_key", sort=False):
        g = groups.get(chunk_key)
        if g is None:
            continue
        starts, ends, flat = g["char_start"].values, g["char_end"].values, g["flat"].values
        for span in chunk_spans.itertuples():
            covered = (starts >= span.char_start) & (ends <= span.char_end)
            if not covered.any():
                continue
            rank = freq[span.label_id]
            for p in flat[covered]:
                p = int(p)
                if p not in best or rank < best[p][0]:
                    best[p] = (rank, span.label_id)

    if args.pool == "span":
        # One example per span: the positions it covers, to be mean-pooled.
        groups_out, labels_out = [], []
        for chunk_key, chunk_spans in spans.groupby("chunk_key", sort=False):
            g = groups.get(chunk_key)
            if g is None:
                continue
            starts, ends, flat = g["char_start"].values, g["char_end"].values, g["flat"].values
            for span in chunk_spans.itertuples():
                covered = (starts >= span.char_start) & (ends <= span.char_end)
                if covered.sum() < 3:
                    continue
                groups_out.append(flat[covered].astype(np.int64))
                labels_out.append(span.label_id)
        spans_pos = groups_out
        positions = np.array([g[0] for g in groups_out], dtype=np.int64)
        labels = np.array(labels_out)
    else:
        spans_pos = None
        positions = np.fromiter(best.keys(), dtype=np.int64)
        labels = np.array([best[int(p)][1] for p in positions])
    counts = Counter(labels)
    keep_labels = [
        label
        for label, c in counts.most_common(args.max_classes)
        if c >= args.min_count and str(onto.loc[label, "label_name"]) != "other"
    ]
    mask = np.isin(labels, keep_labels)
    positions, labels = positions[mask], labels[mask]
    if spans_pos is not None:
        spans_pos = [g for g, keep in zip(spans_pos, mask) if keep]
    if len(keep_labels) < 2:
        raise SystemExit(f"only {len(keep_labels)} usable classes at {args.level}")

    # ---- book split ------------------------------------------------------------
    row_book = (
        token_index[["row", "chunk_key"]]
        .drop_duplicates("row")
        .assign(book=lambda d: d["chunk_key"].str.split(":").str[0])
        .set_index("row")["book"]
    )
    book_of = row_book.reindex(positions // ctx).values
    books = sorted(pd.unique(book_of))
    if len(books) <= args.test_books:
        raise SystemExit(f"only {len(books)} books carry these labels — cannot split")
    stride = max(1, len(books) // args.test_books)
    test_books = set(books[::stride][: args.test_books])
    is_test = np.array([b in test_books for b in book_of])

    if len(positions) > args.max_positions:
        pick = rng.choice(len(positions), args.max_positions, replace=False)
        positions, labels, is_test = positions[pick], labels[pick], is_test[pick]
        if spans_pos is not None:
            spans_pos = [spans_pos[i] for i in pick]

    order = np.argsort(positions)
    positions, labels, is_test = positions[order], labels[order], is_test[order]
    if spans_pos is not None:
        spans_pos = [spans_pos[i] for i in order]
    label_ix = {label: i for i, label in enumerate(keep_labels)}
    if args.shuffle_labels:
        labels = labels[rng.permutation(len(labels))]
    y = torch.tensor([label_ix[l] for l in labels], dtype=torch.long)
    print(
        f"[probe] level {args.level} | {len(keep_labels)} classes | "
        f"{len(positions)} positions | test {int(is_test.sum())} from "
        f"{len(test_books)} books",
        flush=True,
    )

    # ---- gather the activations for those positions ----------------------------
    d_in = len(ds[0][args.hook][0])
    X = torch.zeros((len(positions), d_in), dtype=torch.float32)
    units = spans_pos if spans_pos is not None else [np.array([p]) for p in positions]
    # Group the work by cache row so each row is decoded once. A span can
    # straddle rows, so a row contributes to several examples.
    by_row: dict[int, list[tuple[int, np.ndarray]]] = {}
    for i, flats in enumerate(units):
        for row in np.unique(flats // ctx):
            by_row.setdefault(int(row), []).append((i, flats[flats // ctx == row]))
    counts_per_example = np.array([len(f) for f in units], dtype=np.float32)
    done = 0
    for row, entries in by_row.items():
        acts = torch.tensor(np.asarray(ds[int(row)][args.hook]), dtype=torch.float32)
        for i, flats in entries:
            X[i] += acts[flats % ctx].sum(0)
        done += 1
        if done % 500 == 0:
            print(f"[probe] decoded {done}/{len(by_row)} rows", flush=True)
    X /= torch.tensor(counts_per_example).unsqueeze(1)

    train, test = ~is_test, is_test
    mu = X[train].mean(0, keepdim=True)
    sd = X[train].std(0, keepdim=True).clamp(min=1e-6)
    X = (X - mu) / sd

    dev = args.device
    Xtr, ytr = X[train].to(dev), y[train].to(dev)
    Xte, yte = X[test].to(dev), y[test].to(dev)
    model = torch.nn.Linear(d_in, len(keep_labels)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    batch = 8192
    for epoch in range(args.epochs):
        perm = torch.randperm(len(Xtr), device=dev)
        total = 0.0
        for lo in range(0, len(perm), batch):
            idx = perm[lo : lo + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(f"[probe] epoch {epoch:3d} train loss {total / len(perm):.4f}", flush=True)

    with torch.no_grad():
        pred = model(Xte).argmax(1)

    def macro_f1(true: torch.Tensor, guess: torch.Tensor, n_classes: int) -> float:
        scores = []
        for c in range(n_classes):
            tp = float(((guess == c) & (true == c)).sum())
            fp = float(((guess == c) & (true != c)).sum())
            fn = float(((guess != c) & (true == c)).sum())
            if tp + fn == 0:
                continue
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn)
            scores.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
        return float(np.mean(scores)) if scores else 0.0

    n_classes = len(keep_labels)
    majority = int(torch.bincount(ytr, minlength=n_classes).argmax())
    baseline = torch.full_like(yte, majority)
    result = {
        "level": args.level,
        "family": args.family,
        "pool": args.pool,
        "shuffled_labels": bool(args.shuffle_labels),
        "classes": [str(onto.loc[l, "label_name"]) for l in keep_labels],
        "n_train": int(train.sum()),
        "n_test": int(test.sum()),
        "accuracy": round(float((pred == yte).float().mean()), 4),
        "macro_f1": round(macro_f1(yte, pred, n_classes), 4),
        "majority_accuracy": round(float((baseline == yte).float().mean()), 4),
        "majority_macro_f1": round(macro_f1(yte, baseline, n_classes), 4),
    }
    print("\n" + json.dumps(result, indent=2))
    with open(os.path.join(args.out, f"linear_probe_{args.level}{args.family.replace(':', '_')}_{args.pool}"
        f"{'_shuffled' if args.shuffle_labels else ''}.json"), "w") as fh:
        json.dump(result, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
