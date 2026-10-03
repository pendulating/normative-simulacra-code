"""Does the normative signal survive the SAE bottleneck, read at SPAN level?

The question this settles before any span-level SAE is trained
--------------------------------------------------------------
Every result so far scored SINGLE TOKEN positions, and the one probe that pooled
over spans doubled its null (macro-F1 0.195 vs 0.098, against 0.115 vs 0.091 per
token). So the normative signal is span-level. Two very different things could
follow:

  a. the token dictionary already CARRIES that signal, and we were only reading
     it at the wrong granularity — in which case a span SAE is a refinement, and
     the features that matter can be named today; or
  b. the token dictionary DESTROYS it — 3840 dense dimensions go in, a k=32
     sparse code comes out, and the normative direction is not among the 32 —
     in which case no amount of reading fixes it and a span-level dictionary is
     the only route.

Comparing a probe fitted on span-pooled SAE codes against the same probe fitted
on the span-pooled residual separates them. Same spans, same split, same
classifier; only the representation changes.

The controls
------------
* **shuffled labels**, refitted, for every representation. Macro-F1 against a
  majority baseline is not a null.
* **a random dictionary** — a random projection to the same width with the same
  top-k and the same pooling. This is what says whether a number is about the
  LEARNED dictionary or merely about width and sparsity. Without it, "the SAE
  code scores X" is uninterpretable.
* **bootstrap intervals**, because the held-out set is ~300 spans and a
  point estimate on 300 examples across 10 classes will move.

Run from .venv-sae-cu129.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import warnings
from collections import Counter

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# torch / datasets are imported lazily inside the functions that need them:
# this module also hosts pure helpers (the reps-cache identity and validation)
# that the test suite exercises in environments without the SAE stack.


def collect_spans(token_index, spans, ctx, min_tokens):
    """Each labelled span -> the cached flat positions it covers."""
    groups = {k: g for k, g in token_index.groupby("chunk_key", sort=False)}
    out = []
    for chunk_key, chunk_spans in spans.groupby("chunk_key", sort=False):
        g = groups.get(chunk_key)
        if g is None:
            continue
        starts, ends, flat = g["char_start"].values, g["char_end"].values, g["flat"].values
        for span in chunk_spans.itertuples():
            covered = (starts >= span.char_start) & (ends <= span.char_end)
            if covered.sum() < min_tokens:
                continue
            out.append(
                {
                    "label_id": span.label_id,
                    "book": str(chunk_key).split(":")[0],
                    "flat": flat[covered].astype(np.int64),
                }
            )
    return out


def macro_f1(true, pred, n_classes):
    scores = []
    for c in range(n_classes):
        tp = float(((pred == c) & (true == c)).sum())
        fp = float(((pred == c) & (true != c)).sum())
        fn = float(((pred != c) & (true == c)).sum())
        if tp + fn == 0:
            continue
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn)
        scores.append(0.0 if p + r == 0 else 2 * p * r / (p + r))
    return float(np.mean(scores)) if scores else 0.0


def fit_probe(Xtr, ytr, Xte, yte, n_classes, *, epochs, lr, seed, device,
              boots=200, return_pred=False):
    import torch

    torch.manual_seed(seed)
    model = torch.nn.Linear(Xtr.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    Xtr, ytr = Xtr.to(device), ytr.to(device)
    Xte, yte = Xte.to(device), yte.to(device)
    batch = 4096
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr), device=device)
        for lo in range(0, len(perm), batch):
            idx = perm[lo : lo + batch]
            opt.zero_grad()
            loss_fn(model(Xtr[idx]), ytr[idx]).backward()
            opt.step()
    with torch.no_grad():
        pred = model(Xte).argmax(1).cpu().numpy()
    if return_pred:
        return pred
    true = yte.cpu().numpy()
    point = macro_f1(true, pred, n_classes)
    rng = np.random.default_rng(seed)
    draws = [
        macro_f1(true[i], pred[i], n_classes)
        for i in (rng.integers(0, len(true), len(true)) for _ in range(boots))
    ]
    return point, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def lobo(X, y, books, n_classes, args):
    """Leave-one-book-out. Every span is predicted by a model that never saw its
    book, so the whole labelled set becomes test data instead of 6.7% of it."""
    import torch

    pred = np.zeros(len(y), dtype=np.int64)
    for book in np.unique(books):
        test = books == book
        train = ~test
        if test.sum() == 0 or train.sum() == 0:
            continue
        mu = X[train].mean(0, keepdim=True)
        sd = X[train].std(0, keepdim=True).clamp(min=1e-6)
        Z = (X - mu) / sd
        pred[test] = fit_probe(
            Z[train], y[train], Z[test], y[test], n_classes,
            epochs=args.epochs, lr=args.lr, seed=args.seed, device=args.device,
            boots=0, return_pred=True,
        )
    true = y.numpy()
    point = macro_f1(true, pred, n_classes)
    rng = np.random.default_rng(args.seed)
    draws = [
        macro_f1(true[i], pred[i], n_classes)
        for i in (rng.integers(0, len(true), len(true)) for _ in range(200))
    ]
    return point, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def cache_identity(
    *,
    cache_path,
    token_index_path,
    label_spans_path,
    ontology_path,
    level,
    family,
    min_tokens,
    max_classes,
    min_count,
    sae_specs,
    pooling_params,
) -> str:
    """Fingerprint everything the pooled representations depend on.

    Record count alone used to gate reuse, so rerunning with a different set
    of SAE arms into the same --out silently returned stale numbers (the
    vestigial ``for spec in args.sae: pass`` loop was the tell). The identity
    covers the activation-cache path, the full span-set definition, the SORTED
    SAE spec list (arm order must not matter) and the pooling parameters.
    Paths are hashed rather than file contents: the caches are tens of GB and
    the path is what identifies the corpus in practice.
    """
    payload = json.dumps(
        {
            "cache_path": os.path.abspath(str(cache_path)),
            "token_index_path": os.path.abspath(str(token_index_path)),
            "label_spans_path": os.path.abspath(str(label_spans_path)),
            "ontology_path": os.path.abspath(str(ontology_path)),
            "level": level,
            "family": family,
            "min_tokens": min_tokens,
            "max_classes": max_classes,
            "min_count": min_count,
            "sae_specs": sorted(sae_specs),
            "pooling_params": pooling_params,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_reps_blob(path, *, identity, required_tags, n_records):
    """Return cached pooled representations, or None when the blob is stale.

    Stale means: written by pre-identity code, or built for a different
    activation cache / span definition / SAE arm set / pooling config / span
    count. Stale blobs are rebuilt, never trusted. A blob that MATCHES this
    run's identity yet lacks a requested SAE arm is a different failure —
    corruption or hand-editing — and raises instead of silently dropping the
    arm from the comparison table.
    """
    import torch

    blob = torch.load(path)
    if blob.get("identity") != identity or blob.get("n") != n_records:
        return None
    reps = blob["reps"]
    missing = sorted(t for t in required_tags if f"{t}_mean" not in reps)
    if missing:
        raise ValueError(
            f"pooled-representation cache {path} matches this run's identity "
            f"but is missing SAE arm(s) {missing}; delete the stale file or "
            "pass a different --out/--reps-cache, then rerun"
        )
    return reps


def main() -> int:
    import torch
    from datasets import load_from_disk

    ap = argparse.ArgumentParser()
    for field in ("cache", "token-index", "label-spans", "ontology", "out"):
        ap.add_argument(f"--{field}", required=True)
    ap.add_argument("--sae", action="append", default=[], help="tag=path, repeatable")
    ap.add_argument("--hook", default="model.language_model.layers.25")
    ap.add_argument("--level", default="L3")
    ap.add_argument("--family", default="L3:tp")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--min-tokens", type=int, default=3)
    ap.add_argument("--min-count", type=int, default=100)
    ap.add_argument("--max-classes", type=int, default=10)
    ap.add_argument("--test-books", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--cv",
        default="holdout",
        choices=("holdout", "book"),
        help="book = leave-one-book-out over all 10 labelled books. A single "
        "2-book holdout leaves only ~300 test spans, and at that size the "
        "bootstrap intervals of every representation overlap, so the table "
        "cannot rank anything. LOBO scores every span exactly once, out of "
        "fold, for 4,493 test predictions instead of 301.",
    )
    ap.add_argument("--reps-cache", default="", help="reuse pooled representations")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ds = load_from_disk(args.cache)
    ctx = len(ds[0]["token_ids"])
    token_index = pd.read_parquet(args.token_index)
    token_index = token_index.assign(flat=token_index["row"] * ctx + token_index["pos"])
    spans = pd.read_parquet(args.label_spans)
    spans = spans[spans["level"] == args.level]
    if args.family:
        spans = spans[spans["label_id"].str.startswith(args.family)]
    onto = pd.read_parquet(args.ontology).set_index("label_id")

    records = collect_spans(token_index, spans, ctx, args.min_tokens)
    counts = Counter(r["label_id"] for r in records)
    keep = [
        l for l, c in counts.most_common(args.max_classes)
        if c >= args.min_count and str(onto.loc[l, "label_name"]) != "other"
    ]
    records = [r for r in records if r["label_id"] in keep]
    label_ix = {l: i for i, l in enumerate(keep)}
    books = sorted({r["book"] for r in records})
    stride = max(1, len(books) // args.test_books)
    test_books = set(books[::stride][: args.test_books])
    y = torch.tensor([label_ix[r["label_id"]] for r in records], dtype=torch.long)
    is_test = np.array([r["book"] in test_books for r in records])
    print(
        f"[span] {len(records)} spans | {len(keep)} classes | {len(books)} books | "
        f"test {int(is_test.sum())} spans from {len(test_books)}",
        flush=True,
    )

    # ---- gather the residual for every span's tokens, once ---------------------
    needed = sorted({int(f) // ctx for r in records for f in r["flat"]})
    row_pos = {row: i for i, row in enumerate(needed)}
    d_in = len(ds[0][args.hook][0])
    bank = torch.empty((len(needed), ctx, d_in), dtype=torch.float32)
    for i, row in enumerate(needed):
        bank[i] = torch.tensor(np.asarray(ds[int(row)][args.hook]), dtype=torch.float32)
        if i % 200 == 0:
            print(f"[span] loaded {i}/{len(needed)} rows", flush=True)
    index = [
        torch.tensor(
            [row_pos[int(f) // ctx] * ctx + int(f) % ctx for f in r["flat"]],
            dtype=torch.long,
        )
        for r in records
    ]
    flat_bank = bank.reshape(-1, d_in)

    def pooled_residual():
        return torch.stack([flat_bank[i].mean(0) for i in index])

    def pooled_code(encode, d_sae, how):
        out = torch.zeros(len(index), d_sae)
        for j, idx in enumerate(index):
            x = flat_bank[idx].to(args.device)
            with torch.no_grad():
                f = encode(x)
                thr = f.topk(args.k, dim=-1).values[:, -1:]
                f = torch.where(f >= thr, f, torch.zeros_like(f))
            out[j] = (f.max(0).values if how == "max" else f.mean(0)).cpu()
        return out

    # ---- the reps cache is keyed on WHAT produced the tensors ------------------
    identity = cache_identity(
        cache_path=args.cache,
        token_index_path=args.token_index,
        label_spans_path=args.label_spans,
        ontology_path=args.ontology,
        level=args.level,
        family=args.family,
        min_tokens=args.min_tokens,
        max_classes=args.max_classes,
        min_count=args.min_count,
        sae_specs=args.sae,
        pooling_params={"k": args.k},
    )
    requested_tags = sorted(spec.split("=", 1)[0] for spec in args.sae)

    reps_path = args.reps_cache or os.path.join(args.out, "pooled_reps.pt")
    reps = None
    if os.path.exists(reps_path):
        reps = load_reps_blob(
            reps_path,
            identity=identity,
            required_tags=requested_tags,
            n_records=len(records),
        )
        if reps is not None:
            print(f"[span] reusing pooled representations from {reps_path}", flush=True)
        else:
            print(
                f"[span] {reps_path} was built for a different configuration "
                "(activation cache, span set, SAE arms or pooling) — rebuilding",
                flush=True,
            )
    if reps is None:
        reps = {"resid_mean": pooled_residual()}

        for spec in args.sae:
            tag, path = spec.split("=", 1)
            from sae_lens import SAE

            sae = SAE.load_from_disk(path, device=args.device)
            d_sae = sae.cfg.d_sae
            reps[f"{tag}_mean"] = pooled_code(sae.encode, d_sae, "mean")
            reps[f"{tag}_max"] = pooled_code(sae.encode, d_sae, "max")
            # The control: same width, same k, same pooling, NO learning.
            gen = torch.Generator(device="cpu").manual_seed(args.seed)
            W = (torch.randn(d_in, d_sae, generator=gen) / np.sqrt(d_in)).to(args.device)
            reps[f"{tag}_random"] = pooled_code(lambda x: torch.relu(x @ W), d_sae, "mean")
            del sae
            torch.cuda.empty_cache()
            print(f"[span] encoded {tag} (d_sae={d_sae})", flush=True)

        torch.save({"n": len(records), "identity": identity, "reps": reps}, reps_path)
    return finish(reps, records, keep, y, is_test, onto, args)


def finish(reps, records, keep, y, is_test, onto, args):
    """Fit every representation, with the null and the interval."""
    import torch

    books = np.array([r["book"] for r in records])
    results = []
    for name, X in reps.items():
        row = {"representation": name, "dim": int(X.shape[1])}
        shuffled = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(args.seed))]
        if args.cv == "book":
            row["macro_f1"], row["ci_lo"], row["ci_hi"] = lobo(
                X, y, books, len(keep), args
            )
            row["macro_f1_shuffled"], _, _ = lobo(X, shuffled, books, len(keep), args)
        else:
            mu = X[~is_test].mean(0, keepdim=True)
            sd = X[~is_test].std(0, keepdim=True).clamp(min=1e-6)
            Z = (X - mu) / sd
            row["macro_f1"], row["ci_lo"], row["ci_hi"] = fit_probe(
                Z[~is_test], y[~is_test], Z[is_test], y[is_test], len(keep),
                epochs=args.epochs, lr=args.lr, seed=args.seed, device=args.device,
            )
            row["macro_f1_shuffled"], _, _ = fit_probe(
                Z[~is_test], shuffled[~is_test], Z[is_test], shuffled[is_test], len(keep),
                epochs=args.epochs, lr=args.lr, seed=args.seed, device=args.device,
            )
        row["excess"] = round(row["macro_f1"] - row["macro_f1_shuffled"], 4)
        results.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
        print(
            f"  {name:20s} dim={row['dim']:6d}  macroF1={row['macro_f1']:.4f} "
            f"[{row['ci_lo']:.3f},{row['ci_hi']:.3f}]  shuffled={row['macro_f1_shuffled']:.4f} "
            f"  excess={row['excess']:+.4f}",
            flush=True,
        )

    payload = {
        "level": args.level, "family": args.family, "k": args.k, "cv": args.cv,
        "n_spans": len(records),
        "n_test": len(records) if args.cv == "book" else int(is_test.sum()),
        "classes": [str(onto.loc[l, "label_name"]) for l in keep],
        "results": results,
    }
    with open(os.path.join(args.out, "span_signal_survival.json"), "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nwrote {args.out}/span_signal_survival.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
