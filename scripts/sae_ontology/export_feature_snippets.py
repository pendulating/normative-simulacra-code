"""Turn saved SAE top activations into a judge-ready snippet file.

Why a separate stage
--------------------
The judge only needs TEXT. Splitting the export out means the judging half runs
anywhere — a big GPU node, a commercial API — while the activations stay on the
node-local `/scratch` that holds them. It also means the expensive GPU pass runs
once: `interpret_top_activations.py` already saved `top_val.npy` / `top_pos.npy`,
and this reads those.

The evaluation design
---------------------
Each sampled feature gets three snippet sets, cut from its own top-64:

* **explain** — ranks 0 to N_EXPLAIN-1. What the judge reads to write a
  description.
* **detect positives** — ranks N_EXPLAIN to 63. HELD OUT. The judge never sees
  these while explaining, so a description that only memorises the examples
  cannot score.
* **detect negatives** — random positions in the same corpus. A BatchTopK
  feature fires on about `k / d_sae` of tokens — 0.4% at k=32, d_sae=8192 — so a
  random position is a negative with negligible contamination, and drawing them
  needs no second GPU pass.

Detection rather than full per-token simulation: it measures the same thing
(does the description predict where the feature fires?) at a fraction of the
tokens, and it produces a number with an obvious null — pair a feature's
detection set with ANOTHER feature's description and rerun.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

MARK_OPEN = "«"
MARK_CLOSE = "»"


def snippet_at(
    flat: int,
    by_flat: pd.DataFrame,
    text_of: dict[str, str],
    width: int,
) -> dict[str, str] | None:
    """One marked snippet: the firing token inside its surrounding prose."""
    if flat not in by_flat.index:
        return None
    row = by_flat.loc[flat]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    text = text_of.get(row["chunk_key"], "")
    if not text:
        return None
    start, end = int(row["char_start"]), int(row["char_end"])
    lo, hi = max(0, start - width), min(len(text), end + width)
    marked = (
        text[lo:start] + MARK_OPEN + text[start:end] + MARK_CLOSE + text[end:hi]
    )
    return {
        "text": " ".join(marked.split()),
        "token": text[start:end],
        "chunk_key": str(row["chunk_key"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    for field in ("interpret-dir", "token-index", "chunks", "out"):
        ap.add_argument(f"--{field}", required=True)
    ap.add_argument("--tag", required=True, help="which SAE these came from")
    ap.add_argument("--n-features", type=int, default=150)
    ap.add_argument("--n-explain", type=int, default=16)
    ap.add_argument("--n-detect", type=int, default=6)
    ap.add_argument("--width", type=int, default=220, help="context characters each side")
    ap.add_argument("--min-books", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    tv = np.load(os.path.join(args.interpret_dir, "top_val.npy"))
    tp = np.load(os.path.join(args.interpret_dir, "top_pos.npy"))
    topn, d_sae = tv.shape

    token_index = pd.read_parquet(args.token_index)
    ctx = int(token_index["pos"].max()) + 1
    token_index = token_index.assign(flat=token_index["row"] * ctx + token_index["pos"])
    by_flat = token_index.set_index("flat")
    row_book = (
        token_index[["row", "chunk_key"]]
        .drop_duplicates("row")
        .assign(book=lambda d: d["chunk_key"].str.split(":").str[0])
        .set_index("row")["book"]
    )

    chunks = pd.read_parquet(args.chunks)
    chunks["chunk_key"] = (
        chunks["gutenberg_id"].astype(str) + ":" + chunks["chunk_id"].astype(str)
    )
    text_of = chunks.set_index("chunk_key")["article_text"].to_dict()
    all_flat = token_index["flat"].values

    # ---- which features are worth judging -----------------------------------
    # A feature confined to one or two books detects a passage, not a concept,
    # and asking a judge to name it wastes a call and pollutes the level
    # distribution. Same floor the ontology scoring uses.
    live = []
    for feature in range(d_sae):
        if tv[0, feature] <= 0:
            continue
        rows = tp[:, feature] // ctx
        books = {row_book.get(int(r)) for r in rows if int(r) in row_book.index}
        books.discard(None)
        if len(books) >= args.min_books:
            live.append(feature)
    if not live:
        raise SystemExit("no feature clears the book-spread floor")
    pick = rng.choice(live, min(args.n_features, len(live)), replace=False)
    print(
        f"[export] {args.tag}: {len(live)}/{d_sae} features clear the "
        f">= {args.min_books}-book floor; sampling {len(pick)}",
        flush=True,
    )

    records = []
    for feature in sorted(int(f) for f in pick):
        order = np.argsort(-tv[:, feature])
        ranks = [r for r in order if tv[r, feature] > 0]
        explain, held = ranks[: args.n_explain], ranks[args.n_explain :]
        if len(held) < args.n_detect:
            continue
        explain_snips = [
            s for r in explain
            if (s := snippet_at(int(tp[r, feature]), by_flat, text_of, args.width))
        ]
        # Spread the held-out picks across the remaining ranks rather than
        # taking the strongest — a description should predict the whole tail,
        # not just the next few peaks.
        step = max(1, len(held) // args.n_detect)
        positives = [
            s for r in held[::step][: args.n_detect]
            if (s := snippet_at(int(tp[r, feature]), by_flat, text_of, args.width))
        ]
        negatives = []
        while len(negatives) < args.n_detect:
            s = snippet_at(int(rng.choice(all_flat)), by_flat, text_of, args.width)
            if s:
                negatives.append(s)
        if len(explain_snips) < 4 or len(positives) < 2:
            continue
        items = [{**s, "fires": True} for s in positives] + [
            {**s, "fires": False} for s in negatives
        ]
        order_ix = rng.permutation(len(items))
        records.append(
            {
                "tag": args.tag,
                "feature": feature,
                "d_sae": int(d_sae),
                "peak_activation": float(tv[0, feature]),
                "explain": explain_snips,
                "detect": [items[i] for i in order_ix],
            }
        )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(records, fh, indent=1)
    n_detect = sum(len(r["detect"]) for r in records)
    print(
        f"[export] wrote {len(records)} features, {n_detect} detection items -> {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
