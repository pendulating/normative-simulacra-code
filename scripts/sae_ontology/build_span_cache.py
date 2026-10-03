"""Pool an existing token cache into a SPAN cache, with no model forward.

Why this is cheap
-----------------
The 16M-token activation cache already exists. A span representation is a mean
over consecutive token vectors inside one chunk, so building the span cache is
arithmetic over bytes we already paid for — no Gemma forward pass, no GPU.

The packing trick
-----------------
SAELens reads rows of shape ``(context_size, d_in)`` and flattens them into
training examples. It never uses the fact that positions inside a row are
consecutive TOKENS. So we pack ``SPANS_PER_ROW`` span vectors into each row and
the whole existing pipeline — `train_width_ladder.py`,
`interpret_top_activations.py` — works unchanged, with "token" now meaning
"span". `token_ids` is filled with the span's index, which nothing reads.

Window geometry
---------------
Default 24 tokens, stride 12. The labelled `L3:tp` spans have a median of 25
tokens (n=5,988, mean 40.6, p90 68), so a 24-token window is the size of the
thing the ontology actually labels. 50% overlap so a normative span is unlikely
to be split across two windows with neither containing it.

Windows never cross a chunk boundary: each cache row is already 512 tokens from
one chunk, so windows are cut inside a row.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil

import numpy as np
import pandas as pd

SPANS_PER_ROW = 512


def main() -> int:
    ap = argparse.ArgumentParser()
    for field in ("cache", "token-index", "out"):
        ap.add_argument(f"--{field}", required=True)
    ap.add_argument("--hook", default="model.language_model.layers.25")
    ap.add_argument("--window", type=int, default=24)
    ap.add_argument("--stride", type=int, default=12)
    ap.add_argument("--max-spans", type=int, default=0)
    ap.add_argument("--shard-rows", type=int, default=512)
    args = ap.parse_args()

    from datasets import (
        Array2D, Dataset, Features, Sequence as HFSequence, Value,
        concatenate_datasets, load_from_disk,
    )

    ds = load_from_disk(args.cache)
    ctx = len(ds[0]["token_ids"])
    d_in = len(ds[0][args.hook][0])
    token_index = pd.read_parquet(args.token_index)
    # (row, pos) -> chunk and character span, so a pooled window keeps a
    # character range and stage 7 can still join it to a label.
    by_row = {
        row: g.set_index("pos")[["char_start", "char_end"]]
        for row, g in token_index.groupby("row", sort=False)
    }
    row_chunk = (
        token_index[["row", "chunk_key"]].drop_duplicates("row").set_index("row")["chunk_key"]
    )
    print(f"[span_cache] {len(ds)} rows x {ctx} tokens, d_in={d_in}", flush=True)

    features = Features(
        {
            args.hook: Array2D(shape=(SPANS_PER_ROW, d_in), dtype="float16"),
            "token_ids": HFSequence(Value("int32"), length=SPANS_PER_ROW),
        }
    )
    tmp = f"{args.out}/cache.shards"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)

    buf_vec: list[np.ndarray] = []
    index_rows: list[dict] = []
    shards: list[str] = []
    pending: dict[str, list] = {args.hook: [], "token_ids": []}
    n_spans = 0

    def flush_row() -> None:
        """Pack SPANS_PER_ROW pooled vectors into one cache row."""
        block = np.stack(buf_vec[:SPANS_PER_ROW]).astype(np.float16)
        pending[args.hook].append(block)
        pending["token_ids"].append(list(range(SPANS_PER_ROW)))
        del buf_vec[:SPANS_PER_ROW]

    def flush_shard() -> None:
        if not pending["token_ids"]:
            return
        shard = Dataset.from_dict(dict(pending), features=features)
        path = os.path.join(tmp, f"shard_{len(shards):05d}")
        shard.save_to_disk(path)
        shards.append(path)
        pending[args.hook].clear()
        pending["token_ids"].clear()
        print(f"[span_cache] wrote {path} ({n_spans} spans so far)", flush=True)

    for row in range(len(ds)):
        acts = np.asarray(ds[row][args.hook], dtype=np.float32)
        chars = by_row.get(row)
        if chars is None:
            continue
        chunk_key = row_chunk.get(row)
        for lo in range(0, ctx - args.window + 1, args.stride):
            hi = lo + args.window
            present = [p for p in range(lo, hi) if p in chars.index]
            if len(present) < args.window // 2:
                continue
            buf_vec.append(acts[lo:hi].mean(0))
            index_rows.append(
                {
                    "row": n_spans // SPANS_PER_ROW,
                    "pos": n_spans % SPANS_PER_ROW,
                    "chunk_key": chunk_key,
                    "char_start": int(chars.loc[present, "char_start"].min()),
                    "char_end": int(chars.loc[present, "char_end"].max()),
                    "src_row": row,
                    "tok_lo": lo,
                }
            )
            n_spans += 1
            if len(buf_vec) >= SPANS_PER_ROW:
                flush_row()
                if len(pending["token_ids"]) >= args.shard_rows:
                    flush_shard()
        if args.max_spans and n_spans >= args.max_spans:
            break
        if row % 2000 == 0:
            print(f"[span_cache] row {row}/{len(ds)} spans={n_spans}", flush=True)

    # A partial final row is dropped rather than padded: padded rows would put
    # meaningless vectors into the SAE's training distribution.
    dropped = len(buf_vec)
    flush_shard()
    index_rows = index_rows[: (n_spans - dropped)]

    cache_path = f"{args.out}/cache"
    shutil.rmtree(cache_path, ignore_errors=True)
    if len(shards) == 1:
        shutil.move(shards[0], cache_path)
    else:
        concatenate_datasets([load_from_disk(p) for p in shards]).save_to_disk(cache_path)
    shutil.rmtree(tmp, ignore_errors=True)
    pd.DataFrame(index_rows).to_parquet(f"{args.out}/span_index.parquet", index=False)

    stats = {
        "source_cache": args.cache,
        "window": args.window,
        "stride": args.stride,
        "spans_per_row": SPANS_PER_ROW,
        "spans": len(index_rows),
        "dropped_partial_row": dropped,
        "d_in": d_in,
    }
    with open(f"{args.out}/span_cache_stats.json", "w") as fh:
        json.dump(stats, fh, indent=2)
    print(f"[span_cache] {json.dumps(stats)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
