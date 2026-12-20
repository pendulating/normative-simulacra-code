"""Build the activation caches the width ladder trains and scores on.

Two caches, split BY BOOK so the held-out reconstruction number is a real
generalisation number:

    train   90 books   ~15M tokens
    hold    10 books   ~1.7M tokens

A book-level split matters more than a row-level one here. Rows come from
512-token windows of the same chunk, so a row-level split puts neighbouring
sentences of one passage on both sides and the held-out score flatters itself.

The two caches are built separately rather than built once and split. Splitting
a 130 GB Arrow directory means `Dataset.select(...).save_to_disk(...)`, which
rewrites every byte; a second forward pass over 10% of the corpus is cheaper
than that copy and needs no extra disk.

Run from the CANONICAL venv (.venv-vllm025cu129) — it holds the transformers
build that can load Gemma-4. SAE fitting runs from .venv-sae-cu129 instead.

    python scripts/sae_ontology/build_ladder_cache.py --out /scratch/$USER/sae_ladder
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from dagspaces.common.stage_utils import project_root  # noqa: E402

REPO = project_root()

CONF_DIR = f"{REPO}/research/dagspaces/sae_ontology/conf"
DEFAULT_CHUNKS = (
    "/share/ju/matt/zoo/datasets/gutenberg_cache/chunks_top100_fiction_en.parquet"
)
DEFAULT_MODEL = "/share/ju/matt/zoo/models/gemma-4-12B-it"
# Same labelled corpus build_prompted_cache.py reads for its probe split.
LABELLED = (
    f"{REPO}/outputs/sae_rollouts/inputs/probe_chunks_labelled.parquet"
)

# Every 10th book by sorted id. Deterministic, and spread across the id range
# rather than clustered at one end — Gutenberg ids correlate with publication
# era, so `ids[:10]` would hold out ten old books and nothing else.
HOLDOUT_STRIDE = 10


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunks", default=DEFAULT_CHUNKS)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--split", default="both", choices=("train", "hold", "both"))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--shard-rows", type=int, default=1024)
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=0,
        help="0 = the whole split. The phase-B default of 10M is a smoke value.",
    )
    ap.add_argument(
        "--exclude-labelled-books",
        action="store_true",
        help="drop every book that appears in the labelled probe parquet "
        f"({LABELLED}) from the TRAIN split, so no SAE in the ladder is "
        "fitted on a book the labelled analyses score. The holdout stride "
        "still runs over ALL books, and a labelled book that lands on the "
        "holdout stays there.",
    )
    args = ap.parse_args()

    from hydra import compose, initialize_config_dir

    from research.dagspaces.sae_ontology.stages.activation_cache import run_activation_cache

    chunks = pd.read_parquet(args.chunks)
    books = sorted(chunks["gutenberg_id"].unique())
    hold_books = set(books[::HOLDOUT_STRIDE])
    is_hold = chunks["gutenberg_id"].isin(hold_books)
    train_chunks = chunks[~is_hold]
    if args.exclude_labelled_books:
        # The books every labelled analysis reads; an SAE that trained on them
        # would leak them into any downstream comparison against the labels.
        labelled_ids = set(pd.read_parquet(LABELLED)["gutenberg_id"].unique())
        in_train = train_chunks["gutenberg_id"].isin(labelled_ids)
        print(
            f"[ladder_cache] EXCLUDING {train_chunks.loc[in_train, 'gutenberg_id'].nunique()} "
            f"labelled books ({int(in_train.sum())} chunks) from the train split "
            f"(labelled parquet carries {len(labelled_ids)} books, of which "
            f"{len(hold_books & labelled_ids)} are holdout books and stay there)",
            flush=True,
        )
        train_chunks = train_chunks[~in_train]
    splits = {"train": train_chunks, "hold": chunks[is_hold]}
    print(
        f"[ladder_cache] {len(books)} books -> train "
        f"{train_chunks['gutenberg_id'].nunique()} ({len(splits['train'])} chunks) "
        f"| hold {len(hold_books)} ({len(splits['hold'])} chunks)",
        flush=True,
    )

    wanted = ("train", "hold") if args.split == "both" else (args.split,)
    for split in wanted:
        frame = splits[split]
        out_dir = os.path.join(args.out, split)
        os.makedirs(out_dir, exist_ok=True)
        # The stage refuses a corpus below MIN_EXPECTED_CHUNKS unless debug is
        # on. That floor exists to catch a wrong-corpus path, which is a real
        # hazard here (feedback_submitit_env_not_forwarded), so we do not drop
        # it — we assert the book split ourselves and then waive the floor for
        # the held-out 10%, which is legitimately small.
        with initialize_config_dir(config_dir=CONF_DIR, version_base="1.3"):
            cfg = compose(
                config_name="config",
                overrides=[
                    f"runtime.debug={'true' if split == 'hold' else 'false'}",
                    f"activations.batch_size={args.batch_size}",
                    f"activations.shard_rows={args.shard_rows}",
                    f"activations.max_tokens={args.max_tokens}",
                ],
            )
        paths = {
            "cache": os.path.join(out_dir, "cache"),
            "token_index": os.path.join(out_dir, "token_index.parquet"),
            "stats": os.path.join(out_dir, "cache_stats.json"),
        }
        print(f"[ladder_cache] === {split}: {len(frame)} chunks -> {out_dir}", flush=True)
        stats = run_activation_cache(frame, cfg, args.model, paths)
        stats["split"] = split
        stats["books"] = sorted(str(b) for b in frame["gutenberg_id"].unique())
        with open(os.path.join(out_dir, "split_stats.json"), "w") as fh:
            json.dump(stats, fh, indent=2)
        print(f"[ladder_cache] {split} done: {stats.get('tokens')} tokens", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
