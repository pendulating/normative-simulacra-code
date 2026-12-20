"""Cache activations from the model READING a chunk under the CI instruction.

Why this and not the prose cache, and not rollouts
--------------------------------------------------
2026-08-21 (`wiki/sae_ontology/2026-08-20_rollout_turn.md` section 6) measured
three ways of putting the same 1,063 chunks through the same model, and probed
each with the same leave-one-book-out classifier:

    raw chunk, no task        macro-F1 flat with depth   (+0.006 over 25 layers)
    chunk + CI instruction    RISES                      (+0.075, 0.227 at L25)
    the model's own argument  rises                      (+0.049, 0.234 at L25)

A paired bootstrap puts `rollout` minus `prompt` at **+0.003 (ns) at layer 21
and +0.007 (ns) at layer 25**. Generating a full argument buys nothing at depth
that the instruction in context does not already buy. So this script caches the
cheap half: one forward pass per chunk, no generation.

That matters for scale. Rollouts cost ~820 generated tokens per chunk and a GPU
hour bought 1,135 of them. A prompted forward pass is one pass over the corpus,
so the full 90-book fit split is reachable.

⚠️ Only CHUNK positions are cached
-----------------------------------
The CI instruction is a constant PREFIX. Under causal masking its activations
are therefore bit-identical for every chunk in the corpus. Caching them would
hand the SAE a large block of exactly repeated vectors to spend features on,
and would tell us nothing — so those positions are dropped, and the script
ASSERTS the prefix really is constant rather than trusting the argument.

What the chunk positions carry is the chunk, read while the CI task is in
context. That is the thing that made depth informative.

⚠️ Offsets are chunk-relative
------------------------------
`token_index.parquet` records `char_start` / `char_end` **into the chunk text**,
not into the rendered prompt, and `chunk_key` is the real composite key. So
`label_spans.parquet` from phase B joins against this cache with no change, and
`interpret_top_activations.py` works unmodified.

Run from the CANONICAL venv (.venv-vllm025cu129).

    python scripts/sae_ontology/build_prompted_cache.py \\
        --split probe --out /scratch/$USER/sae_prompted
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from dagspaces.common.stage_utils import project_root  # noqa: E402

REPO = project_root()

from research.dagspaces.sae_ontology.keys import chunk_key_series  # noqa: E402
from research.dagspaces.sae_ontology.stages.activation_cache import (  # noqa: E402
    truncate_to_hooked_layer,
)

MODEL_DIR = "/share/ju/matt/zoo/models/gemma-4-12B-it"
HOOK_TEMPLATE = "model.language_model.layers.{layer}"
PROMPT_YAML = (
    f"{REPO}/dagspaces/grpo_training/conf/prompt/ci_extraction.yaml"
)
TOP100 = (
    "/share/ju/matt/zoo/datasets/gutenberg_cache/chunks_top100_fiction_en.parquet"
)
LABELLED = (
    f"{REPO}/outputs/sae_rollouts/inputs/probe_chunks_labelled.parquet"
)
# Must match build_ladder_cache.py, or the "held-out" split is not held out.
HOLDOUT_STRIDE = 10


def load_template(path: str) -> str:
    from omegaconf import OmegaConf

    node = OmegaConf.load(path)
    instruction = str(node.get("instruction", "")).strip()
    template = str(node.get("prompt_template", "{{instruction}}\n\n{{chunk_text}}"))
    return template.replace("{{instruction}}", instruction)


def select_chunks(split: str, limit: int, exclude_labelled: bool = False) -> pd.DataFrame:
    """The three corpora, split BY BOOK exactly as the prose ladder splits them."""
    if split == "probe":
        frame = pd.read_parquet(LABELLED)
    else:
        chunks = pd.read_parquet(TOP100)
        books = sorted(chunks["gutenberg_id"].unique())
        hold = set(books[::HOLDOUT_STRIDE])
        keep = chunks["gutenberg_id"].isin(hold)
        frame = chunks[keep] if split == "hold" else chunks[~keep]
        if exclude_labelled and split == "train":
            # The books every labelled analysis reads; an SAE that trained on
            # them would leak them into any downstream comparison against the
            # labels. Mirrors build_ladder_cache.py --exclude-labelled-books.
            labelled_ids = set(pd.read_parquet(LABELLED)["gutenberg_id"].unique())
            in_train = frame["gutenberg_id"].isin(labelled_ids)
            print(
                f"[prompted] EXCLUDING {frame.loc[in_train, 'gutenberg_id'].nunique()} "
                f"labelled books ({int(in_train.sum())} chunks) from the train split "
                f"(labelled parquet carries {len(labelled_ids)} books, of which "
                f"{len(hold & labelled_ids)} are holdout books and stay there)",
                flush=True,
            )
            frame = frame[~in_train]
    if "chunk_key" not in frame.columns:
        frame = frame.assign(chunk_key=chunk_key_series(frame))
    if limit:
        frame = frame.head(limit)
    return frame.reset_index(drop=True)


def build_sequences(frame, tokenizer, template, max_len):
    """One prompted sequence per chunk, with the chunk's own token span marked.

    Returns the sequences and a counters dict. Nothing is dropped silently.
    """
    seqs, counters = [], {
        "chunks": 0,
        "empty": 0,
        "too_long": 0,
        "no_locate": 0,
        # A token can cover the END of the instruction and the START of the
        # chunk at once. It has no clean chunk-relative span, so it is dropped
        # — but it is COUNTED, because this dagspace does not drop silently
        # (see ontology_build.py). On real Gemma tokenisation this is normally
        # 0-2 tokens per chunk.
        "boundary_dropped": 0,
    }
    prefix_seen = None
    for rec in frame.to_dict("records"):
        counters["chunks"] += 1
        chunk_text = str(rec.get("article_text") or "")
        if not chunk_text.strip():
            counters["empty"] += 1
            continue
        content = template.replace("{{chunk_text}}", chunk_text)
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        # rfind, not find: the instruction talks about passages, and a short
        # chunk could in principle collide with it. The chunk is the LAST
        # occurrence by construction.
        off = prompt_text.rfind(chunk_text)
        if off < 0:
            # The chat template mangled the text (escaping, normalisation).
            counters["no_locate"] += 1
            continue

        # ⚠️ The instruction prefix must be byte-identical across the corpus,
        # or "constant prefix" is false and dropping those positions would be
        # dropping something that varies.
        if prefix_seen is None:
            prefix_seen = prompt_text[:off]
        elif prompt_text[:off] != prefix_seen:
            raise SystemExit(
                "the rendered prefix is NOT constant across chunks — the "
                "causal-masking argument for dropping prefix positions fails"
            )

        enc = tokenizer(prompt_text, add_special_tokens=False,
                        return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        if len(ids) > max_len:
            counters["too_long"] += 1
            continue
        hi = off + len(chunk_text)
        keep = []
        for i, (start, end) in enumerate(enc["offset_mapping"]):
            if end <= start:
                continue  # the fast tokenizer emits (0, 0) for sourceless tokens
            if start >= off and end <= hi:
                keep.append((i, start - off, end - off))
            elif end > off and start < hi:
                # Straddles a chunk boundary. Kept spans must round-trip
                # EXACTLY against the chunk text, and this one cannot.
                counters["boundary_dropped"] += 1
        if not keep:
            counters["no_locate"] += 1
            continue
        seqs.append({"ids": ids, "keep": keep, "chunk_key": str(rec["chunk_key"])})
    return seqs, counters


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="probe", choices=("probe", "train", "hold"))
    ap.add_argument("--model", default=MODEL_DIR)
    ap.add_argument("--prompt", default=PROMPT_YAML)
    ap.add_argument("--layer", type=int, default=25)
    ap.add_argument("--context-size", type=int, default=512)
    ap.add_argument("--shard-rows", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=0)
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

    import torch
    from datasets import Array2D, Dataset, Features, Sequence as HFSequence, Value
    from datasets import concatenate_datasets, load_from_disk
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = os.path.join(args.out, args.split)
    os.makedirs(out_dir, exist_ok=True)
    hook_name = HOOK_TEMPLATE.format(layer=args.layer)
    ctx = args.context_size

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError("a fast tokenizer is required for character offsets")
    template = load_template(args.prompt)

    frame = select_chunks(args.split, args.limit, exclude_labelled=args.exclude_labelled_books)
    seqs, counters = build_sequences(frame, tokenizer, template, args.max_len)
    if not seqs:
        raise SystemExit("no sequences built")
    n_keep = sum(len(s["keep"]) for s in seqs)
    n_fwd = sum(len(s["ids"]) for s in seqs)
    print(
        f"[prompted] split={args.split} {len(seqs)} sequences | {n_fwd} tokens "
        f"forward, {n_keep} cached ({100 * n_keep / n_fwd:.0f}% — the rest is "
        f"the constant instruction) | dropped {counters}",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, trust_remote_code=True
    )
    model.eval()
    tower, _ = truncate_to_hooked_layer(model, args.layer)
    tower.to("cuda" if torch.cuda.is_available() else "cpu")
    d_in = int(model.config.text_config.hidden_size)

    captured: dict[str, object] = {}

    def _hook(_m, _a, output):
        captured["h"] = output[0] if isinstance(output, tuple) else output

    handle = model.get_submodule(hook_name).register_forward_hook(_hook)

    # ⚠️ Do NOT accumulate every activation and pack afterwards. The train split
    # is ~18.6M cached positions, which at 3,840 float16 dims is ~143 GB —
    # enough to take down a shared node. Positions drain into fixed-width rows
    # as soon as `ctx` of them exist, and rows flush to a shard every
    # `shard_rows`, so live activation memory is bounded by one shard.
    features = Features(
        {
            hook_name: Array2D(shape=(ctx, d_in), dtype="float16"),
            "token_ids": HFSequence(Value("int32"), length=ctx),
        }
    )
    tmp = os.path.join(out_dir, "cache.shards")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    buffer: dict[str, list] = {hook_name: [], "token_ids": []}
    shard_paths: list[str] = []
    pend_acts: list[np.ndarray] = []
    pend_ids: list[int] = []
    pend_prov: list[tuple[str, int, int]] = []
    # Columnar, not a list of dicts — 18.6M dicts costs several GB by itself.
    idx_row: list[int] = []
    idx_pos: list[int] = []
    idx_key: list[str] = []
    idx_start: list[int] = []
    idx_end: list[int] = []
    state = {"rows": 0, "cached": 0}

    def flush() -> None:
        if not buffer["token_ids"]:
            return
        path = os.path.join(tmp, f"shard_{len(shard_paths):05d}")
        Dataset.from_dict(dict(buffer), features=features).save_to_disk(path)
        shard_paths.append(path)
        buffer[hook_name].clear()
        buffer["token_ids"].clear()
        print(
            f"[prompted] shard {len(shard_paths)} written ({state['rows']} rows)",
            flush=True,
        )

    def drain() -> None:
        while len(pend_acts) >= ctx:
            buffer[hook_name].append(np.stack(pend_acts[:ctx]))
            buffer["token_ids"].append(list(pend_ids[:ctx]))
            for pos in range(ctx):
                key, cs, ce = pend_prov[pos]
                idx_row.append(state["rows"])
                idx_pos.append(pos)
                idx_key.append(key)
                idx_start.append(cs)
                idx_end.append(ce)
            del pend_acts[:ctx]
            del pend_ids[:ctx]
            del pend_prov[:ctx]
            state["rows"] += 1
            if len(buffer["token_ids"]) >= args.shard_rows:
                flush()

    pad_id = tokenizer.pad_token_id or 0
    started = time.time()
    with torch.inference_mode():
        for lo in range(0, len(seqs), args.batch_size):
            batch = seqs[lo : lo + args.batch_size]
            width = max(len(s["ids"]) for s in batch)
            input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
            attention = torch.zeros((len(batch), width), dtype=torch.long)
            for i, s in enumerate(batch):
                input_ids[i, : len(s["ids"])] = torch.tensor(s["ids"])
                attention[i, : len(s["ids"])] = 1
            device = next(tower.parameters()).device
            captured.clear()
            tower(
                input_ids=input_ids.to(device),
                attention_mask=attention.to(device),
                use_cache=False,
            )
            hidden = captured["h"].to(torch.float16).cpu().numpy()
            for i, s in enumerate(batch):
                for pos, char_start, char_end in s["keep"]:
                    pend_acts.append(hidden[i, pos])
                    pend_ids.append(s["ids"][pos])
                    pend_prov.append((s["chunk_key"], char_start, char_end))
                state["cached"] += len(s["keep"])
            drain()
            if (lo // args.batch_size) % 25 == 0:
                done = lo + len(batch)
                rate = done / max(time.time() - started, 1e-6)
                print(f"[prompted] {done}/{len(seqs)} seqs  {rate:.1f}/s", flush=True)
    handle.remove()
    forward_seconds = time.time() - started
    flush()
    dropped_tail = len(pend_acts)
    if state["rows"] == 0:
        raise SystemExit(f"only {state['cached']} positions — fewer than one row")

    cache_path = os.path.join(out_dir, "cache")
    shutil.rmtree(cache_path, ignore_errors=True)
    if len(shard_paths) == 1:
        shutil.move(shard_paths[0], cache_path)
    else:
        concatenate_datasets(
            [load_from_disk(p) for p in shard_paths]
        ).save_to_disk(cache_path)
    shutil.rmtree(tmp, ignore_errors=True)
    pd.DataFrame(
        {
            "row": np.asarray(idx_row, dtype=np.int32),
            "pos": np.asarray(idx_pos, dtype=np.int16),
            "chunk_key": idx_key,
            "char_start": np.asarray(idx_start, dtype=np.int32),
            "char_end": np.asarray(idx_end, dtype=np.int32),
        }
    ).to_parquet(os.path.join(out_dir, "token_index.parquet"), index=False)
    # The chunk-shaped text table the scorers read. `article_text` is the NOVEL,
    # and `chunk_key` matches token_index — which is what lets phase-B
    # label_spans join against this cache with no change.
    frame.to_parquet(os.path.join(out_dir, "chunk_texts.parquet"), index=False)

    stats = {
        "model": args.model,
        "split": args.split,
        "hook": hook_name,
        "layer": args.layer,
        "d_in": d_in,
        "context_size": ctx,
        "sequences": len(seqs),
        "tokens_forward": n_fwd,
        "cached_positions": state["cached"],
        "rows": state["rows"],
        "tokens": state["rows"] * ctx,
        "dropped_tail": dropped_tail,
        "planner": counters,
        "books": sorted(str(b) for b in frame["gutenberg_id"].unique()),
        "forward_seconds": round(forward_seconds, 1),
    }
    with open(os.path.join(out_dir, "cache_stats.json"), "w") as fh:
        json.dump(stats, fh, indent=2)
    print("\n" + json.dumps({k: v for k, v in stats.items() if k != "books"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
