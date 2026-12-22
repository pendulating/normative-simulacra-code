"""Stage R2: cache the residual stream from the model's own CI reasoning.

Teacher forcing, not generation hooks
------------------------------------
vLLM generates the rollouts because it is fast; it does not expose the residual
stream. So the completion is replayed through the HF model with the same hooks
the prose cache used. At position i the model computes exactly what it computed
when it emitted token i+1, so a teacher-forced pass over (prompt + completion)
reproduces the generation-time activations. Two passes, one cheap.

Only COMPLETION positions are cached by default. The prompt is the vignette —
the model reading again — and that is the thing the prose ladder already
measured. The object of study is what it computes while arguing.

Packing
-------
SAELens rows are a fixed `context_size`, and completions are not. Rather than
drop every rollout shorter than a row, positions are packed end to end ACROSS
rollouts and the provenance is kept per position in `token_index.parquet`. An
SAE is fitted per token, so a row that straddles two rollouts costs nothing;
what would cost something is silently dropping the short ones, which is most of
them.

⚠️ The output deliberately matches the prose pipeline's contract — a SAELens
Arrow cache, a `token_index.parquet` keyed by `chunk_key`, and a chunk-shaped
text table. `train_width_ladder.py`, `interpret_top_activations.py`,
`export_feature_snippets.py` and `judge_features.py` then all work on rollouts
unchanged, and prose-vs-rollout stays a controlled comparison rather than two
pipelines that differ in ways nobody wrote down.

Run from the CANONICAL venv (.venv-vllm025cu129).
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

from research.dagspaces.sae_ontology.stages.activation_cache import (  # noqa: E402
    TEXT_TOWER_PATH,
    truncate_to_hooked_layer,
)

DEFAULT_MODEL = "/share/ju/matt/zoo/models/gemma-4-12B-it"
HOOK_TEMPLATE = "model.language_model.layers.{layer}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--layer", type=int, default=25)
    ap.add_argument("--context-size", type=int, default=512)
    ap.add_argument("--shard-rows", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument(
        "--include-prompt",
        action="store_true",
        help="also cache prompt positions. Off by default: the prompt is the "
        "model READING, which the prose ladder already measured.",
    )
    args = ap.parse_args()

    import torch
    from datasets import Array2D, Dataset, Features, Sequence as HFSequence, Value
    from datasets import concatenate_datasets, load_from_disk
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rollouts = pd.read_parquet(args.rollouts)
    hook_name = HOOK_TEMPLATE.format(layer=args.layer)
    os.makedirs(args.out, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError("a fast tokenizer is required for character offsets")

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, trust_remote_code=True
    )
    model.eval()
    tower, _ = truncate_to_hooked_layer(model, args.layer)
    tower.to("cuda" if torch.cuda.is_available() else "cpu")
    d_in = int(model.config.text_config.hidden_size)

    captured: dict[str, object] = {}

    def _hook(_module, _args, output):
        captured["h"] = output[0] if isinstance(output, tuple) else output

    handle = model.get_submodule(hook_name).register_forward_hook(_hook)

    # ---- build the teacher-forcing sequences ---------------------------------
    sequences = []
    for rec in rollouts.to_dict("records"):
        completion = str(rec.get("generated_text") or "")
        if not completion.strip():
            continue
        messages = rec.get("messages")
        if isinstance(messages, str):
            messages = json.loads(messages)
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        enc = tokenizer(completion, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(prompt_ids) + list(enc["input_ids"])
        if len(ids) > args.max_len:
            # Truncate from the FRONT of the prompt: the completion is the
            # object of study and must survive whole.
            ids = ids[-args.max_len :]
        n_prompt = len(ids) - len(enc["input_ids"])
        sequences.append(
            {
                "record_id": str(rec["record_id"]),
                "ids": ids,
                "n_prompt": n_prompt,
                "offsets": [tuple(o) for o in enc["offset_mapping"]],
            }
        )
    print(
        f"[rollout_cache] {len(sequences)} sequences | "
        f"{sum(len(s['ids']) for s in sequences)} tokens forward, "
        f"{sum(len(s['offsets']) for s in sequences)} of them completion",
        flush=True,
    )

    # ---- forward, keeping only the positions we cache ------------------------
    kept_acts: list[np.ndarray] = []
    kept_ids: list[int] = []
    provenance: list[dict] = []
    pad_id = tokenizer.pad_token_id or 0
    started = time.time()
    with torch.inference_mode():
        for lo in range(0, len(sequences), args.batch_size):
            batch = sequences[lo : lo + args.batch_size]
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
                start = 0 if args.include_prompt else s["n_prompt"]
                for pos in range(start, len(s["ids"])):
                    j = pos - s["n_prompt"]
                    if j < 0:
                        char_start, char_end = 0, 0
                    else:
                        char_start, char_end = s["offsets"][j]
                    if char_end <= char_start:
                        continue
                    kept_acts.append(hidden[i, pos])
                    kept_ids.append(s["ids"][pos])
                    provenance.append(
                        {
                            "chunk_key": s["record_id"],
                            "char_start": int(char_start),
                            "char_end": int(char_end),
                        }
                    )
            if (lo // args.batch_size) % 20 == 0:
                print(f"[rollout_cache] {lo}/{len(sequences)} sequences", flush=True)
    handle.remove()
    forward_seconds = time.time() - started

    # ---- pack into fixed-width SAELens rows ----------------------------------
    ctx = args.context_size
    n_rows = len(kept_acts) // ctx
    if n_rows == 0:
        raise SystemExit(f"only {len(kept_acts)} cached positions — fewer than one row")
    dropped = len(kept_acts) - n_rows * ctx
    features = Features(
        {
            hook_name: Array2D(shape=(ctx, d_in), dtype="float16"),
            "token_ids": HFSequence(Value("int32"), length=ctx),
        }
    )
    tmp = os.path.join(args.out, "cache.shards")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    shard_paths: list[str] = []
    buffer: dict[str, list] = {hook_name: [], "token_ids": []}
    index_rows: list[dict] = []

    def flush() -> None:
        if not buffer["token_ids"]:
            return
        path = os.path.join(tmp, f"shard_{len(shard_paths):05d}")
        Dataset.from_dict(dict(buffer), features=features).save_to_disk(path)
        shard_paths.append(path)
        buffer[hook_name].clear()
        buffer["token_ids"].clear()
        print(f"[rollout_cache] wrote {path}", flush=True)

    for row in range(n_rows):
        lo = row * ctx
        buffer[hook_name].append(np.stack(kept_acts[lo : lo + ctx]))
        buffer["token_ids"].append(kept_ids[lo : lo + ctx])
        for pos in range(ctx):
            index_rows.append({"row": row, "pos": pos, **provenance[lo + pos]})
        if len(buffer["token_ids"]) >= args.shard_rows:
            flush()
    flush()

    cache_path = os.path.join(args.out, "cache")
    shutil.rmtree(cache_path, ignore_errors=True)
    if len(shard_paths) == 1:
        shutil.move(shard_paths[0], cache_path)
    else:
        concatenate_datasets([load_from_disk(p) for p in shard_paths]).save_to_disk(cache_path)
    shutil.rmtree(tmp, ignore_errors=True)
    pd.DataFrame(index_rows).to_parquet(
        os.path.join(args.out, "token_index.parquet"), index=False
    )

    # The chunk-shaped text table the downstream scripts expect. `article_text`
    # is the completion, so a snippet cut for the judge shows the model's own
    # reasoning rather than the novel.
    texts = rollouts.assign(record_id=rollouts["record_id"].astype(str))
    texts = texts[texts["generated_text"].astype(str).str.strip() != ""]
    chunk_texts = pd.DataFrame(
        {
            "gutenberg_id": texts["record_id"],
            "chunk_id": 0,
            "article_text": texts["generated_text"].astype(str),
            "source_chunk_key": texts.get("chunk_key", texts["record_id"]),
        }
    )
    # chunk_key must round-trip to record_id for the token_index join.
    chunk_texts["chunk_id"] = chunk_texts["gutenberg_id"].map(
        lambda r: str(r).split(":")[-1]
    )
    chunk_texts["gutenberg_id"] = chunk_texts["gutenberg_id"].map(
        lambda r: ":".join(str(r).split(":")[:-1]) or str(r)
    )
    chunk_texts.to_parquet(os.path.join(args.out, "rollout_texts.parquet"), index=False)

    stats = {
        "model": args.model,
        "hook": hook_name,
        "d_in": d_in,
        "context_size": ctx,
        "sequences": len(sequences),
        "cached_positions": len(kept_acts),
        "rows": n_rows,
        "tokens": n_rows * ctx,
        "dropped_tail": dropped,
        "include_prompt": bool(args.include_prompt),
        "forward_seconds": round(forward_seconds, 1),
    }
    with open(os.path.join(args.out, "cache_stats.json"), "w") as fh:
        json.dump(stats, fh, indent=2)
    print("\n" + json.dumps(stats, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
