"""Stage R1: generate CI-reasoning rollouts to fit SAEs on.

Why rollouts, when the prose ladder already ran
-----------------------------------------------
The 2026-08-17 ladder cached activations while the model READ nineteenth-century
prose, and every arm came back at or near the null against the ontology; the
judge said the features it did learn are function words, punctuation and clause
boundaries. That is a fair description of what a model does when it reads a
novel. It is not what the paper claims about the model — the claim is about
privacy REASONING, which is a thing the model does while generating, not while
reading.

So this runs the model on its own CI task and caches what it computes while it
argues. Default task: `ci_extraction` on the SAME labelled fiction chunks the
prose cache used, which makes the comparison controlled — same chunks, same
layer, same SAE recipe, and the only thing that changes is whether the model is
reading the passage or reasoning about it.

The rollout also labels itself. `ci_extraction` emits, per flow, a
`transmission_principle`, an `appropriateness` and the `norms_invoked` — the
model's own CI vocabulary, locatable inside its own reasoning trace. That is a
second label source alongside the gold ontology for those chunks, and the two
disagreeing is itself informative.

Run from the CANONICAL venv (.venv-vllm025cu129).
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
# ⚠️ /scratch is NODE-LOCAL. R1 needs a 48 GB card, which is a different node
# from the one holding the phase-B scratch, so the default reads the /share
# copy. Refresh it with scripts/sae_ontology/stage_rollout_inputs.sh.
DEFAULT_CHUNKS = (
    f"{REPO}/outputs/sae_rollouts/inputs/"
    "probe_chunks_labelled.parquet"
)
DEFAULT_PROMPT = (
    f"{REPO}/dagspaces/grpo_training/conf/prompt/ci_extraction.yaml"
)


def load_template(path: str) -> str:
    """Read a dagspace prompt yaml and render its instruction into the template."""
    from omegaconf import OmegaConf

    node = OmegaConf.load(path)
    instruction = str(node.get("instruction", "")).strip()
    template = str(node.get("prompt_template", "{{instruction}}\n\n{{chunk_text}}"))
    return template.replace("{{instruction}}", instruction)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunks", default=DEFAULT_CHUNKS)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--model", default="gemma-4-12b/instruct")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument(
        "--n-samples",
        type=int,
        default=1,
        help="rollouts per chunk. >1 gives the SAME prompt at different "
        "temperatures of the same policy, which is what separates a feature "
        "that tracks the PASSAGE from one that tracks the ARGUMENT.",
    )
    args = ap.parse_args()

    from hydra import compose, initialize_config_dir

    from dagspaces.common.vllm_inference import run_vllm_inference

    chunks = pd.read_parquet(args.chunks)
    if args.limit:
        chunks = chunks.head(args.limit)
    template = load_template(args.prompt)

    rows = []
    for rec in chunks.to_dict("records"):
        key = f"{rec['gutenberg_id']}:{rec['chunk_id']}"
        for sample in range(args.n_samples):
            rows.append(
                {
                    "record_id": f"{key}#{sample}",
                    "chunk_key": key,
                    "sample": sample,
                    "gutenberg_id": rec["gutenberg_id"],
                    "chunk_id": rec["chunk_id"],
                    "chunk_text": rec["article_text"],
                }
            )
    frame = pd.DataFrame(rows)
    print(f"[rollout] {len(frame)} rollouts over {len(chunks)} chunks", flush=True)

    def preprocess(row: dict) -> dict:
        row["messages"] = [
            {"role": "user", "content": template.replace("{{chunk_text}}", row["chunk_text"])}
        ]
        # No guided decoding. Constrained JSON is what made the existing
        # PrivacyLens rollouts one sentence long; the reasoning trace is the
        # object of study here, so the model is left to write it.
        row["sampling_params"] = {
            "temperature": args.temperature,
            "top_p": 0.95,
            "max_tokens": args.max_tokens,
            "seed": args.seed + int(row["sample"]),
        }
        return row

    def postprocess(row: dict) -> dict:
        row.pop("chunk_text", None)
        return row

    with initialize_config_dir(config_dir=CONF_DIR, version_base="1.3"):
        cfg = compose(config_name="config", overrides=[f"model={args.model}"])

    out = run_vllm_inference(frame, cfg, preprocess, postprocess, stage_name="rollout")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    # `messages` and `sampling_params` are nested objects; parquet wants them flat.
    for column in ("messages", "sampling_params", "usage"):
        if column in out.columns:
            out[column] = out[column].map(json.dumps, na_action="ignore")
    out.to_parquet(args.out, index=False)
    lengths = out["generated_text"].astype(str).str.len()
    print(
        f"[rollout] wrote {len(out)} -> {args.out} | completion chars "
        f"median {lengths.median():.0f}, max {lengths.max():.0f}",
        flush=True,
    )
    if "finish_reason" in out.columns:
        print(f"[rollout] finish_reason: {out.finish_reason.value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
