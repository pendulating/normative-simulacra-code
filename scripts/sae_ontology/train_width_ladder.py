"""Fit the SAE width ladder at a fixed step count.

The design, and why each knob is where it is
--------------------------------------------
* **Fixed steps, not fixed tokens.** H1 is about width, so width is the only
  thing allowed to move. That does mean the wide arms see fewer tokens per
  feature, which could look like "wide dictionaries are worse" when they are
  only younger. The `x2` arm at the top width is the control for exactly that:
  same width, twice the steps.

* **`dead_feature_window` well below the step count.** This is the setting that
  invalidated the first ladder. SAELens marks a feature dead only after this
  many steps without firing, and AuxK revival acts on dead features only. At
  the default 1000 against 1,318 total steps, revival never engaged and 98% of
  every dictionary stayed dead — so every "width does nothing" reading was
  measuring a dictionary that was not there.

* **`k` fixed at 32.** L0 is then constant across the ladder, so a change in
  what features detect cannot be a change in how many fire.

* **Held-out scoring on unseen BOOKS**, and on the CENTRED cosine. The residual
  stream has cos(x, dataset mean) = 0.9804, so raw cosine and explained
  variance score ~0.98 for free and rank nothing. Centring on the decoder bias
  removes the shared direction the SAE gets without learning anything.

Run from .venv-sae-cu129.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")

import torch
from datasets import Dataset, load_from_disk
from sae_lens import (
    BatchTopKTrainingSAEConfig,
    LanguageModelSAERunnerConfig,
    LanguageModelSAETrainingRunner,
    LoggingConfig,
)
from transformer_lens import HookedRootModule

HOOK = "model.language_model.layers.25"
D_IN = 3840
CTX = 512
BATCH_TOKENS = 4096

# (tag, d_sae, steps). One decade of width at 4x spacing, plus the budget
# controls. w08192_x2 is the prereg budget control (2026-08-22 plan §4): it
# tests "wide arms are younger" at the top COMPLETED width. w32768_x2 is the
# original 08-17 control for the arm that was cut.
LADDER = [
    ("w00512", 512, 20_000),
    ("w02048", 2_048, 20_000),
    ("w08192", 8_192, 20_000),
    ("w08192_x2", 8_192, 40_000),
    ("w32768", 32_768, 20_000),
    ("w32768_x2", 32_768, 40_000),
]


class StubLM(HookedRootModule):
    """SAELens insists on a model even when it reads activations from disk."""

    def __init__(self) -> None:
        super().__init__()
        self.tokenizer = None
        self.setup()

    def setup(self) -> None:
        self.mod_dict, self.hook_dict = {}, {}

    def forward(self, *_a, **_k):
        raise AssertionError("cached activations only — the model is never called")


def load_holdout(path: str, rows: int) -> torch.Tensor:
    """A strided sample of the held-out cache, kept on the CPU.

    Whole-shard loads are what produced the OOM last time: 1172 x 512 x 3840
    floats is 9.2 GB before the SAE allocates anything.
    """
    ds = load_from_disk(path)
    take = list(range(0, len(ds), max(1, len(ds) // rows)))[:rows]
    x = torch.tensor(
        ds.select(take).with_format("numpy")[HOOK], dtype=torch.float32
    ).reshape(-1, D_IN)
    print(f"[ladder] held-out: {len(take)}/{len(ds)} rows = {len(x)} tokens", flush=True)
    return x


def score(sae, x_cpu: torch.Tensor) -> dict[str, float]:
    """Alive count, L0, and cosine — raw and centred on the decoder bias."""
    cos = torch.nn.functional.cosine_similarity
    alive = torch.zeros(sae.cfg.d_sae, dtype=torch.bool, device="cuda")
    n, l0_sum, raw_sum, ctr_sum = 0, 0.0, 0.0, 0.0
    with torch.no_grad():
        b = sae.decode(torch.zeros(1, sae.cfg.d_sae, device="cuda"))
        for lo in range(0, len(x_cpu), BATCH_TOKENS):
            xb = x_cpu[lo : lo + BATCH_TOKENS].cuda()
            f = sae.encode(xb)
            r = sae.decode(f)
            alive |= (f > 0).any(0)
            l0_sum += float((f > 0).sum())
            raw_sum += float(cos(xb, r, dim=-1).sum())
            ctr_sum += float(cos(xb - b, r - b, dim=-1).sum())
            n += len(xb)
            del xb, f, r
    return {
        "alive": int(alive.sum()),
        "alive_pct": round(100 * float(alive.sum()) / sae.cfg.d_sae, 2),
        "l0": round(l0_sum / n, 2),
        "cos_raw": round(raw_sum / n, 4),
        "cos_centred": round(ctr_sum / n, 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="cache directory to fit on")
    ap.add_argument("--hold", required=True, help="held-out cache directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--dead-window", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--buffer-batches", type=int, default=32)
    ap.add_argument("--hold-rows", type=int, default=200)
    ap.add_argument("--only", default="", help="comma-separated tags to run")
    ap.add_argument("--max-steps", type=int, default=0,
                    help="cap every arm at this many steps — a smoke test, not a run")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    results_path = os.path.join(args.out, "ladder.json")
    results = json.load(open(results_path)) if os.path.exists(results_path) else []
    done = {r["tag"] for r in results}

    x_hold = load_holdout(args.hold, args.hold_rows)
    floor = float(
        torch.nn.functional.cosine_similarity(
            x_hold, x_hold.mean(0, keepdim=True).expand_as(x_hold), dim=-1
        ).mean()
    )
    print(f"[ladder] cos(x, dataset mean) floor = {floor:.4f}", flush=True)

    wanted = [t.strip() for t in args.only.split(",") if t.strip()]
    for tag, d_sae, steps in LADDER:
        if wanted and tag not in wanted:
            continue
        if tag in done:
            print(f"[ladder] {tag} already in ladder.json, skipping", flush=True)
            continue
        if args.max_steps:
            steps = min(steps, args.max_steps)
        tokens = steps * BATCH_TOKENS
        print(
            f"\n[ladder] === {tag}: d_sae={d_sae} steps={steps} "
            f"({tokens / 1e6:.1f}M tokens, {tokens / d_sae:.0f} tokens/feature)",
            flush=True,
        )
        cfg = LanguageModelSAERunnerConfig(
            model_name="stub",
            hook_name=HOOK,
            dataset_path="",
            is_dataset_tokenized=True,
            streaming=False,
            use_cached_activations=True,
            cached_activations_path=args.train,
            sae=BatchTopKTrainingSAEConfig(
                k=args.k,
                d_in=D_IN,
                d_sae=d_sae,
                normalize_activations="expected_average_only_in",
            ),
            lr=args.lr,
            train_batch_size_tokens=BATCH_TOKENS,
            context_size=CTX,
            training_tokens=tokens,
            n_batches_in_buffer=args.buffer_batches,
            store_batch_size_prompts=8,
            exclude_special_tokens=False,
            n_eval_batches=0,
            eval_batch_size_prompts=1,
            dead_feature_window=args.dead_window,
            logger=LoggingConfig(log_to_wandb=False, wandb_id=tag),
            device="cuda",
            seed=42,
            n_checkpoints=0,
            checkpoint_path=os.path.join(args.out, tag),
            dtype="float32",
            verbose=False,
        )
        started = time.time()
        sae = LanguageModelSAETrainingRunner(
            cfg,
            override_model=StubLM(),
            override_dataset=Dataset.from_dict({"tokens": [[0] * CTX]}),
        ).run()
        elapsed = time.time() - started
        row = {
            "tag": tag,
            "d_sae": d_sae,
            "k": args.k,
            "steps": steps,
            "tokens": tokens,
            "tokens_per_feature": round(tokens / d_sae, 1),
            "dead_window": args.dead_window,
            "train_seconds": round(elapsed, 1),
            "cos_floor": round(floor, 4),
            **score(sae, x_hold),
        }
        sae.save_inference_model(os.path.join(args.out, tag, "sae"))
        results.append(row)
        with open(results_path, "w") as fh:
            json.dump(results, fh, indent=2)
        print(f"[ladder] {json.dumps(row)}", flush=True)
        del sae
        torch.cuda.empty_cache()

    print("\n[ladder] DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
