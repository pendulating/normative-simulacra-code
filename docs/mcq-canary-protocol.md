# MCQ canary protocol — a per-epoch capability and format probe for SFT checkpoints

**Status: designed, not implemented.** This page records the protocol so that
it can be built without re-deriving the methodology constraints.

## The gap it fills

An SFT run's held-out eval split measures the *same task in the same target
format*. A model that over-commits to the training output shape (for example a
`{"reasoning": ...}` JSON object) scores **better** on eval_loss while getting
**worse** on every out-of-format benchmark. Two instances seen in practice,
both invisible until the downstream benchmark sweep days later:

- A 7B reasoning model, after SFT on JSON targets, answered in JSON in place of
  the ReAct format on 493/493 PrivacyLens vignettes.
- gpt-oss-20b returned an empty harmony `final` channel on 33% of outputs.

eval_loss cannot catch this by construction. Catching it needs an
**out-of-format probe**; that is the canary.

## The protocol

For each saved epoch checkpoint, run a small fixed MCQ probe through the
model's **native serve-time chat template** (not the training template: the
point is to measure what the benchmarks will see):

- **Probe set:** about 500 questions from the **MMLU validation split**, fixed
  once (fixed seed, a question list checked into the repo) and reused for
  every model and every epoch. Binomial noise at n=500 is about ±2 points, so a
  5-point relative threshold is about 2σ.
- **Two metrics, never pooled** (the [metric-trust.md](metric-trust.md)
  FAIL-gate convention):
  1. **parseable-rate**: the fraction of responses with an extractable letter.
     This is the *format canary*; it catches the failure class above at epoch
     1 instead of after the benchmark sweep.
  2. **accuracy-among-parseable**: the *capability probe* (forgetting).
- **Baseline:** the base model's own probe numbers, measured once per model
  with the same probe set and serve config.
- **Trigger rule (pre-registered):** flag the checkpoint if parseable-rate
  drops more than 10 points absolute OR accuracy-among-parseable drops more
  than 5% relative against the base model. Fix the thresholds *before* the
  sweep; changing them after seeing results forfeits the pre-registration.
- **Action:** a loud warning plus a trace / W&B entry, and the flagged
  checkpoint is ineligible for promotion (to GRPO or to the benchmark sweep).
  Stopping training is an opt-in knob, not the default: best-epoch selection
  stays on eval_loss, and the canary **vetoes**, it does not **select**.

## Methodology constraints

Violating either one turns a rigor feature into a reviewer objection:

1. **Split-level firewall: never select on what you report.** If MMLU is
   reported as capability-retention evidence and checkpoint selection consults
   the *reported* MMLU numbers, the "training preserves general capability"
   claim becomes circular. Monitor on the **validation split**, report the
   **test split**, and keep the probe questions disjoint from anything
   reported.
2. **Pre-registration.** State the trigger rule in the training protocol you
   publish ("checkpoints failing a capability probe [thresholds] were not
   promoted"). A disclosed guard reads as rigor; a silent one found in code
   reads as p-hacking.
3. **Format ≠ capability.** A raw accuracy stop conflates the two failure
   modes. A parseable-rate collapse with stable accuracy-among-parseable means
   format drift (fix the SFT data or template), not forgetting (fix the
   learning rate or epochs).

## Implementation notes

- **Prefer a post-hoc pass to an in-loop eval.** An in-loop eval needs a vLLM
  engine with base + adapter inside the training job's GPU footprint, beside
  the HF trainer. Instead, keep every epoch checkpoint
  (`save_total_limit: null`) and run the canary as a separate stage over the
  saved checkpoints after training, before anything is promoted. Same
  selection safety, no training-loop changes.
- Natural shape: a canary stage in the training dagspace (or a standalone
  script first), calling `run_vllm_inference` with the model's standard serve
  config (`model=` config: native template, thinking mode, reasoning budget;
  gpt-oss needs its harmony split and the larger `max_tokens` exactly as in
  eval).
- Write the results next to the checkpoint (for example `canary.jsonl`: one
  row per epoch with `parseable_rate`, `acc_parseable`, the base deltas and
  `flagged`) and to W&B under `canary/*`.
- LoRA SFT at small scale (r=64, a few thousand pairs, 3 epochs) is unlikely to
  cause a real >5% capability loss; expect the parseable-rate leg to fire. That
  is the intended behavior, not a miscalibration.
- Cost: 500 MCQs per checkpoint is trivial vLLM throughput; engine start-up per
  checkpoint dominates. Load several epochs of one model in one engine and swap
  LoRA adapters if it matters.
