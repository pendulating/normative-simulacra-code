# MCQ canary protocol — this project's status

The protocol itself (probe set, the two metrics, the trigger rule, the
split-level firewall, implementation notes) is the framework page
[docs/mcq-canary-protocol.md](https://github.com/pendulating/text-forward/blob/main/docs/mcq-canary-protocol.md).

**Status: TBD — designed 2026-07-18, deliberately not implemented.** The
decision was to ship the 2026-07-18 SFT guards (best-epoch selection on
eval_loss, grad-spike/init-loss/clip alarms, template preflight) without the
canary and to revisit after the canonical DFT sweep.

## Project specifics

- The gap: `training/sft/default.yaml` documents the limitation of the
  held-out eval split. The two observed instances were openthinker3-7b
  (abandoned ReAct for JSON on 493/493 PrivacyLens vignettes) and gpt-oss-20b
  (33% empty harmony final-channel outputs).
- The firewall matters here because MMLU appears in `eval_all` as the paper's
  capability-retention evidence; the trigger rule would have to appear in the
  paper's training-protocol description.
- Natural home: an `sft_canary` stage in `grpo_training` (SFT retains all
  epoch checkpoints, `save_total_limit: null`), emitting `canary.jsonl` next to
  `sft_traces.jsonl`. gpt-oss needs its harmony split and `max_tokens` bump as
  in eval; see [canonical-models.md](canonical-models.md).
- Cost envelope: 500 MCQs × about 13 checkpoints (11 models × ≤3 epochs where
  flagged interesting).
