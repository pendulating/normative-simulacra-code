# Add a benchmark

A benchmark is a dagspace that (1) loads the benchmark data, (2) prompts the
model under test, (3) parses the outputs, (4) computes metrics with provenance
and (5) logs to W&B with the standard tags. Start from the template (see
[add-a-dagspace.md](add-a-dagspace.md)), or copy the closest benchmark.

## Template: `goldcoin_hipaa` or `mmlu`

`mmlu` is the shortest eval dagspace (one branch, MCQ parsing). `goldcoin_hipaa`
has two branches (applicability and compliance) over CSV data. `privacylens`
shows an LLM judge.

## The stages

| Stage | Purpose |
|---|---|
| `load_dataset` | Load the raw benchmark and normalize it to one parquet schema |
| `llm_inference` | Run the model over the prompts (one row per case) |
| `parse_responses` | Extract the structured answer; mark unparseable rows instead of defaulting them |
| `compute_metrics` | Metrics against the ground truth, written with `MetricEmitter` |

`dagspaces/common/runners/eval_base.py` has base runners for these
(`EvalLoadRunner`, `EvalStageRunner`, `EvalMetricsRunner`) and the
`runtime.sample_n` helper.

## Inference

Always through the shared helper, so LoRA, reasoning split, server mode and the
row-failure policies work the same everywhere:

```python
from dagspaces.common.vllm_inference import run_vllm_inference
```

Prefer guided decoding (a JSON schema) to regex parsing where the benchmark's
protocol allows it; keep the upstream parser as the fallback when you need
parity with published numbers.

## Metrics you can trust

- Write `metrics.json` with `MetricEmitter`
  (`dagspaces/common/metric_provenance.py`): a rate whose denominator includes
  defaulted rows carries `n_real`, `n_defaulted` and a `default_reason`.
- Report a format-adherence rate for every extraction step, and let the sanity
  layer halt the pipeline below the FAIL threshold.
- Name headline and audit fields so a reader cannot mix them up
  (`*_among_parseable` against `*_overall_with_default_zero`).

See [metric-trust.md](metric-trust.md) and add your benchmark's trust contract
there.

## W&B

Use `dagspaces.common.wandb_logger.WandbLogger` (through the dagspace's
`wandb_logger.py` shim from `make_wandb_shim`) so the runs get the standard tags
(`bench:<name>`, `family:<model>`, `finetuned`/`base`, `task:<task>`). The shared
eval loop mirrors every numeric leaf of `metrics.json` to W&B (see
[integrations/wandb-parity.md](integrations/wandb-parity.md)). Log a per-case
sample table for qualitative review.

## Add it to eval_all

Add an entry under `benchmarks:` in
`dagspaces/eval_all/conf/pipeline/all_benchmarks.yaml`: `module`, `pipeline`,
`enabled`, `vlm_only` (with `vlm_families` for a VLM benchmark), and
`primary_metrics` (the headline numbers of the summary table). Nothing else in
eval_all changes. See [benchmarks/eval_all.md](benchmarks/eval_all.md).

## Tests

Put the tests in `tests/<name>/`, with a fake model: the prompt construction
(no answer leaks into the prompt), the parser on real failure shapes, and the
metric provenance. Benchmark tests may use only framework dagspaces
(`tests/test_boundaries.py`).
