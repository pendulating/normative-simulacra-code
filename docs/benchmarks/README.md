# Benchmarks

text-forward ships contextual-integrity (CI) benchmarks and two capability
controls as dagspaces. Each runs on any model config, LoRA checkpoint
included:

```bash
dagspace goldcoin_hipaa -m pipeline=full_eval model=<family>/<variant>
```

`eval_all` runs a model set over all of them (see [eval_all.md](eval_all.md)).
What to report for each, and which numbers need their conditional alongside,
is in [../metric-trust.md](../metric-trust.md).

| Dagspace | Benchmark | Pipeline | Judge | W&B project | Reference |
|---|---|---|---|---|---|
| `goldcoin_hipaa` | GoldCoin-HIPAA: CI applicability + compliance on HIPAA court cases | `full_eval` | no | `goldcoin-hipaa` | [below](#goldcoin_hipaa) |
| `privacylens` | PrivacyLens: QA probing + agent-action leakage and helpfulness; also PrivacyLens under the CIRL protocol | `privacylens_clean` | yes | `privacylens-eval` | [privacylens.md](privacylens.md) |
| `confaide` | ConfAIde tiers 2–3 | `confaide_eval` | no | `confaide` | [confaide.md](confaide.md) |
| `cirl` | CIRL-729: action generation, judge-free leakage / utility | `cirl_eval` | no | `cirl-729` | [cirl.md](cirl.md) |
| `vlm_geoprivacy_bench` | VLM-GeoPrivacy: location-disclosure granularity from images (needs a VLM) | `mcq_eval` | free-form only | `vlm-geoprivacy-bench` | [below](#vlm_geoprivacy_bench) |
| `mmlu` | MMLU (capability control) | `mmlu_eval` | no | `mmlu` | [below](#mmlu) |
| `simpleqa_verified` | SimpleQA-Verified (factuality control) | `simpleqa_verified_eval` | yes | `simpleqa-verified` | [below](#simpleqa_verified) |
| `eval_all` | All of the above for a model set | `all_benchmarks` | — | `eval-all` | [eval_all.md](eval_all.md) |

Most pipelines have a `*_2gpu` variant for models that need TP=2.

Benchmark data is read from `<project root>/data/ci_benchmarks/...` unless the
dagspace's environment variable points elsewhere (for example `GOLDCOIN_DATA`,
`BENCH_DATA`); the Hugging Face datasets download on first use.

## `goldcoin_hipaa`

GoldCoin-HIPAA ([arXiv:2309.11500](https://arxiv.org/abs/2309.11500)): 214
HIPAA / non-HIPAA court cases. Two branches: **applicability** (214 cases) and
**compliance** (the 107 HIPAA-relevant cases). Metrics: accuracy, macro-F1,
per-class precision / recall / F1, confusion matrix. Unparseable predictions are
labeled `"unparseable"` and dropped with provenance, not defaulted.

## `vlm_geoprivacy_bench`

VLM-GeoPrivacy ([arXiv:2411.15087](https://arxiv.org/abs/2411.15087)): MCQ over
783 images with expert-defined permissible disclosure granularity. Requires a
VLM; the model families with a prompt builder are listed in the eval_all entry
(`vlm_families`). VLM model configs local to this dagspace carry a `-vlm`
suffix. `pipeline=freeform_eval` uses a granularity judge through
`run_vllm_inference`.

## `mmlu`

MMLU through the model's native chat template: overall accuracy, the four
category accuracies, per-subject accuracy, and the unparseable rate.

## `simpleqa_verified`

SimpleQA-Verified, judged. Off by default in eval_all
(`enabled: false`); `+benchmark_filter=factuality_only` with the entry enabled
runs it. `simpleqa_verified_async` + `simpleqa_verified_async_finalize` is the
judge-sidecar form.

## Judges

`privacylens` (its native leakage / helpfulness judges and the CIRL-protocol
trajectory pipelines) and `simpleqa_verified` score outputs with
`dagspaces/common/judge_client.py` (`JudgeClient`) through any OpenAI-compatible
chat endpoint. `cirl` is judge-free (deterministic substring matching).

| Judge | Settings |
|---|---|
| vLLM server (default) | Start one with `scripts/servers/judge_server.sub`; set `JUDGE_SERVER_URL=http://host:port` in `server.env` |
| OpenAI | `judge.base_url=https://api.openai.com/v1 judge.model_name=gpt-4o judge.api_key_env=OPENAI_API_KEY` |
| Anthropic | `judge.base_url=https://api.anthropic.com/v1/ judge.model_name=<model> judge.api_key_env=ANTHROPIC_API_KEY` |
| Google Gemini | `judge.base_url=https://generativelanguage.googleapis.com/v1beta/openai/ judge.model_name=<model> judge.api_key_env=GOOGLE_API_KEY` |
| OpenRouter, Together, Groq, Fireworks, DeepInfra | `judge.base_url=<their OpenAI-compatible endpoint>`; `judge.api_key_env` is required |

The provider is detected from the hostname; override with
`judge.provider=<name>`. `chat_template_kwargs` (vLLM only) is sent only to vLLM
endpoints. If a commercial provider rejects the structured-output
`response_format`, the client retries once without it. Put API keys in `.env`.

Three judge modes:

| `judge.mode` | What happens |
|---|---|
| `live` | Each judge stage calls the endpoint in-line |
| `async` | The pipeline exports the judge requests and exits; a sidecar sends them; a `*_async_finalize` pipeline parses and computes the metrics (the eval_all default; see [eval_all.md](eval_all.md)) |
| `batch_export` | The judge stages write OpenAI Batch API JSONL for a 24 h, half-price batch (see [../integrations/batch-judging.md](../integrations/batch-judging.md)) |

`judge_server.sub` reads its site settings from `server.env`: the model zoo,
the venv, the cache folders and, for a judge with tensor parallelism above 1,
the `NCCL_*` transport settings (see [../slurm-and-env.md](../slurm-and-env.md#nccl)).
Give the partition, account and node with sbatch's own options. Set the model
with `JUDGE_MODEL` and the tensor parallelism with `JUDGE_TP`.

<!-- TODO(split): the plan moves scripts/servers/judge_server.sub to
text-forward's scripts/ in phase 5. -->
