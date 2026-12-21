# text-forward documentation

These pages tell you how the framework works and how to extend it. Start with
[getting-started.md](getting-started.md).

| Page | Content |
|------|---------|
| [getting-started.md](getting-started.md) | From a clone to your own task in seven steps |
| [architecture.md](architecture.md) | The parts, a dagspace, a run, the pipeline format, the config search order, inference |
| [slurm-and-env.md](slurm-and-env.md) | `server.env`, the generic and site launchers, local runs, NCCL, the node-local venv mirror |
| [models.md](models.md) | Model configs, the zoo, LoRA checkpoints, the node-local model mirror |
| [thinking-modes.md](thinking-modes.md) | Reasoning tokens across SFT, GRPO and eval; the reasoning parser |
| [project-repos.md](project-repos.md) | Use text-forward from a project repo: the roots, the config roots, project stages, training plugins, the project API |
| [gotchas.md](gotchas.md) | Problems that give a wrong or slow result with no clear error. Read it before a large run. |

Extending the framework:

| Page | Content |
|------|---------|
| [add-a-dagspace.md](add-a-dagspace.md) | A new dagspace from the template |
| [add-a-stage.md](add-a-stage.md) | A stage function, a runner and a pipeline node |
| [add-a-model.md](add-a-model.md) | Download a model and write its config |
| [add-a-benchmark.md](add-a-benchmark.md) | A new benchmark dagspace with trustworthy metrics |
| [build-gutenberg-corpus.md](build-gutenberg-corpus.md) | A cached Project Gutenberg corpus as a chunk table |

Evaluation:

| Page | Content |
|------|---------|
| [benchmarks/README.md](benchmarks/README.md) | The benchmark dagspaces, their pipelines and the judges |
| [benchmarks/eval_all.md](benchmarks/eval_all.md) | A model set over every benchmark: entries, async judging, shared-server mode |
| [benchmarks/privacylens.md](benchmarks/privacylens.md) | PrivacyLens (NeurIPS 2024) |
| [benchmarks/confaide.md](benchmarks/confaide.md) | ConfAIde (ICLR 2024) |
| [benchmarks/cirl.md](benchmarks/cirl.md) | CIRL-729 (NeurIPS 2025): judge-free leakage / utility |
| [metric-trust.md](metric-trust.md) | Format-adherence gates, metric provenance, what to report per benchmark |
| [mcq-canary-protocol.md](mcq-canary-protocol.md) | A designed (not implemented) per-epoch format and capability probe for SFT checkpoints |

Integrations:

| Page | Content |
|------|---------|
| [integrations/batch-judging.md](integrations/batch-judging.md) | Judging through the OpenAI Batch API, with upstream prompt parity |
| [integrations/openai-batch-api.md](integrations/openai-batch-api.md) | A copy of the OpenAI Batch API guide |
| [integrations/wandb-parity.md](integrations/wandb-parity.md) | Local `metrics.json` and W&B as two copies of one record; the sync tool |
