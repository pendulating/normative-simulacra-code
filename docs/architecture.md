# Architecture

text-forward runs LLMs over text tables on GPU clusters: inference, LLM
judging, benchmark evaluation and fine-tuning (SFT and GRPO). It uses vLLM
for inference, Hydra for configs and SLURM (through submitit) for the GPU
jobs. W&B logging is optional.

## The parts

| Part | Folder | Role |
|------|--------|------|
| Dagspace | `dagspaces/<name>/` | One kind of task: a CLI, an orchestrator, stages and configs |
| Shared code | `dagspaces/common/` | The DAG engine, SLURM submission, vLLM inference, reasoning split, JSON extraction, the judge client, eval sanity and metric provenance, W&B |
| Shared configs | `dagspaces/common/conf/` | The model configs and the generic launchers that every dagspace can use |
| Gutenberg corpus tool | `dagspaces/common/gutenberg/` | A durable cache of Project Gutenberg books and chunk tables (see [build-gutenberg-corpus.md](build-gutenberg-corpus.md)) |
| Examples | `examples/passages/` | 10 public-domain passages and a table of them |
| Generic scripts | `scripts/` | The stage-venv activation, the node-local mirrors, the judge and embedding servers, LoRA merge, a new dagspace |
| Search-path plugin | `hydra_plugins/text_forward_searchpath/` | Adds the config folders of a project repo |

<!-- TODO(split): the target layout moves dagspaces/common/gutenberg/ to
dagspaces/sources/gutenberg/ (the analog of image-forward's sources). Update
the paths on this page when that move lands. -->

Your datasets, prompts, pipelines, rewards and cluster launchers go in a
project repo. See [project-repos.md](project-repos.md).

The framework dagspaces:

| Dagspace | Task |
|----------|------|
| `goldcoin_hipaa`, `privacylens`, `confaide`, `cirl`, `vlm_geoprivacy_bench` | Contextual-integrity benchmarks (see [benchmarks/README.md](benchmarks/README.md)) |
| `mmlu`, `simpleqa_verified` | Capability controls |
| `eval_all` | The sweep driver: one model set over every benchmark |
| `training` | SFT, and GRPO with a reward and a dataset builder named by import path |
| `_template` | The smallest dagspace: one generate stage over a text column. `scripts/new_dagspace.py` copies it. |

The training dagspace has two pipelines, `pipeline=sft` and `pipeline=grpo`,
and two config groups: `training/sft` (the SFT settings, under `training.sft`)
and `training/grpo` (the GRPO settings, under `training.grpo`). GRPO has no
built-in reward or dataset: `training.grpo.reward` and
`training.grpo.dataset_builder` name the project's functions by import path
(`dagspaces/training/plugins.py`). A project adds other trainers or data-prep
stages to a training pipeline with `pipeline.stage_runners`. See
[project-repos.md](project-repos.md#training-plugins).

## A dagspace

Each dagspace has the same files:

| File | Role |
|------|------|
| `cli.py` | The Hydra entry point: `python -m dagspaces.<name>.cli`, or `dagspace <name>` |
| `orchestrator.py` | The stage registry and the run function |
| `runners/` | One `StageRunner` per stage. `runners/__init__.py` exports `get_stage_registry()`, which imports the runner classes lazily. |
| `stages/` | The stage functions |
| `conf/config.yaml` | The top config: the defaults of each config group |
| `conf/pipeline/` | The pipelines (DAGs of stage nodes) |
| `conf/prompt/` | The prompts |

`cli.py` is a few lines: `main = make_cli(run_experiment)` (from
`dagspaces.common.cli`). `make_cli` finds the dagspace's `conf/` from the
caller's file, loads `server.env` before Hydra composes, and refuses a
`+sweep=<name>` that Hydra did not find as a config.

A new dagspace makes its orchestrator with `make_dagspace`
(`dagspaces/common/dagspace_factory.py`; see
[add-a-dagspace.md](add-a-dagspace.md#the-orchestrator)). Its arguments and
keyword settings are the fields of `OrchestratorHooks`, the per-dagspace
settings of the shared run loop in `common/orchestrator.py` (`run_experiment`
in the monitor, `execute_stage` in each stage job). The benchmark dagspaces
write the same settings by hand, as `ORCHESTRATOR_HOOKS = OrchestratorHooks(...)`
in their `orchestrator.py`, and run the same loop. The training dagspace has
its own run loop.

<!-- TODO(split): the benchmark dagspaces still write ORCHESTRATOR_HOOKS by
hand. Update this section if they move to make_dagspace. -->

## A run

```
dagspace goldcoin_hipaa -m pipeline=full_eval model=<family>/<variant>
  → cli.py: Hydra composes the config (model, prompt, pipeline, launcher)
  → run_experiment: the pipeline graph, in topological order
  → for each node:
       launcher is null → the node runs in this process
       launcher is set  → submitit sends the stage to a SLURM job
  → the stage runner: input parquet → stage function → output parquet
  → <output_root>/pipeline_manifest.json: the outputs and metadata of each node
```

The CLI process is the monitor. It waits for each stage job and gives the
outputs of a node to the nodes that depend on it. On a cluster, run the monitor
as a small CPU job (`hydra/launcher=slurm_monitor`) or in your shell
(`hydra/launcher=local`). See [slurm-and-env.md](slurm-and-env.md).

## A pipeline

A pipeline is a YAML file in `conf/pipeline/`. Each node names a stage, its
inputs and its outputs:

```yaml
# @package _global_
pipeline:
  output_root: ${hydra:runtime.output_dir}/my_dagspace
  sources:
    passages:
      path: ${oc.env:MY_INPUT_PATH}
      type: parquet
  graph:
    nodes:
      generate:
        stage: generate                 # a key of get_stage_registry()
        depends_on: []
        inputs: {dataset: passages}     # a source name, or <node>.<output>
        outputs:
          dataset: outputs/generate/dataset.parquet
        launcher: slurm_gpu_1x          # a launcher config name, or null
      score:
        stage: score
        depends_on: [generate]
        inputs: {dataset: generate.dataset}
        outputs:
          dataset: outputs/score/dataset.parquet
        overrides:                      # config values for this node only
          sampling_params:
            temperature: 0.0
```

| Node key | Meaning |
|----------|---------|
| `stage` | The stage name in the registry of the dagspace |
| `depends_on` | The nodes that must finish first |
| `inputs` | Input name → a source name or `<node>.<output>` (resolved by the `ArtifactRegistry`) |
| `outputs` | Output name → path below `output_root` (or `{path, type, optional}`) |
| `overrides` | Config values merged into the composed config for this node only |
| `launcher` | A launcher config name, or null |
| `max_attempts`, `retry_backoff_s` | The number of tries for the node, and the wait between them |
| `wandb_suffix` | The suffix of this node's W&B run name |

A pipeline can also name stages that the dagspace does not register, by import
path (`pipeline.stage_runners`). See [project-repos.md](project-repos.md#project-stages).

The dataclasses are `PipelineGraphSpec` and `PipelineNodeSpec` in
`dagspaces/common/config_schema.py`.

## Stage runners

A runner subclasses `StageRunner` (`dagspaces/common/runners/base.py`), sets
`stage_name` and implements `run(context) -> StageResult`. The context carries
`cfg` (with the node's `overrides` merged in), `node`, the resolved `inputs`, the
`output_paths`, the `output_dir` and a W&B logger.

For a DataFrame-in, DataFrame-out stage, subclass `DataFrameStageRunner` and
implement `transform(df, cfg)`; it reads the input, saves the outputs and
returns the row counts. See [add-a-stage.md](add-a-stage.md).

## The configs

Hydra composes the config from these groups:

| Group | Content | Where |
|-------|---------|-------|
| `model` | The model path, the vLLM engine settings, thinking mode, LoRA | `dagspaces/common/conf/model/<family>/<variant>.yaml` (see [models.md](models.md)) |
| `prompt` | The system prompt and the user template | `dagspaces/<name>/conf/prompt/` |
| `pipeline` | The DAG | `dagspaces/<name>/conf/pipeline/` |
| `hydra/launcher` | The SLURM settings of a job | `dagspaces/common/conf/hydra/launcher/` |

Hydra reads the folders in this order. The first folder that holds a config
name wins:

1. `dagspaces/<name>/conf/`
2. The config roots of the project (`[tool.text-forward] conf-roots` in the
   project `pyproject.toml`). In each root, the `<name>/` folder comes before
   the `common/` folder. See [project-repos.md](project-repos.md).
3. `dagspaces/common/conf/`

Set `TEXT_FORWARD_NO_PROJECT_ROOTS=1` to remove the project roots.

Conventions:

- Hydra version base `1.3`.
- Model configs start with `# @package _global_`, so their `model:` key merges
  at the top level.
- Site values come from the environment: `${oc.env:VAR,default}`, filled from
  `server.env` (see [slurm-and-env.md](slurm-and-env.md)).
- `${project_root:}` resolves to the project root.
- Outputs go to `outputs/<date>_<name>/<time>/` (single run) or
  `multirun/<date>_<name>/<time>/<job>/` (`-m`), with Hydra's `.hydra/`
  metadata.

## Inference

Stages call vLLM through `run_vllm_inference()` in
`dagspaces/common/vllm_inference.py`:

- Tensor parallelism comes from `model.engine_kwargs.tensor_parallel_size`;
  vLLM runs its workers with `distributed_executor_backend="mp"`.
- LoRA adapters load natively (`model.lora_path`, `engine_kwargs.enable_lora`).
- Reasoning is split from the answer by the vLLM reasoning parser of the model
  family, with a regex fallback. The answer is `generated_text`; the reasoning
  is kept in `generated_reasoning`. See [thinking-modes.md](thinking-modes.md).
- Row-failure policies (context overflow, template errors, a failed reasoning
  split) are config settings. See [gotchas.md](gotchas.md#edge-case-policies).
- When `VLLM_SERVER_URL` is set (eval_all server mode), the same call goes to
  an OpenAI-compatible server in place of an in-process engine.

GPU sanitization: before a stage, the orchestrator probes each allocated GPU
in a subprocess, removes broken ones from `CUDA_VISIBLE_DEVICES` and lowers
tensor parallelism to fit. `TEXT_FORWARD_SKIP_GPU_SANITIZE=1` skips it.

## Evaluation kit

The benchmark dagspaces share `common/eval_sanity.py` (format, parse and judge
health; a FAIL halts the pipeline), `common/metric_provenance.py`
(`MetricEmitter`: every rate carries `n_real` / `n_defaulted`),
`common/judge_client.py` (`JudgeClient` for any OpenAI-compatible judge, with
an offline batch-export mode) and `common/metrics_sync.py` (a byte-identical
W&B mirror of each `metrics.json`). See [metric-trust.md](metric-trust.md),
[integrations/batch-judging.md](integrations/batch-judging.md) and
[integrations/wandb-parity.md](integrations/wandb-parity.md).

## Layering

`vllm_inference`, `reasoning`, `json_extraction` and the model configs work
with a plain OmegaConf config: no Hydra context and no orchestrator. A stage
function is `(df, cfg) -> df`, so a project can call it from its own script.

`tests/common/test_inference_without_hydra.py` holds this to account: it runs
`run_vllm_inference` with a fake vLLM engine on a plain OmegaConf config (a
framework model config read with `OmegaConf.load`), with Hydra, the orchestrator and
the CLI blocked from import, and checks that Hydra stays uninitialized.
