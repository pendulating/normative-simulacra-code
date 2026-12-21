# Add a dagspace

A dagspace is one kind of task: for example, extract entities from passages,
classify documents, or a new benchmark. Make a new one from the template. It
runs on the 10 example passages before you change a line.

For a new benchmark, read [add-a-benchmark.md](add-a-benchmark.md) as well.
For one more stage in an existing dagspace, see [add-a-stage.md](add-a-stage.md).

## 1. Copy the template

```bash
python scripts/new_dagspace.py notes
```

The script copies `dagspaces/_template/` (one generate stage over a text
column) to `dagspaces/notes/` and renames it. It writes these files:

| File | Content |
|------|---------|
| `dagspaces/notes/cli.py` | The CLI: `main = make_cli(run_experiment)` |
| `dagspaces/notes/orchestrator.py` | `make_dagspace(...)` with one stage, `generate` |
| `dagspaces/notes/stages/generate.py` | The stage function `run_generate_stage(df, cfg)` |
| `dagspaces/notes/conf/config.yaml` | The defaults: `data: example_passages`, `model: qwen3.5-2b/instruct`, `prompt: generate`, `sampling_params`, `runtime`, `wandb` |
| `dagspaces/notes/conf/data/example_passages.yaml` | The input table and its text column |
| `dagspaces/notes/conf/pipeline/generate_passages.yaml` | A pipeline with one node, `generate` |
| `dagspaces/notes/conf/prompt/generate.yaml` | The prompt: `system` and a Jinja `user_template` |
| `tests/test_notes_dagspace.py` | Tests with a fake model. They need no GPU. |

The script also renames the experiment name and the default W&B project to
`NOTES` (the name in capitals) and the dagspace name in `make_dagspace` to
`notes`.

| Option | Meaning |
|--------|---------|
| `--dest DIR` | Make `DIR/notes/` in place of `dagspaces/notes/`. The test file then goes into `DIR/notes/` too. `DIR` must be importable (on `sys.path`, or inside the checkout). |
| `--no-test` | Do not write the test file |

The name must be a lowercase Python name. To put the dagspace in a project repo,
give the destination folder, for example `--dest my_project/dagspaces` (see
[project-repos.md](project-repos.md#project-dagspaces)).

## 2. Run the tests

```bash
pytest tests/test_notes_dagspace.py -v
```

A fake model answers in these tests. They check the pipeline, the prompt, the
output table and that the stage job pickles.

## 3. Run the example

On a node with a GPU, with the stage in the CLI process:

```bash
dagspace notes pipeline=generate_passages runtime.sample_n=3
```

On a SLURM cluster, write `server.env` first (see
[slurm-and-env.md](slurm-and-env.md)), then send the stage to a GPU job. The
template's node reads its launcher from `runtime.stage_launcher` (null: the
stage runs in the CLI process), so only that value changes:

```bash
dagspace notes pipeline=generate_passages runtime.stage_launcher=slurm_gpu_1x
```

The CLI process stays in your shell as the monitor and waits for the stage job
(see [slurm-and-env.md](slurm-and-env.md#3-run) to make the monitor a SLURM job
too).

The output is `notes/outputs/generate/results.parquet` under the run folder:
`outputs/<date>_NOTES/<time>/` for a single run, or
`multirun/<date>_NOTES/<time>/0/` with `-m`. It has one row per passage: the
plain input columns, `generated_text` and `answer`.

To use another model, give a model config or a path:

```bash
dagspace notes pipeline=generate_passages model=qwen3.5-9b/instruct
dagspace notes pipeline=generate_passages model.model_source=/path/to/model
```

## 4. Use your own text

The template reads a parquet table with a text column. The data config
(`conf/data/example_passages.yaml`) has two keys:

| Key | Default |
|-----|---------|
| `data.parquet_path` | `${oc.env:TEXT_FORWARD_HOME}/examples/passages/passages.parquet` |
| `data.text_column` | `text` |

The example table has the columns `sample_id`, `book_id`, `title`, `author`,
`source_url` and `text` (see `examples/passages/CREDITS.md`). Your table needs
only a text column; give its name in `data.text_column`, and keep an id column
such as `sample_id` to match the output rows to the input. The prompt
reads that column as `{{ text }}`, and it can use any other column by name.
Point `data.parquet_path` at your table, on the command line or in a new data
config:

```bash
dagspace notes pipeline=generate_passages data.parquet_path=/path/to/table.parquet \
    data.text_column=body
```

A table of Gutenberg books can come from the corpus tool (see
[build-gutenberg-corpus.md](build-gutenberg-corpus.md)).

## 5. Change the task

| To change | Edit |
|-----------|------|
| The instruction | `conf/prompt/*.yaml` |
| The answer format | The stage function's post-processing (parse JSON with `dagspaces.common.json_extraction.extract_json_from_text`) |
| The token limit, the temperature | `sampling_params` in `conf/config.yaml` |
| The batch size, the GPU memory | `model.batch_size`, `model.engine_kwargs.*` |
| Failed rows: clamp or fail | `runtime.on_context_overflow`, `runtime.on_template_error`, `runtime.reasoning_fallback` (see [gotchas.md](gotchas.md#edge-case-policies)) |
| More stages | [add-a-stage.md](add-a-stage.md) |

## The orchestrator

`make_dagspace` (`dagspaces/common/dagspace_factory.py`) makes the functions the
framework needs, as in image-forward:

```python
from dagspaces.common.dagspace_factory import make_dagspace
from dagspaces.common.runners.base import DataFrameStageRunner

from .stages.generate import run_generate_stage

_dagspace = make_dagspace(
    __name__,
    name="notes",
    stages={"generate": DataFrameStageRunner("generate", run_generate_stage)},
)

get_stage_registry = _dagspace.get_stage_registry
execute_stage_job = _dagspace.execute_stage_job
run_experiment = _dagspace.run_experiment
```

**Warning:** keep the three names at the bottom as they are. submitit sends
`execute_stage_job` to each SLURM job by its module and name, and
`run_experiment` stops with an error when the module does not bind it under
that name.

`stages=` maps each stage name (the `stage:` of a pipeline node) to a
`StageRunner` instance: a `DataFrameStageRunner(name, fn)` as above, or an
instance of your own runner class (see [add-a-stage.md](add-a-stage.md)).

The signature is `make_dagspace(module, *, name, stages, conf_dir=None,
job_prefix=None, **settings)`. The arguments and settings are the fields of
`OrchestratorHooks` (`dagspaces/common/orchestrator.py`), the per-dagspace
settings of the shared run loop:

| Keyword | Default | Meaning |
|---------|---------|---------|
| `name` | required | The dagspace name, in the W&B run config |
| `conf_dir` | `conf/` beside the module | The dagspace's config folder |
| `job_prefix` | `name.upper()` | The middle part of each stage job name: `<TEXT_FORWARD_JOB_PREFIX>-<job_prefix>-<node>` |
| `output_subdir` | `name` | The folder under the Hydra run folder that holds the outputs |
| `wandb_dagspace` | `lambda cfg: name` | The key of the resumable W&B pipeline run id; return `""` for no resumable id |
| `log_eval_metrics` | does nothing | `fn(logger, metrics, stage)`: a curated W&B view of a stage's metrics. Every numeric metric is mirrored to W&B anyway. |
| `use_srun` | `False` | Pass `slurm_use_srun=True` to submitit |

An unknown keyword is a `TypeError`. A dagspace with no `wandb_logger` module
gets a generic W&B shim, with the W&B project `name` unless `wandb.project`
says otherwise.

## The hand-written form

The dagspaces written before `make_dagspace` have the same parts, by hand:

- `cli.py`: `main = make_cli(run_experiment)` (from `dagspaces.common.cli`).
- `runners/__init__.py`: `get_stage_registry()` with lazy imports.
- `orchestrator.py`: for an eval dagspace, an `ORCHESTRATOR_HOOKS =
  OrchestratorHooks(...)` and `run_experiment(cfg)` that calls the shared eval
  loop in `dagspaces/common/orchestrator.py` (`dagspaces/mmlu/orchestrator.py` is
  the shortest example).
- `conf/config.yaml`: `hydra.searchpath: [pkg://dagspaces.common.conf]` and the
  defaults list.
