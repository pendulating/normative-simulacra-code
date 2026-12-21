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
column) to `dagspaces/notes/` and renames it. The result has the usual files:

| File | Content |
|------|---------|
| `dagspaces/notes/cli.py` | The CLI |
| `dagspaces/notes/orchestrator.py` | `make_dagspace(...)` with one stage |
| `dagspaces/notes/stages/` | The stage function |
| `dagspaces/notes/conf/config.yaml` | The defaults: the example passages, a model, the prompt |
| `dagspaces/notes/conf/pipeline/` | A pipeline with one node |
| `dagspaces/notes/conf/prompt/` | The prompt |
| `tests/test_notes_dagspace.py` | Tests with a fake model. They need no GPU. |

<!-- TODO(split): confirm the exact file, stage and pipeline names that
scripts/new_dagspace.py writes for text-forward's _template (image-forward
writes stages/describe.py and pipeline/describe_images.yaml) and list them
here; also its options (image-forward: --dest). -->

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
dagspace notes -m hydra/launcher=local pipeline=<pipeline>
```

On a SLURM cluster, write `server.env` first (see
[slurm-and-env.md](slurm-and-env.md)), then send the stage to a GPU job by giving
the node a launcher (for example `slurm_gpu_1x`). Only the launcher changes.

<!-- TODO(split): give the exact local and SLURM commands of the template
pipeline (image-forward uses runtime.stage_launcher=slurm_gpu_1x). -->

The output is a parquet table under
`multirun/<date>_<NAME>/<time>/0/outputs/<stage>/`, with one row per passage and
the model's answer.

To use another model, give a model config or a path:

```bash
dagspace notes -m pipeline=<pipeline> model=qwen3.5-9b/instruct
dagspace notes -m pipeline=<pipeline> model.model_source=/path/to/model
```

## 4. Use your own text

The template reads a parquet table with a text column. `examples/passages/`
holds the example table; make yours with the same columns and point the data
config at it. A table of Gutenberg books can come from the corpus tool (see
[build-gutenberg-corpus.md](build-gutenberg-corpus.md)).

<!-- TODO(split): name the data config keys and the column names of the
template once examples/passages/ and _template/ land. -->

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

from .runners.generate import GenerateRunner

_dagspace = make_dagspace(
    __name__,
    name="notes",
    stages={"generate": GenerateRunner()},
)

get_stage_registry = _dagspace.get_stage_registry
execute_stage_job = _dagspace.execute_stage_job
run_experiment = _dagspace.run_experiment
```

**Warning:** keep the three names at the bottom as they are. submitit sends
`execute_stage_job` to each SLURM job by its module and name.

Give a keyword to `make_dagspace` to change one of its settings; an unknown
keyword is an error. The per-dagspace settings of the older dagspaces
(`OrchestratorHooks`: output subfolder, job-name prefix, W&B project, the
eval-metrics logger) become these settings.

<!-- TODO(split): list make_dagspace's settings (the OrchestratorHooks fields
mapped to keywords) once dagspaces/common/dagspace_factory.py lands, and
whether the runner form above matches its `stages=` argument. -->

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
