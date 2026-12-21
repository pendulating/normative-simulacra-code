# Add a stage

A stage is one node of a pipeline DAG. Adding one to an existing dagspace is a
stage function, a runner, a registry entry and a pipeline node.

## 1. The stage function

`dagspaces/<name>/stages/my_stage.py`. Keep it `(df, cfg) -> df`, so it also
runs outside the orchestrator:

```python
from __future__ import annotations

import pandas as pd


def run_my_stage(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """cfg is the composed config, with the node's overrides merged in."""
    out = df.copy()
    out["n_chars"] = out["text"].str.len()
    return out
```

An LLM stage calls `run_vllm_inference` from `dagspaces.common.vllm_inference`
with the model config, the prompts and the sampling parameters.

## 2. The runner

`dagspaces/<name>/runners/my_stage.py`. For a DataFrame-in, DataFrame-out stage,
subclass `DataFrameStageRunner`: it reads the `dataset` input, calls
`transform`, saves the outputs and returns the row counts.

```python
from __future__ import annotations

from dagspaces.common.runners.base import DataFrameStageRunner


class MyStageRunner(DataFrameStageRunner):
    stage_name = "my_stage"

    def transform(self, df, cfg):
        from ..stages.my_stage import run_my_stage
        return run_my_stage(df, cfg)
```

A stage with other I/O (several outputs, a `metrics.json`, no DataFrame)
subclasses `StageRunner` and implements `run(context) -> StageResult`:

```python
from dagspaces.common.orchestrator import StageResult, collect_outputs
from dagspaces.common.runners.base import StageRunner


class MyMetricsRunner(StageRunner):
    stage_name = "my_metrics"

    def run(self, context):
        dataset_path = context.inputs["dataset"]
        ...  # write to context.output_paths["metrics"]
        outputs = collect_outputs(
            context, {name: spec.optional for name, spec in context.node.outputs.items()}
        )
        return StageResult(outputs=outputs, metadata={"n": 0})
```

`DataFrameStageRunner` (`dagspaces/common/runners/base.py`) also takes the
stage name and function in its constructor, as image-forward writes it. Then
no subclass is needed:

```python
from dagspaces.common.runners.base import DataFrameStageRunner

from .stages.my_stage import run_my_stage

runner = DataFrameStageRunner("my_stage", run_my_stage)   # input_key="dataset" by default
```

This is the form a `make_dagspace` dagspace uses in its `stages=` mapping.

## 3. Register it

`dagspaces/<name>/runners/__init__.py` — add it to `get_stage_registry()`.
Keep the import **inside** the function: the registry is lazy, so the CLI does
not import every stage's dependencies.

```python
_STAGE_REGISTRY = None


def get_stage_registry():
    global _STAGE_REGISTRY
    if _STAGE_REGISTRY is None:
        from .my_stage import MyStageRunner
        _STAGE_REGISTRY = {
            # ... existing entries ...
            "my_stage": MyStageRunner(),
        }
    return _STAGE_REGISTRY.copy()
```

A dagspace made with `make_dagspace` passes its runners as `stages=` instead
(see [add-a-dagspace.md](add-a-dagspace.md)). A project can also add a stage to
a framework dagspace without editing it, by import path in the pipeline (see
[project-repos.md](project-repos.md#project-stages)).

## 4. Add a pipeline node

`dagspaces/<name>/conf/pipeline/my_pipeline.yaml`:

```yaml
# @package _global_
pipeline:
  graph:
    nodes:
      my_stage:
        stage: my_stage
        depends_on: [upstream_node]
        inputs:
          dataset: upstream_node.dataset     # or a source name
        outputs:
          dataset: outputs/my_stage/dataset.parquet
        launcher: slurm_cpu                  # a launcher name (slurm-and-env.md), or null
        overrides:                           # optional, this node only
          my_stage:
            my_param: 42
        wandb_suffix: my_stage
```

## 5. A prompt (LLM stages only)

`dagspaces/<name>/conf/prompt/my_stage.yaml`:

```yaml
# @package _global_
prompt:
  system: |
    You are ...
  user_template: |
    Given {text}, produce ...
```

Select it in the pipeline's or the dagspace's defaults list
(`- /prompt: my_stage`), or on the command line (`prompt=my_stage`).

## 6. Test

Write a test with a fake model (no GPU) next to the dagspace's tests, then run
the stage on a few rows:

```bash
dagspace <name> -m hydra/launcher=local pipeline=my_pipeline \
  runtime.debug=true runtime.sample_n=5
```

The outputs are under the run folder (`multirun/<date>_<name>/<time>/0/`), in
`outputs/my_stage/`.
