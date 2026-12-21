"""The orchestrator of the template dagspace.

Add a stage: write a function `(df, cfg) -> DataFrame` in stages/, and add a
runner for it to `stages=` below. A pipeline node then names it with `stage:`.
A pipeline can also name a runner of another package by import path
(`pipeline.stage_runners`, see dagspaces/common/orchestrator.py
`stage_registry_for`).
"""

from dagspaces.common.dagspace_factory import make_dagspace
from dagspaces.common.runners.base import DataFrameStageRunner

from .stages.generate import run_generate_stage

_dagspace = make_dagspace(
    __name__,
    name="template",
    stages={"generate": DataFrameStageRunner("generate", run_generate_stage)},
)

# Submitit imports these names in each SLURM job. Do not change the names.
get_stage_registry = _dagspace.get_stage_registry
execute_stage_job = _dagspace.execute_stage_job
run_experiment = _dagspace.run_experiment
