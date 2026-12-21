"""Build the orchestrator functions of a dagspace from its stage runners.

Same public name and signature as image-forward's ``dagspace_factory``. A
dagspace ``orchestrator.py`` must give 3 module functions:
``get_stage_registry``, ``execute_stage_job`` (submitit runs it in each SLURM
job) and ``run_experiment`` (the CLI calls it). ``make_dagspace`` makes them::

    from dagspaces.common.dagspace_factory import make_dagspace
    from dagspaces.common.runners.base import DataFrameStageRunner
    from .stages.generate import run_generate_stage

    _dagspace = make_dagspace(
        __name__,
        name="mydagspace",
        stages={"generate": DataFrameStageRunner("generate", run_generate_stage)},
    )
    get_stage_registry = _dagspace.get_stage_registry
    execute_stage_job = _dagspace.execute_stage_job
    run_experiment = _dagspace.run_experiment

The CLI is then ``main = make_cli(run_experiment)`` (``dagspaces/common/cli.py``).

**Warning:** bind the 3 functions to module names that are the same as the
function names, as in the example. Submitit pickles ``execute_stage_job`` by
its module and name, and the SLURM job imports it again from that module.
``run_experiment`` stops with an error when the names do not agree.

How it maps onto this repo's run loop
-------------------------------------
The functions run the shared loop of ``dagspaces/common/orchestrator.py``
(``run_experiment`` / ``execute_stage``) with an ``OrchestratorHooks`` built
from the arguments; the dagspaces written with ``ORCHESTRATOR_HOOKS`` by hand
use the same loop. The hook fields that are not arguments are the
``**settings`` (``DEFAULT_SETTINGS``); image-forward's settings name its own
loop's switches, so the two sets differ. A pipeline may add runners by
import path (``pipeline.stage_runners``, see ``stage_registry_for``). A
dagspace with no ``wandb_logger`` module gets a generic W&B shim.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from typing import Any

from omegaconf import DictConfig

from dagspaces.common.orchestrator import (
    OrchestratorHooks,
    execute_stage,
    run_experiment as _run_experiment,
)
from dagspaces.common.runners.base import StageRunner


def _no_eval_metrics(logger: Any, metrics: dict[str, Any], stage: str) -> None:
    """The default ``log_eval_metrics``: nothing beyond the generic mirror.

    The run loop already writes every numeric metric of a stage to W&B
    (``metrics_sync``); a dagspace adds a curated view with its own hook.
    """


#: The settings of a new dagspace, the ``OrchestratorHooks`` fields that are
#: not arguments of ``make_dagspace``. ``None`` means "derived from ``name``":
#: ``output_subdir`` (the folder under the Hydra output dir) is ``name``, and
#: ``wandb_dagspace`` (the key of the resumable W&B pipeline run id) returns
#: ``name``.
DEFAULT_SETTINGS: dict[str, Any] = dict(
    output_subdir=None,
    log_eval_metrics=_no_eval_metrics,
    wandb_dagspace=None,
    use_srun=False,
)

_FIXED = ("dagspace_module", "dagspace_name", "job_prefix", "config_dir")


@dataclass(frozen=True)
class Dagspace:
    """The orchestrator functions and the settings of one dagspace."""

    settings: OrchestratorHooks
    get_stage_registry: Callable[[], dict[str, StageRunner]]
    execute_stage_job: Callable[[dict[str, Any]], dict[str, Any]]
    run_experiment: Callable[[DictConfig], None]


def make_dagspace(
    module: str,
    *,
    name: str,
    stages: Mapping[str, StageRunner],
    conf_dir: str | None = None,
    job_prefix: str | None = None,
    **settings: Any,
) -> Dagspace:
    """Make the orchestrator functions of a dagspace.

    Args:
        module: The ``__name__`` of the orchestrator module.
        name: The dagspace name (W&B run config, the default job prefix,
            output folder and W&B project).
        stages: The stage name of each runner, as the pipeline nodes use it.
        conf_dir: The ``conf/`` folder. The default is ``conf/`` beside the module.
        job_prefix: The SLURM job name part. The default is ``name.upper()``.
        **settings: Changes to ``DEFAULT_SETTINGS``: ``output_subdir``,
            ``log_eval_metrics(logger, metrics, stage)``, ``wandb_dagspace(cfg)``,
            ``use_srun`` (the ``OrchestratorHooks`` fields).
    """
    allowed = {f.name for f in fields(OrchestratorHooks)} - set(_FIXED)
    unknown = set(settings) - allowed
    if unknown:
        raise TypeError(
            f"make_dagspace: unknown settings {sorted(unknown)}; known: {sorted(allowed)}"
        )
    if conf_dir is None:
        source = getattr(sys.modules.get(module), "__file__", None)
        if not source:
            raise ValueError(f"make_dagspace: module {module!r} has no file; give conf_dir")
        conf_dir = os.path.join(os.path.dirname(os.path.abspath(source)), "conf")

    merged = {**DEFAULT_SETTINGS, **settings}
    if merged["output_subdir"] is None:
        merged["output_subdir"] = name
    if merged["wandb_dagspace"] is None:
        merged["wandb_dagspace"] = lambda cfg: name

    hooks = OrchestratorHooks(
        dagspace_module=module,
        dagspace_name=name,
        job_prefix=job_prefix or name.upper(),
        config_dir=conf_dir,
        **merged,
    )
    registry: dict[str, StageRunner] = dict(stages)

    def get_stage_registry() -> dict[str, StageRunner]:
        return dict(registry)

    def execute_stage_job(context_data: dict[str, Any]) -> dict[str, Any]:
        """Run one stage. Submitit calls this function in the SLURM job."""
        return execute_stage(context_data, hooks, get_stage_registry())

    def run_experiment(cfg: DictConfig) -> None:
        """Run the pipeline of the config."""
        _check_bound(module, execute_stage_job)
        _run_experiment(
            cfg, hooks, stage_registry=get_stage_registry(), execute_fn=execute_stage_job
        )

    # Give the functions the module and name that the orchestrator module binds
    # them to. Then pickle sends a reference, not a copy of the closure.
    for fn in (get_stage_registry, execute_stage_job, run_experiment):
        fn.__module__ = module
        fn.__qualname__ = fn.__name__

    return Dagspace(
        settings=hooks,
        get_stage_registry=get_stage_registry,
        execute_stage_job=execute_stage_job,
        run_experiment=run_experiment,
    )


def _check_bound(module: str, execute_stage_job: Callable[..., Any]) -> None:
    """Stop when the module does not bind ``execute_stage_job`` under that name."""
    bound = getattr(sys.modules.get(module), "execute_stage_job", None)
    if bound is not execute_stage_job:
        raise RuntimeError(
            f"{module} must bind the function of make_dagspace as "
            "`execute_stage_job = _dagspace.execute_stage_job`. "
            "SLURM jobs import it from the module by that name."
        )
