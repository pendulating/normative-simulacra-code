"""Orchestrator for the sae_ontology dagspace.

Thin wrapper over the shared run loop in ``dagspaces/common/orchestrator.py``
(see ``wiki/jul19_orchestrator_unification_plan.md``). The only code below that
is specific to this dagspace is the metric formatter.

Design: ``wiki/sae_ontology/README.md``.
"""

from __future__ import annotations

import os
from typing import Any

from omegaconf import DictConfig

from dagspaces.common.orchestrator import (
    OrchestratorHooks,
)
from dagspaces.common.orchestrator import (
    run_experiment as _run_experiment,
)

# Re-exported for the generic SLURM worker, which recovers the registry via
# ``importlib.import_module("research.dagspaces.sae_ontology.orchestrator").get_stage_registry()``.
from .runners import get_stage_registry  # noqa: F401

_CONF_DIR = os.path.join(os.path.dirname(__file__), "conf")


def _log_stage_metrics(logger, metrics: dict[str, Any], stage: str) -> None:
    """Log the scalar health numbers each stage reports.

    The two that matter for trust: ``ontology_build`` must show a high locate
    rate (probe P4 measured ~100% with the fuzzy fallback), and it must show a
    small ``l1_other_share`` — a large one means the L1 vocabulary missed the
    corpus and the context level is not really a level.
    """
    prefix = f"{stage}/sae"
    flat: dict[str, Any] = {}

    for key, value in metrics.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            flat[f"{prefix}/{key}"] = value

    for level, size in (metrics.get("level_sizes") or {}).items():
        flat[f"{prefix}/level_size/{level}"] = size

    for corpus, stats in (metrics.get("locator") or {}).items():
        for key, value in stats.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                flat[f"{prefix}/locator/{corpus}/{key}"] = value

    for key, value in (metrics.get("planner") or {}).items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            flat[f"{prefix}/planner/{key}"] = value

    if flat:
        logger.log_metrics(flat)


ORCHESTRATOR_HOOKS = OrchestratorHooks(
    dagspace_module="research.dagspaces.sae_ontology.orchestrator",
    dagspace_name="sae_ontology",
    output_subdir="sae_ontology",
    job_prefix="SAEONT",
    config_dir=_CONF_DIR,
    log_eval_metrics=_log_stage_metrics,
    wandb_dagspace=lambda cfg: "sae_ontology",
    use_srun=False,
)


def run_experiment(cfg: DictConfig) -> None:
    """Execute the sae_ontology pipeline."""
    _run_experiment(cfg, ORCHESTRATOR_HOOKS)
