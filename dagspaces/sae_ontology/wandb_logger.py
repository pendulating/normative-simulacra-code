"""W&B logger for the sae_ontology dagspace.

The project is ``sae-ontology``. It stays separate from the benchmark projects:
these runs log ladder sizes and locate rates, not eval metrics, so unioning them
in a dashboard would mean nothing.

Built by ``dagspaces/common/wandb_shim.py``; see that module for the two details
a dagspace must keep here (the import-time ``ensure_local_tmpdir`` call, and the
``pipeline_run_id`` re-export).
"""

from __future__ import annotations

from dagspaces.common.wandb_logger import (
    collect_compute_metadata,
    ensure_local_tmpdir,
    pipeline_run_id,  # re-export: common/orchestrator.make_wandb_logger calls wl.pipeline_run_id on this shim
)
from dagspaces.common.wandb_shim import make_wandb_shim

ensure_local_tmpdir("sae_ontology")

WandbConfig, WandbLogger = make_wandb_shim(
    "sae_ontology",
    default_project="sae-ontology",
    default_experiment_name="SAE-Ontology",
    env_var_prefix="",
    # The activation cache holds no table worth logging — it is billions of
    # floats. Keep every stage on the summary path.
    full_column_stages=frozenset(),
    extra_runtime_keys=[],
)
