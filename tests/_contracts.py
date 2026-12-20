"""Per-dagspace contract checks, shared by tests/research and tests/cvpr27.

The same assertions tests/common makes for framework dagspaces (CLI search path,
W&B shim, orchestrator hooks), written once for the dagspaces that leave the
framework in the split. When those tests move to their own repos, this file goes
with them; it imports only framework code.
"""

from __future__ import annotations

import importlib
import inspect
import os
import re

from dagspaces.common.orchestrator import OrchestratorHooks
from dagspaces.common.wandb_logger import WandbConfig as BaseWandbConfig
from dagspaces.common.wandb_logger import WandbLogger as BaseWandbLogger
from tests.boundaries import folder, package

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAND_ROLLED_THINKING_CHECK = re.compile(r"=\s*not\s+bool\(\s*ctk[\.\[]", re.MULTILINE)


def check_cli(dagspace: str) -> None:
    """tests/common/test_cli_factory.py: own conf/, not common's; has help text."""
    mod = importlib.import_module(f"{package(dagspace)}.cli")
    config_path = mod.main.trawler_config_dir
    assert config_path == str(folder(dagspace) / "conf")
    assert os.path.isfile(os.path.join(config_path, "config.yaml"))
    assert config_path != os.path.join(REPO_ROOT, "dagspaces", "common", "conf")
    assert callable(mod.main)
    assert (mod.main.__wrapped__.__doc__ or "").strip(), f"{dagspace} entry point has no help text"


def check_wandb_shim(dagspace, project, experiment, prefix, full_column_stages,
                     extra_internal_columns=None) -> None:
    """tests/common/test_wandb_shim.py, every per-dagspace check."""
    mod = importlib.import_module(f"{package(dagspace)}.wandb_logger")
    d = mod.WandbConfig.trawler_shim_defaults
    assert d["default_project"] == project
    assert d["default_experiment_name"] == experiment
    assert d["env_var_prefix"] == prefix
    assert d["dagspace_name"] == dagspace
    assert set(d["full_column_stages"]) == set(full_column_stages)
    if extra_internal_columns is not None:
        assert set(d["extra_internal_columns"]) == set(extra_internal_columns)
        assert set(d["full_column_key_prefixes"]) == {f"{s}/" for s in full_column_stages}
    assert callable(getattr(mod, "pipeline_run_id", None))
    assert f'ensure_local_tmpdir("{dagspace}")' in inspect.getsource(mod)
    assert issubclass(mod.WandbConfig, BaseWandbConfig)
    assert issubclass(mod.WandbLogger, BaseWandbLogger)
    assert mod.WandbConfig.__module__ == mod.WandbLogger.__module__ == mod.__name__
    sig = inspect.signature(mod.WandbLogger.__init__)
    for name in ("cfg", "stage", "run_id", "run_config", "wandb_id", "resume"):
        assert name in sig.parameters, f"{dagspace} logger lacks {name!r}"


def check_orchestrator_hooks(dagspace, output_subdir, job_prefix, wandb_dagspace,
                             use_srun=False) -> None:
    """tests/common/test_run_experiment.py: hooks and the pre-refactor params."""
    from omegaconf import OmegaConf

    module_path = f"{package(dagspace)}.orchestrator"
    mod = importlib.import_module(module_path)
    hooks = mod.ORCHESTRATOR_HOOKS
    assert isinstance(hooks, OrchestratorHooks)
    assert hooks.dagspace_module == module_path
    assert isinstance(mod.get_stage_registry(), dict)
    assert hooks.dagspace_name == dagspace
    assert hooks.output_subdir == output_subdir
    assert hooks.job_prefix == job_prefix
    assert hooks.use_srun is use_srun
    assert hooks.wandb_dagspace(OmegaConf.create({})) == wandb_dagspace


def check_registry(dagspace: str, n_stages: int) -> None:
    """tests/common/test_eval_base.py: full registry, keys agree with stage_name."""
    registry = importlib.import_module(f"{package(dagspace)}.runners").get_stage_registry()
    assert len(registry) == n_stages, f"{dagspace}: {sorted(registry)}"
    for stage, runner in registry.items():
        assert runner.stage_name == stage, f"{dagspace}.{stage}: stage_name={runner.stage_name!r}"
