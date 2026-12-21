"""The generic launchers in dagspaces/common/conf/hydra/launcher (split phase 3c).

A project's cluster launchers (here cluster/conf/common/hydra/launcher) take
their place by name. These tests switch the project roots off and check the
framework set on its own: every site setting comes from server.env, and none
of this cluster's details is written in.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from dagspaces.common import orchestrator

REPO = Path(__file__).resolve().parents[2]
GENERIC = REPO / "dagspaces" / "common" / "conf" / "hydra" / "launcher"
NAMES = sorted(p.stem for p in GENERIC.glob("*.yaml"))
SITE_KEYS = ("PARTITION", "ACCOUNT", "QOS", "CONSTRAINT", "EXCLUDE", "WCKEY")


def test_the_generic_set():
    assert NAMES == sorted(["local", "slurm_cpu", "slurm_monitor",
                            *(f"slurm_gpu_{n}x" for n in (1, 2, 4)),
                            *(f"slurm_train_{n}x" for n in (1, 2, 3, 4))])


@pytest.mark.parametrize("name", NAMES)
def test_no_cluster_details_are_written_in(name):
    text = (GENERIC / f"{name}.yaml").read_text()
    for literal in ("~/.bashrc", "NCCL_", "/share/", "pierson", "${project_root:}", "matt"):
        assert literal not in text, f"{name}.yaml names {literal!r}; take it from server.env"


@pytest.fixture
def framework_only(monkeypatch):
    monkeypatch.setenv("TEXT_FORWARD_NO_PROJECT_ROOTS", "1")
    monkeypatch.setenv("TEXT_FORWARD_HOME", str(REPO))
    monkeypatch.setenv("TEXT_FORWARD_PROJECT_ROOT", str(REPO))
    for key in SITE_KEYS:
        monkeypatch.delenv(f"TEXT_FORWARD_SLURM_{key}", raising=False)
    GlobalHydra.instance().clear()
    yield
    GlobalHydra.instance().clear()


def _launcher(name: str):
    with initialize_config_dir(config_dir=str(REPO / "dagspaces" / "mmlu" / "conf"), version_base=None):
        cfg = compose(config_name="config", overrides=[f"hydra/launcher={name}"],
                      return_hydra_config=True)
    return OmegaConf.to_container(cfg.hydra.launcher, resolve=True)


@pytest.mark.parametrize("name", [n for n in NAMES if n != "local"])
def test_unset_site_settings_resolve_to_null(framework_only, name):
    launcher = _launcher(name)
    for key in ("partition", "account", "qos", "constraint", "exclude"):
        assert launcher[key] is None, key
    assert launcher["additional_parameters"]["wckey"] == ""
    assert any("scripts/ops/load_server_env.sh" in line for line in launcher["setup"])


def test_site_settings_come_from_the_environment(framework_only, monkeypatch):
    monkeypatch.setenv("TEXT_FORWARD_SLURM_PARTITION", "gpu")
    monkeypatch.setenv("TEXT_FORWARD_SLURM_QOS", "high")
    launcher = _launcher("slurm_gpu_2x")
    assert (launcher["partition"], launcher["qos"], launcher["gpus_per_node"]) == ("gpu", "high", 2)


def test_the_per_node_loader_finds_the_generic_launcher(framework_only):
    path = orchestrator._find_launcher_file(str(REPO / "dagspaces" / "mmlu" / "conf"), "slurm_gpu_1x")
    assert Path(path) == GENERIC / "slurm_gpu_1x.yaml"


@pytest.fixture(autouse=True)
def no_server_env(monkeypatch):
    """slurm_job_prefix runs ensure_dotenv; loading server.env here would leak
    JUDGE_SERVER_URL and the rest into every later test."""
    from dagspaces.common import stage_utils

    monkeypatch.setattr(stage_utils, "_DOTENV_LOADED", True)


def _executor_params(tmp_path, **site):
    cfg = OmegaConf.create({"timeout_min": 5, "mem_gb": 4, "setup": [], **site})
    executor = orchestrator.create_submitit_executor(cfg, "probe", str(tmp_path))
    return getattr(executor, "_executor", executor).parameters


def test_null_site_settings_are_left_out_of_sbatch(tmp_path):
    params = _executor_params(tmp_path, partition=None, account="lab", qos="")
    assert "partition" not in params and "qos" not in params
    assert params["account"] == "lab"


def test_job_names_take_the_prefix(tmp_path, monkeypatch):
    monkeypatch.setenv("TEXT_FORWARD_JOB_PREFIX", "proj")
    assert _executor_params(tmp_path)["job_name"] == "proj-probe"
    monkeypatch.delenv("TEXT_FORWARD_JOB_PREFIX")
    monkeypatch.setenv("USER", "someone")
    assert orchestrator.slurm_job_prefix() == "someone"
