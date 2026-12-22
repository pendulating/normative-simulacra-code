"""This cluster's launchers (cluster/conf/common/hydra/launcher, split phase 3c)
take the place of the framework's generic ones, in a Hydra compose and in the
per-node launcher loader."""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from dagspaces.common import orchestrator
from dagspaces.common.paths import conf_roots, framework_home

REPO = Path(__file__).resolve().parents[2]
CLUSTER = REPO / "cluster" / "conf" / "common" / "hydra" / "launcher"
NAMES = sorted(p.stem for p in CLUSTER.glob("*.yaml"))


@pytest.fixture(autouse=True)
def project_roots(monkeypatch):
    for key in ("TEXT_FORWARD_NO_PROJECT_ROOTS", "TEXT_FORWARD_CONF_ROOTS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(REPO)
    # ensure_dotenv() exports it before any compose; the launchers source the
    # framework's scripts/ops from it (as text-forward's generic launchers do).
    monkeypatch.setenv("TEXT_FORWARD_HOME", str(framework_home()))


def test_the_cluster_conf_root_is_on():
    assert REPO / "cluster" / "conf" in conf_roots(REPO)


@pytest.mark.parametrize("name", NAMES)
def test_the_per_node_loader_takes_the_cluster_launcher(name):
    for ds in ("goldcoin_hipaa", "training", "eval_all"):
        path = orchestrator._find_launcher_file(str(framework_home() / "dagspaces" / ds / "conf"), name)
        assert Path(path) == CLUSTER / f"{name}.yaml", ds


@pytest.mark.parametrize("name", ["slurm_gpu_1x", "slurm_monitor", "slurm_train_4x"])
def test_a_compose_takes_the_cluster_launcher(name):
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=str(framework_home() / "dagspaces" / "goldcoin_hipaa" / "conf"),
                                   version_base=None):
            cfg = compose(config_name="config", overrides=[f"hydra/launcher={name}"],
                          return_hydra_config=True)
    finally:
        GlobalHydra.instance().clear()
    assert "source ~/.bashrc" in list(cfg.hydra.launcher.setup)


GPU_LAUNCHERS = [n for n in NAMES if n.startswith(("slurm_gpu_", "slurm_train_", "slurm_sae_"))]


@pytest.mark.parametrize("name", GPU_LAUNCHERS)
def test_a_gpu_launcher_sets_the_nodes_cuda_home(name):
    # sbatch passes on the submitting shell's CUDA_HOME (the login node's
    # cuda-12.8, absent on g3), and FlashInfer JIT-builds kernels with
    # $CUDA_HOME/bin/nvcc: a GPU stage must set its own.
    setup = (CLUSTER / f"{name}.yaml").read_text()
    assert "- export CUDA_HOME=${oc.env:TEXT_FORWARD_CUDA_HOME,/usr/local/cuda}" in setup
