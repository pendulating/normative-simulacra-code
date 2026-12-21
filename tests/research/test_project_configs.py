"""The project's checkpoint model configs and paper sweeps (research/conf, split
phase 3d) keep their names: ``model=qwen3.5-9b/m2-full-ckpt450`` and
``+sweep=m2_arms_all_2026_08_03`` compose as before, through the search-path
plugin, and are not found when the project roots are off."""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.errors import MissingConfigException

from dagspaces.common.cli import check_sweep_found
from dagspaces.common.paths import project_root
from tests.boundaries import folder

REPO = Path(__file__).resolve().parents[2]
RESEARCH = REPO / "research" / "conf"
CHECKPOINTS = sorted(str(p.relative_to(RESEARCH / "common" / "model").with_suffix(""))
                     for p in (RESEARCH / "common" / "model").rglob("*.yaml"))
SWEEPS = sorted(p.stem for p in (RESEARCH / "eval_all" / "sweep").glob("*.yaml"))


@pytest.fixture(autouse=True)
def project_roots(monkeypatch):
    for key in ("TEXT_FORWARD_NO_PROJECT_ROOTS", "TEXT_FORWARD_CONF_ROOTS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(REPO)
    GlobalHydra.instance().clear()
    yield
    GlobalHydra.instance().clear()


def _compose(dagspace: str, overrides: list[str]):
    with initialize_config_dir(config_dir=str(folder(dagspace) / "conf"), version_base=None):
        return compose(config_name="config", overrides=overrides)


def test_the_moved_sets():
    assert len(CHECKPOINTS) == 63
    assert len(SWEEPS) == 20
    assert all(any(t in n for t in ("sft-", "m2-", "k3-")) for n in CHECKPOINTS)


@pytest.mark.parametrize("model", CHECKPOINTS)
def test_a_checkpoint_composes_and_points_into_the_project(model):
    cfg = _compose("goldcoin_hipaa", [f"model={model}"])
    paths = [cfg.model.model_source, cfg.model.get("lora_path")]
    assert any(str(p).startswith(str(project_root())) for p in paths if p), paths


def test_the_reported_checkpoint():
    cfg = _compose("goldcoin_hipaa", ["model=qwen3.5-9b/m2-full-ckpt450"])
    run = project_root() / "multirun/2026-07-28_grpo_m2_full/21-31-11/cell=full"
    ckpt = run / "grpo_only_online_external/outputs/grpo/checkpoint"
    assert cfg.model.model_source == str(ckpt / "_merged_sft")
    assert cfg.model.lora_path == str(ckpt / "checkpoint-450")


def test_the_vlm_checkpoint():
    cfg = _compose("vlm_geoprivacy_bench", ["model=qwen3.5-9b/sft-ci-vlm"])
    assert cfg.model.lora_path.endswith("checkpoint_vlm_patched")


@pytest.mark.parametrize("sweep", SWEEPS)
def test_a_paper_sweep_composes(sweep):
    cfg = _compose("eval_all", [f"+sweep={sweep}"])
    assert cfg.model.model_source
    check_sweep_found(cfg)


def test_without_the_project_roots_they_are_not_found(monkeypatch):
    monkeypatch.setenv("TEXT_FORWARD_NO_PROJECT_ROOTS", "1")
    with pytest.raises(MissingConfigException):
        _compose("goldcoin_hipaa", ["model=qwen3.5-9b/m2-full-ckpt450"])
    GlobalHydra.instance().clear()
    # Hydra does not fail here: with no sweep/ group it adds `sweep: <name>` and
    # composes the defaults. The entry point refuses that config.
    cfg = _compose("eval_all", [f"+sweep={SWEEPS[0]}"])
    assert cfg.sweep == SWEEPS[0]
    with pytest.raises(RuntimeError, match="no sweep config of that name"):
        check_sweep_found(cfg)


def test_a_misspelled_sweep_still_fails_with_the_roots_on():
    from hydra.errors import ConfigCompositionException

    with pytest.raises((MissingConfigException, ConfigCompositionException)):
        _compose("eval_all", ["+sweep=no_such_sweep"])
