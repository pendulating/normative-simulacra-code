"""The framework's model configs and data roots name no site path (split phase 3d).

Every framework model config takes its weights from the zoo named in server.env
(``${oc.env:TEXT_FORWARD_MODEL_ZOO}/<model folder>``). Fine-tuned checkpoints are
project configs (``research/conf/common/model``), so no framework model config
points into a project's ``multirun/`` or ``outputs/``. The Gutenberg cache
defaults to the project root, as the benchmark data does.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from tests.boundaries import FRAMEWORK, folder

REPO = Path(__file__).resolve().parents[2]
ZOO_SOURCE = re.compile(r"^\$\{oc\.env:TEXT_FORWARD_MODEL_ZOO\}/[^/]+$")


def _framework_conf_files() -> list[Path]:
    return sorted(p for ds in FRAMEWORK for p in (folder(ds) / "conf").rglob("*.yaml"))


def _framework_model_files() -> list[Path]:
    return sorted(p for ds in FRAMEWORK if (folder(ds) / "conf" / "model").is_dir()
                  for p in (folder(ds) / "conf" / "model").rglob("*.yaml"))


def _rel(p: Path) -> str:
    return str(p.relative_to(REPO))


def test_there_are_framework_model_configs():
    assert len(_framework_model_files()) >= 40


@pytest.mark.parametrize("path", _framework_model_files(), ids=_rel)
def test_model_source_comes_from_the_zoo(path):
    # Read without resolving: the interpolation text is what is checked.
    source = OmegaConf.to_container(OmegaConf.load(path), resolve=False)["model"]["model_source"]
    assert ZOO_SOURCE.match(source), (
        f"{_rel(path)}: model_source {source!r} is not "
        "${oc.env:TEXT_FORWARD_MODEL_ZOO}/<model folder>")


@pytest.mark.parametrize("path", _framework_model_files(), ids=_rel)
def test_no_framework_model_config_is_a_project_checkpoint(path):
    text = path.read_text()
    assert "project_root" not in text and "lora_path" not in text, (
        f"{_rel(path)} loads a project's checkpoint; it belongs in "
        "research/conf/common/model (or research/conf/<dagspace>/model)")


@pytest.mark.parametrize("path", _framework_conf_files(), ids=_rel)
def test_no_framework_config_names_a_site_path(path):
    assert "/share/" not in path.read_text(), (
        f"{_rel(path)} names a /share path; take it from server.env")


@pytest.fixture
def framework_only(monkeypatch):
    monkeypatch.setenv("TEXT_FORWARD_NO_PROJECT_ROOTS", "1")
    monkeypatch.setenv("TEXT_FORWARD_MODEL_ZOO", "/the/zoo")
    GlobalHydra.instance().clear()
    yield
    GlobalHydra.instance().clear()


def _compose(dagspace: str, overrides: list[str]):
    with initialize_config_dir(config_dir=str(folder(dagspace) / "conf"), version_base=None):
        return compose(config_name="config", overrides=overrides)


@pytest.mark.parametrize("dagspace,model,expected", [
    ("goldcoin_hipaa", "qwen3.5-9b/instruct", "/the/zoo/Qwen3.5-9B"),
    ("mmlu", "gpt-oss-20b/instruct", "/the/zoo/GPT-OSS-20B"),
    ("vlm_geoprivacy_bench", "qwen3-vl-8b/instruct", "/the/zoo/Qwen3-VL-8B-Instruct"),
])
def test_a_model_resolves_under_the_zoo(framework_only, dagspace, model, expected):
    cfg = _compose(dagspace, [f"model={model}"])
    assert cfg.model.model_source == expected


@pytest.fixture
def no_server_env(monkeypatch):
    """Keep ensure_dotenv from loading server.env, which sets GUTENBERG_CACHE_ROOT."""
    from dagspaces.common import stage_utils

    monkeypatch.setattr(stage_utils, "_DOTENV_LOADED", True)


def test_the_gutenberg_cache_defaults_to_the_project_root(no_server_env, monkeypatch, tmp_path):
    from dagspaces.common.gutenberg.paths import cache_root

    monkeypatch.delenv("GUTENBERG_CACHE_ROOT", raising=False)
    monkeypatch.setenv("TEXT_FORWARD_PROJECT_ROOT", str(tmp_path))
    assert cache_root() == tmp_path / "data" / "gutenberg_cache"
    assert cache_root().is_dir()


def test_gutenberg_cache_root_wins(no_server_env, monkeypatch, tmp_path):
    from dagspaces.common.gutenberg.paths import cache_root

    monkeypatch.setenv("GUTENBERG_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setenv("TEXT_FORWARD_PROJECT_ROOT", str(tmp_path / "project"))
    assert cache_root() == tmp_path / "cache"
