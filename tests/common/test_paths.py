"""The 2 roots (dagspaces/common/paths.py), the project search-path plugin, and
ensure_dotenv. Ported from image-forward's tests/test_paths.py."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from dagspaces.common import paths, stage_utils

REPO = Path(__file__).resolve().parents[2]
ROOT_VARS = ("TEXT_FORWARD_PROJECT_ROOT", "TRAWLER_PROJECT_ROOT", "TEXT_FORWARD_CONF_ROOTS",
             "TEXT_FORWARD_NO_PROJECT_ROOTS", "TEXT_FORWARD_SERVER_ENV", "TEXT_FORWARD_HOME")


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project repo with 1 config root that adds an mmlu pipeline."""
    root = tmp_path / "proj"
    (root / "conf" / "mmlu" / "pipeline").mkdir(parents=True)
    (root / "conf" / "common" / "data").mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        '[project]\nname = "proj"\n\n[tool.text-forward]\nconf-roots = ["conf", "missing"]\n'
    )
    (root / "conf" / "mmlu" / "pipeline" / "proj_pipeline.yaml").write_text(
        "# @package _global_\npipeline:\n  marker: from_the_project\n"
    )
    for key in ROOT_VARS:
        monkeypatch.delenv(key, raising=False)
    (root / "sub").mkdir()
    monkeypatch.chdir(root / "sub")
    return root


def test_framework_home_is_the_checkout(monkeypatch):
    monkeypatch.delenv("TEXT_FORWARD_HOME", raising=False)
    assert paths.framework_home() == REPO
    assert (paths.framework_home() / "dagspaces" / "common" / "paths.py").is_file()


def test_the_project_is_found_from_a_subfolder(project):
    assert paths.find_project_root() == project.resolve()
    assert paths.project_root() == project.resolve()


def test_the_root_variable_wins_and_the_old_name_still_works(project, monkeypatch, tmp_path):
    monkeypatch.setenv("TRAWLER_PROJECT_ROOT", str(tmp_path))
    assert paths.project_root() == tmp_path
    monkeypatch.setenv("TEXT_FORWARD_PROJECT_ROOT", str(project))
    assert paths.project_root() == project


def test_the_conf_roots_come_from_the_project_pyproject(project):
    assert paths.conf_roots() == [project.resolve() / "conf"]  # "missing" is left out


def test_the_env_var_wins(project, monkeypatch, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setenv("TEXT_FORWARD_CONF_ROOTS", f"{other}:conf")
    assert paths.conf_roots() == [other, project.resolve() / "conf"]


def test_no_project_gives_the_framework(tmp_path, monkeypatch):
    for key in ROOT_VARS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    if paths.find_project_root() is None:
        assert paths.project_root() == paths.framework_home()


def test_this_checkout_names_its_conf_roots(monkeypatch):
    """The cluster launchers (phase 3c), then the project configs (phase 3d)."""
    monkeypatch.delenv("TEXT_FORWARD_CONF_ROOTS", raising=False)
    expected = [REPO / "cluster" / "conf", REPO / "research" / "conf"]
    assert paths.conf_roots(REPO) == [p for p in expected if p.is_dir()]
    assert REPO / "cluster" / "conf" in paths.conf_roots(REPO)


def _compose_mmlu(overrides):
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=str(REPO / "dagspaces" / "mmlu" / "conf"), version_base="1.3"):
            return compose(config_name="config", overrides=overrides)
    finally:
        GlobalHydra.instance().clear()


def test_the_plugin_adds_the_project_pipeline(project):
    assert _compose_mmlu(["pipeline=proj_pipeline"]).pipeline.marker == "from_the_project"


def test_the_plugin_can_be_switched_off(project, monkeypatch):
    monkeypatch.setenv("TEXT_FORWARD_NO_PROJECT_ROOTS", "1")
    with pytest.raises(Exception, match="proj_pipeline"):
        _compose_mmlu(["pipeline=proj_pipeline"])


def test_home_warns_when_no_scripts(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TEXT_FORWARD_HOME", str(tmp_path))
    paths.main()
    out = capsys.readouterr()
    assert out.out.strip() == str(tmp_path)
    assert "no scripts/ folder" in out.err


@pytest.fixture
def fresh_dotenv(monkeypatch):
    monkeypatch.setattr(stage_utils, "_DOTENV_LOADED", False)
    for key in ROOT_VARS + ("TF_TEST_SITE", "TF_TEST_SECRET"):
        monkeypatch.delenv(key, raising=False)
    yield
    for key in ("TEXT_FORWARD_PROJECT_ROOT", "TEXT_FORWARD_HOME", "TF_TEST_SITE", "TF_TEST_SECRET"):
        os.environ.pop(key, None)


def test_server_env_loads_without_a_dot_env(project, fresh_dotenv):
    (project / "server.env").write_text("TF_TEST_SITE=site\n")
    stage_utils.ensure_dotenv()
    assert os.environ["TF_TEST_SITE"] == "site"
    assert os.environ["TEXT_FORWARD_PROJECT_ROOT"] == str(project.resolve())
    assert os.environ["TEXT_FORWARD_HOME"] == str(REPO)


def test_both_files_load_and_the_environment_wins(project, fresh_dotenv, monkeypatch):
    (project / "server.env").write_text("TF_TEST_SITE=site\n")
    (project / ".env").write_text("TF_TEST_SECRET=secret\nTF_TEST_SITE=from_dot_env\n")
    monkeypatch.setenv("TF_TEST_SITE", "from_shell")
    stage_utils.ensure_dotenv()
    assert os.environ["TF_TEST_SECRET"] == "secret"
    assert os.environ["TF_TEST_SITE"] == "from_shell"


def test_server_env_can_be_named(project, fresh_dotenv, tmp_path, monkeypatch):
    other = tmp_path / "site.env"
    other.write_text("TF_TEST_SITE=named\n")
    monkeypatch.setenv("TEXT_FORWARD_SERVER_ENV", str(other))
    stage_utils.ensure_dotenv()
    assert os.environ["TF_TEST_SITE"] == "named"


def test_project_root_refuses_a_missing_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("TEXT_FORWARD_PROJECT_ROOT", str(tmp_path / "gone"))
    with pytest.raises(RuntimeError, match="not a directory"):
        stage_utils.project_root()
