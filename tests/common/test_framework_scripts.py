"""The framework's server and ops scripts take site values from server.env.

Split phase 5: these scripts go to text-forward, so they must not name this
cluster's paths, partitions, nodes or users. Each value they need comes from
server.env (scripts/ops/load_server_env.sh) or has a neutral default.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from dagspaces.common import wandb_logger

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = [
    "scripts/servers/judge_server.sub",
    "scripts/servers/embedding_server.sub",
    "scripts/servers/launch_auxiliary_servers.sh",
    "scripts/ops/activate_stage_venv.sh",
    "scripts/ops/sync_model_registry_to_scratch.sh",
    "dagspaces/common/wandb_logger.py",
]
SITE_LITERALS = ("/share", "/ju/matt", "mwf62", "pierson", "--nodelist=klara")


@pytest.mark.parametrize("path", SCRIPTS)
def test_no_site_literals(path):
    text = (REPO / path).read_text()
    found = [lit for lit in SITE_LITERALS if lit in text]
    assert not found, f"{path} names {found}; take the value from server.env"


@pytest.mark.parametrize("path", [p for p in SCRIPTS if p.endswith((".sh", ".sub"))])
def test_scripts_parse(path):
    subprocess.run(["bash", "-n", str(REPO / path)], check=True)


def _site_env(tmp_path, **keys):
    """An environment with no server.env and no inherited site keys."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("TEXT_FORWARD_", "TRAWLER_", "UAIR_"))}
    env.update(TEXT_FORWARD_PROJECT_ROOT=str(tmp_path),
               TEXT_FORWARD_SERVER_ENV=str(tmp_path / "no-server.env"), **keys)
    return env


def test_sync_model_registry_mirrors_the_models_of_server_env(tmp_path):
    zoo, reg = tmp_path / "zoo", tmp_path / "reg"
    for name in ("a", "b", "c"):
        (zoo / name).mkdir(parents=True)
        (zoo / name / "config.json").write_text("{}")
    script = REPO / "scripts/ops/sync_model_registry_to_scratch.sh"
    env = _site_env(tmp_path, TEXT_FORWARD_MODEL_ZOO=str(zoo), TEXT_FORWARD_MODEL_REGISTRY=str(reg),
                    TEXT_FORWARD_MIRROR_MODELS="a b")
    subprocess.run(["bash", str(script)], env=env, check=True, capture_output=True, text=True)
    assert sorted(p.name for p in reg.iterdir()) == ["a", "b"]
    assert f"src={zoo}/a" in (reg / "a" / ".sync_complete").read_text()


def test_sync_model_registry_needs_names(tmp_path):
    script = REPO / "scripts/ops/sync_model_registry_to_scratch.sh"
    env = _site_env(tmp_path, TEXT_FORWARD_MODEL_ZOO=str(tmp_path), TEXT_FORWARD_MODEL_REGISTRY=str(tmp_path / "r"))
    out = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
    assert out.returncode == 2
    assert "TEXT_FORWARD_MIRROR_MODELS" in out.stderr


def test_unset_ffmpeg_libdir_leaves_ld_library_path(tmp_path):
    script = REPO / "scripts/ops/activate_stage_venv.sh"
    env = _site_env(tmp_path, LD_LIBRARY_PATH="/x/lib")
    out = subprocess.run(["bash", "-c", f'source "{script}" >/dev/null; echo "$LD_LIBRARY_PATH"'],
                         env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "/x/lib"


class TestEnsureLocalTmpdir:
    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch):
        monkeypatch.delenv("TEXT_FORWARD_NETWORK_FS_PREFIXES", raising=False)
        monkeypatch.setattr(os, "makedirs", lambda *a, **k: None)  # no dirs on /scratch
        self.monkeypatch = monkeypatch

    def _run(self, tmpdir):
        self.monkeypatch.setenv("TMPDIR", tmpdir)
        wandb_logger.ensure_local_tmpdir("tf_test_dagspace")
        return os.environ["TMPDIR"]

    def test_a_set_tmpdir_is_kept_without_network_prefixes(self):
        assert self._run("/nfs/me/tmp") == "/nfs/me/tmp"

    def test_a_tmpdir_on_a_network_prefix_is_replaced(self):
        self.monkeypatch.setenv("TEXT_FORWARD_NETWORK_FS_PREFIXES", "/home:/nfs/")
        new = self._run("/nfs/me/tmp")
        assert new.startswith(("/scratch/", "/tmp/")) and new.endswith("/tf_test_dagspace")

    def test_a_prefix_matches_whole_path_parts(self):
        self.monkeypatch.setenv("TEXT_FORWARD_NETWORK_FS_PREFIXES", "/nfs")
        assert self._run("/nfsroot/tmp") == "/nfsroot/tmp"
