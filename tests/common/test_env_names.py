"""The renamed environment variables (dagspaces/common/env_names.py, split phase 3b)."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

from dagspaces.common import env_names, stage_utils
from dagspaces.common.env_names import RENAMED, alias_legacy_env, getenv

REPO = Path(__file__).resolve().parents[2]
ALIASES_SH = REPO / "scripts" / "ops" / "env_aliases.sh"


def test_every_new_name_has_the_prefix_and_old_names_are_unique():
    assert all(new.startswith(env_names.PREFIX) for new in RENAMED)
    assert len(set(RENAMED.values())) == len(RENAMED)


def test_an_old_name_fills_the_new_one():
    env = {"TRAWLER_MODEL_ZOO": "/zoo", "UAIR_VLLM_STREAMING_DISABLE": "1"}
    filled = alias_legacy_env(env)
    assert env["TEXT_FORWARD_MODEL_ZOO"] == "/zoo"
    assert env["TEXT_FORWARD_VLLM_STREAMING_DISABLE"] == "1"
    assert set(filled) == {"TRAWLER_MODEL_ZOO", "UAIR_VLLM_STREAMING_DISABLE"}


def test_a_set_name_is_never_overwritten():
    env = {"TEXT_FORWARD_MODEL_ZOO": "/new", "TRAWLER_MODEL_ZOO": "/old"}
    alias_legacy_env(env)
    assert env == {"TEXT_FORWARD_MODEL_ZOO": "/new", "TRAWLER_MODEL_ZOO": "/old"}


def test_a_new_name_fills_the_old_one_except_slurm_partition():
    env = {"TEXT_FORWARD_DRIVER_VENV": "/v", "TEXT_FORWARD_SLURM_PARTITION": "p"}
    alias_legacy_env(env)
    assert env["TRAWLER_DRIVER_VENV"] == "/v"
    assert "SLURM_PARTITION" not in env  # SLURM's own variable


def test_getenv_falls_back_to_the_old_name():
    assert getenv("TEXT_FORWARD_SAMPLE_SEED", "777", environ={"UAIR_SAMPLE_SEED": "1"}) == "1"
    assert getenv("TEXT_FORWARD_SAMPLE_SEED", "777", environ={}) == "777"
    assert getenv("TEXT_FORWARD_SAMPLE_SEED", environ={"TEXT_FORWARD_SAMPLE_SEED": "2",
                                                       "UAIR_SAMPLE_SEED": "1"}) == "2"


def test_ensure_dotenv_applies_the_aliases(tmp_path, monkeypatch):
    (tmp_path / "server.env").write_text("TRAWLER_VENV_ACTIVATE=/old/activate\n")
    for key in ("TEXT_FORWARD_PROJECT_ROOT", "TRAWLER_PROJECT_ROOT", "TEXT_FORWARD_SERVER_ENV",
                "TEXT_FORWARD_VENV_ACTIVATE", "TRAWLER_VENV_ACTIVATE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(stage_utils, "_DOTENV_LOADED", False)
    monkeypatch.chdir(tmp_path)
    try:
        stage_utils.ensure_dotenv()
        assert os.environ["TEXT_FORWARD_VENV_ACTIVATE"] == "/old/activate"
    finally:
        for key in ("TEXT_FORWARD_VENV_ACTIVATE", "TRAWLER_VENV_ACTIVATE",
                    "TEXT_FORWARD_PROJECT_ROOT", "TEXT_FORWARD_HOME"):
            os.environ.pop(key, None)


def test_the_shell_aliases_match_the_table():
    pairs = re.findall(r"^_tf_alias (\S+) (\S+)( no-mirror)?$", ALIASES_SH.read_text(), re.M)
    assert {new: old for new, old, _ in pairs} == RENAMED
    assert {old for _, old, flag in pairs if flag} == set(env_names.NOT_MIRRORED)


@pytest.mark.parametrize("old", ["TRAWLER_MODEL_ZOO", "UAIR_SKIP_GPU_SANITIZE"])
def test_the_shell_aliases_work(old):
    new = next(n for n, o in RENAMED.items() if o == old)
    env = {k: v for k, v in os.environ.items() if k not in (new, old)}
    out = subprocess.run(["bash", "-uc", f'source "{ALIASES_SH}"; echo "${{{new}}}"'],
                         env={**env, old: "x"}, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "x"


#: Files that may still name an old variable: the alias tables, the root
#: lookup, the renamed-key table, and tests of the old names.
_MAY_NAME_OLD = {
    "dagspaces/common/env_names.py", "scripts/ops/env_aliases.sh", "dagspaces/common/paths.py",
    "dagspaces/common/stage_utils.py", "tests/common/test_paths.py", "tests/common/test_env_names.py",
    "server.env.example",  # its table of renamed keys
}
_DATED = re.compile(r"^(wiki/changelog/|wiki/\d{4}-\d\d-\d\d|wiki/[a-z_]+/\d{4}-\d\d-\d\d|wiki/jul\d|"
                    r"notebooks/colm-camera-ready/|papers/)")


def test_no_code_reads_an_old_name():
    old = sorted((o for o in RENAMED.values() if o != "SLURM_PARTITION"), key=len, reverse=True)
    pattern = re.compile(r"\b(%s)\b" % "|".join(old))
    files = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True).stdout.split()
    hits = []
    for f in files:
        if f in _MAY_NAME_OLD or _DATED.match(f) or not (REPO / f).is_file():
            continue
        try:
            text = (REPO / f).read_text()
        except UnicodeDecodeError:
            continue
        # A shell fallback ${NEW:-${OLD...}} names the old one on purpose.
        hits += [f"{f}: {m.group(1)}" for m in pattern.finditer(text)
                 if "${TEXT_FORWARD_" not in text[max(0, m.start() - 60):m.start()]]
    assert not hits, "read the TEXT_FORWARD_ name instead:\n" + "\n".join(hits)


def test_no_launcher_reads_slurm_partition():
    launchers = [*(REPO / "dagspaces" / "common" / "conf" / "hydra" / "launcher").glob("*.yaml"),
                 *(REPO / "cluster" / "conf").rglob("hydra/launcher/*.yaml")]
    assert launchers
    assert not [p.name for p in launchers if "oc.env:SLURM_PARTITION" in p.read_text()]
