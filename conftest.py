"""The pytest setup of the repo: markers and path fixtures.

The markers (pyproject.toml registers them):
    gpu    the test needs a CUDA GPU
    slurm  the test submits a SLURM job
    data   the test reads data that is not in git (the model zoo, outputs/,
           another project's corpus); it skips when the data is absent

A clean clone runs:  pytest -m "not gpu and not slurm and not data"

Data outside the repo is found through server.env; tests/site_paths.py lists
the variables.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.site_paths import env_path

REPO = Path(__file__).resolve().parent


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """The repo root."""
    return REPO


@pytest.fixture(scope="session")
def model_zoo() -> Path:
    """The model zoo folder (TEXT_FORWARD_MODEL_ZOO). The test skips when it is not set."""
    zoo = env_path("TEXT_FORWARD_MODEL_ZOO")
    if zoo is None or not zoo.is_dir():
        pytest.skip("TEXT_FORWARD_MODEL_ZOO is not set or is not a folder")
    return zoo

