"""Paths to data outside the repo, from server.env (never a literal site path).

    TEXT_FORWARD_MODEL_ZOO               the model zoo folder
    TEXT_FORWARD_TEST_N2S4CIR_FICTION10  the n2s4cir fiction10 extraction
                                         (ci_reasoning.parquet, ci_flows.parquet)
    TEXT_FORWARD_TEST_GUTENBERG_TEXTS    a folder of raw Project Gutenberg .txt files

A test that reads one carries ``@pytest.mark.data`` and skips when it is unset.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


@cache
def _site_files() -> dict[str, str]:
    """server.env then .env, read without exporting: loading them into the test
    process would also set VLLM_SERVER_URL, JUDGE_SERVER_URL and the rest."""
    from dotenv import dotenv_values

    values: dict[str, str] = {}
    for name in ("server.env", ".env"):
        if (REPO / name).is_file():
            values.update({k: v for k, v in dotenv_values(REPO / name).items() if v})
    return values


def env_path(var: str, *parts: str) -> Path | None:
    """``$var/parts...`` from the environment, else server.env / .env; None when
    unset. The old name of ``var`` (dagspaces/common/env_names.py) also counts."""
    from dagspaces.common.env_names import getenv

    root = getenv(var) or getenv(var, environ=_site_files())
    return Path(root, *parts) if root else None
