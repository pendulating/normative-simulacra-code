"""Renamed environment variables: one ``TEXT_FORWARD_`` prefix (split phase 3b).

Until 2026-12-20 the settings used three prefixes: ``TRAWLER_`` (this repo),
``UAIR_`` (its first name), and a bare ``SLURM_PARTITION``, which SLURM also
sets inside every job and srun reads as an input. All code reads the new names.
The old names stay readable for one release: ``alias_legacy_env`` (run by
``ensure_dotenv``) copies an old name to its new one when only the old one is
set, so an existing ``server.env`` or shell keeps working. It also copies a new
name back to its old one, so scripts outside the repo that still read the old
name keep working (except ``SLURM_PARTITION``, which belongs to SLURM).
``scripts/ops/env_aliases.sh`` does the same for shell scripts; a test keeps the
two lists equal.

This module imports only the standard library.
"""

from __future__ import annotations

import os
from collections.abc import MutableMapping

PREFIX = "TEXT_FORWARD_"

#: new name -> old name.
RENAMED: dict[str, str] = {
    # Roots and venvs.
    "TEXT_FORWARD_PROJECT_ROOT": "TRAWLER_PROJECT_ROOT",
    "TEXT_FORWARD_VENV_ACTIVATE": "TRAWLER_VENV_ACTIVATE",
    "TEXT_FORWARD_DRIVER_VENV": "TRAWLER_DRIVER_VENV",
    "TEXT_FORWARD_SCRATCH_VENV": "TRAWLER_SCRATCH_VENV",
    "TEXT_FORWARD_STAGE_PYTHON": "TRAWLER_STAGE_PYTHON",
    "TEXT_FORWARD_SAE_VENV": "TRAWLER_SAE_VENV",
    "TEXT_FORWARD_SAE_VENV_ACTIVATE": "TRAWLER_SAE_VENV_ACTIVATE",
    "TEXT_FORWARD_FFMPEG_LIBDIR": "TRAWLER_FFMPEG_LIBDIR",
    # Models.
    "TEXT_FORWARD_MODEL_ZOO": "TRAWLER_MODEL_ZOO",
    "TEXT_FORWARD_MODEL_REGISTRY": "TRAWLER_MODEL_REGISTRY",
    # SLURM.
    "TEXT_FORWARD_SLURM_PARTITION": "SLURM_PARTITION",
    "TEXT_FORWARD_SLURM_BIN": "TRAWLER_SLURM_BIN",
    "TEXT_FORWARD_EVAL_INFER_LAUNCHER": "TRAWLER_EVAL_INFER_LAUNCHER",
    # GPUs and vLLM.
    "TEXT_FORWARD_SKIP_GPU_SANITIZE": "UAIR_SKIP_GPU_SANITIZE",
    "TEXT_FORWARD_TENSOR_PARALLEL_SIZE": "UAIR_TENSOR_PARALLEL_SIZE",
    "TEXT_FORWARD_VERIFY_DEBUG": "UAIR_VERIFY_DEBUG",
    "TEXT_FORWARD_SAMPLE_SEED": "UAIR_SAMPLE_SEED",
    "TEXT_FORWARD_VLLM_LOG_EVERY": "UAIR_VLLM_LOG_EVERY",
    # Streaming output: in-flight streaming dirs and resume read these.
    "TEXT_FORWARD_VLLM_STREAMING_DISABLE": "UAIR_VLLM_STREAMING_DISABLE",
    "TEXT_FORWARD_VLLM_STREAMING_DIR_OVERRIDE": "UAIR_VLLM_STREAMING_DIR_OVERRIDE",
    "TEXT_FORWARD_VLLM_STREAMING_CHUNK_SIZE": "UAIR_VLLM_STREAMING_CHUNK_SIZE",
    # Tests.
    "TEXT_FORWARD_TEST_N2S4CIR_FICTION10": "TRAWLER_TEST_N2S4CIR_FICTION10",
    "TEXT_FORWARD_TEST_GUTENBERG_TEXTS": "TRAWLER_TEST_GUTENBERG_TEXTS",
    "TEXT_FORWARD_SLOW_PARITY_TESTS": "UAIR_SLOW_PARITY_TESTS",
}

#: Old names that are never set from the new ones.
NOT_MIRRORED = frozenset({"SLURM_PARTITION"})


def legacy_name(name: str) -> str | None:
    """The old name of ``name``, or None."""
    return RENAMED.get(name)


def getenv(name: str, default: str | None = None, environ=None) -> str | None:
    """``name``, else its old name, else ``default`` (for code that may run
    before ``ensure_dotenv``)."""
    env = os.environ if environ is None else environ
    if env.get(name):
        return env[name]
    old = RENAMED.get(name)
    if old and env.get(old):
        return env[old]
    return default


def alias_legacy_env(environ: MutableMapping[str, str] | None = None) -> list[str]:
    """Fill each new name from its old one, and each old name from its new one.

    A name that is already set is never overwritten. Returns the old names that
    filled a new one, so a caller can say which keys to rename.
    """
    env = os.environ if environ is None else environ
    from_old: list[str] = []
    for new, old in RENAMED.items():
        if not env.get(new) and env.get(old):
            env[new] = env[old]
            from_old.append(old)
        elif env.get(new) and not env.get(old) and old not in NOT_MIRRORED:
            env[old] = env[new]
    return from_old
