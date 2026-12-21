"""Cache path resolution for the Gutenberg tooling."""

from __future__ import annotations

import os
from pathlib import Path

from ..stage_utils import ensure_dotenv

#: The cache folder under the project root when ``GUTENBERG_CACHE_ROOT`` is
#: unset (the benchmark data also defaults to ``<project root>/data/``).
DEFAULT_CACHE_SUBDIR = Path("data") / "gutenberg_cache"


def cache_root() -> Path:
    """``$GUTENBERG_CACHE_ROOT``, else ``<project root>/data/gutenberg_cache``."""
    ensure_dotenv()
    env = os.environ.get("GUTENBERG_CACHE_ROOT")
    if env:
        root = Path(env)
    else:
        from ..paths import project_root

        root = project_root() / DEFAULT_CACHE_SUBDIR
    root.mkdir(parents=True, exist_ok=True)
    return root


def catalog_path() -> Path:
    p = cache_root() / "catalog"
    p.mkdir(parents=True, exist_ok=True)
    return p / "catalog_latest.parquet"


def _clean_prefix() -> str:
    """``""`` for cleaner v1 (the original folder names), else ``clean<N>``.

    The cache holds cleaned text only, so each cleaner version gets its own
    folders (see ``chunking.CLEANER_VERSION``).
    """
    from .chunking import CLEANER_VERSION

    return "" if CLEANER_VERSION == 1 else f"clean{CLEANER_VERSION}"


def raw_dir() -> Path:
    prefix = _clean_prefix()
    p = cache_root() / (f"raw_{prefix}" if prefix else "raw")
    p.mkdir(parents=True, exist_ok=True)
    return p


def chunks_dir(chunk_size: int, overlap: int) -> Path:
    prefix = _clean_prefix()
    name = f"cs{chunk_size}_o{overlap}"
    p = cache_root() / "chunks" / (f"{prefix}_{name}" if prefix else name)
    p.mkdir(parents=True, exist_ok=True)
    return p


def selections_dir() -> Path:
    p = cache_root() / "selections"
    p.mkdir(parents=True, exist_ok=True)
    return p
