# Adopted 2026-12-20 from lfpw@a3cecf1:dagspaces/historical_norms/stages/_utils.py; it replaces
# the COLM 2026 version (tag colm-extraction-2026). "trawler" below is this repo;
# d-NNNN ids are lfpw's decisions (/share/ju/matt/lfpw/notebooks/decisions.jsonl).
# Ported from trawler@d8261d0:dagspaces/historical_norms/stages/_utils.py (2026-10-08).
# extract_json (json_repair fallback) removed per d-0001; the rest is verbatim.
"""Shared utilities for structured_extraction stage implementations."""

import json
from collections.abc import Sequence
from typing import Any

import pandas as pd


def announce_prompt(stage_name: str, prompt_cfg: Any, system_prompt: str) -> str:
    """Loudly log which prompt variant a stage is about to use; return its name.

    Provenance guard: every fiction extraction run from 2026-03-09 to
    2026-07-12 silently used the prescriptive prompts because a config-level
    group default clobbered the pipelines' prompt selection. The returned
    name is stamped into the stage's output parquet as `prompt_name` so the
    artifact records which prompt produced it.
    """
    from omegaconf import OmegaConf

    name = str(OmegaConf.select(prompt_cfg, "name") or "<unnamed>")
    bar = "=" * 66
    print(
        f"[{stage_name}] {bar}\n"
        f"[{stage_name}] PROMPT PROVENANCE: {name}\n"
        f"[{stage_name}] system_prompt head: {system_prompt[:110]!r}\n"
        f"[{stage_name}] {bar}",
        flush=True,
    )
    return name


# Columns that commonly cause Arrow serialization failures across all stages.
_BASE_PROBLEMATIC_COLS = [
    "metadata",
    "__inference_error__",
    "embeddings",
]


def clean_for_parquet(
    df: pd.DataFrame,
    extra_cols: Sequence[str] = (),
    stage_name: str = "stage",
) -> pd.DataFrame:
    """Clean a DataFrame to avoid PyArrow serialization issues.

    Removes or JSON-serializes columns that cause parquet write errors
    (empty structs, complex nested types).

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to clean (modified in-place where possible).
    extra_cols : Sequence[str]
        Stage-specific column names to check in addition to the base set.
    stage_name : str
        Label used in log messages.
    """
    problematic_cols = list(_BASE_PROBLEMATIC_COLS) + list(extra_cols)

    for col in problematic_cols:
        if col not in df.columns:
            continue
        try:
            sample = df[col].dropna().head(1)
            if len(sample) > 0:
                val = sample.iloc[0]
                if (
                    val == {}
                    or val == []
                    or (isinstance(val, list) and all(v == {} for v in val))
                ):
                    df = df.drop(columns=[col])
                    print(f"[{stage_name}] Dropped empty struct column: {col}")
                    continue
        except Exception:
            pass
        try:
            df[col] = df[col].apply(
                lambda x: json.dumps(x) if isinstance(x, (dict, list)) else x
            )
        except Exception:
            df = df.drop(columns=[col])
            print(f"[{stage_name}] Dropped problematic column: {col}")

    return df


def as_list(value: Any) -> list:
    """A list column's value, whether it holds a list or its JSON text.

    A stage's output goes through the framework's writer, which stores every
    list and dict column as JSON text, so a column a reasoning stage wrote as a
    list reaches the next stage as a string. ``list()`` of that string is a
    list of characters: a 3-entry ``[true, true, true]`` became 18 entries in
    the first g3 smoke run (2026-12-21).
    """
    if value is None:
        return []
    if isinstance(value, str):
        decoded = json.loads(value)
        if not isinstance(decoded, list):
            raise ValueError(f"expected a JSON list, got {type(decoded).__name__}: {value[:80]!r}")
        return decoded
    return list(value)
