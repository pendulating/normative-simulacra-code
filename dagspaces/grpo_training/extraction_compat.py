"""Read structured_extraction CI outputs written under either stage schema.

Two schemas are on disk:

* **old** (COLM, git tag ``colm-extraction-2026``): ``ci_is_new_flow``,
  ``ci_norms_invoked`` as a JSON string, ``ci_reasoning_parse_error``, one
  ci_extraction row per extracted flow and nothing else.
* **new** (ported from lfpw ``historical_norms``): ``ci_novel_flow``,
  ``ci_norms_invoked`` as a parquet list (a numpy array once read),
  ``ci_reasoning_error`` / ``ci_extraction_error``; failed ci_reasoning rows
  hold a null ``has_information_exchange``; ci_extraction also holds one
  *carried* row (null ``ci_flow_index``) per no-exchange chunk and one
  *flagged* row (``ci_extraction_error`` set, null ``ci_flow_index``) per
  chunk whose every flow failed the snippet check.

The helpers here map the new columns onto the values the old code read, and
drop the rows that are not usable extractions. On old-schema frames every
helper is a no-op, so consumers keep their old behaviour exactly.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

#: Columns only the new ci_reasoning / ci_extraction stages write.
NEW_CI_MARKERS = (
    "ci_reasoning_error",
    "ci_extraction_error",
    "ci_novel_flow",
    "ci_snippet_in_chunk",
)


def is_new_ci_schema(df: pd.DataFrame) -> bool:
    """Whether ``df`` was written by the new ci_reasoning / ci_extraction stages."""
    return any(c in df.columns for c in NEW_CI_MARKERS)


def is_null(value: Any) -> bool:
    """None, NaN, pd.NA or NaT; False for containers (arrays, lists)."""
    if value is None:
        return True
    if isinstance(value, (list, tuple, dict, np.ndarray)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def as_str_list(value: Any) -> list:
    """Normalize a ``ci_norms_invoked`` cell to a Python list.

    Accepts a list (kept as is), a numpy array or tuple (new schema, parquet
    list), or a JSON string (old schema). Anything else, including a string
    that is not a JSON list, gives ``[]`` -- the old reader's behaviour.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return []
    if not isinstance(value, list):
        return []
    return value


def novel_flow(row: Any, columns: Any) -> bool:
    """The flow's novelty flag: ``ci_novel_flow`` if that column exists, else ``ci_is_new_flow``.

    A null value reads as False (``bool(NaN)`` would be True).
    """
    col = "ci_novel_flow" if "ci_novel_flow" in columns else "ci_is_new_flow"
    value = row.get(col, False)
    if is_null(value):
        return False
    return bool(value)


def reasoning_row_failed(row: Any) -> bool:
    """A new-schema ci_reasoning row that failed: error set or null has_information_exchange."""
    if not is_null(row.get("ci_reasoning_error")):
        return True
    if not is_null(row.get("__postprocess_error__")):
        return True
    return is_null(row.get("has_information_exchange"))


def ci_extraction_row_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Boolean masks over a ci_extraction frame for the rows that are not usable flows.

    Keys: ``error`` (``ci_extraction_error``, ``ci_reasoning_error`` or
    ``__postprocess_error__`` set; includes flagged rows), ``carried`` (null
    ``ci_flow_index`` with no error: a no-exchange chunk). All-False on an
    old-schema frame.
    """
    false = pd.Series(False, index=df.index)
    if not is_new_ci_schema(df):
        return {"error": false, "carried": false}
    error = false.copy()
    for col in ("ci_extraction_error", "ci_reasoning_error", "__postprocess_error__"):
        if col in df.columns:
            error |= df[col].notna()
    if "ci_flow_index" in df.columns:
        carried = df["ci_flow_index"].isna() & ~error
    else:
        carried = false.copy()
    return {"error": error, "carried": carried}


def usable_ci_flows(df: pd.DataFrame, *, label: str = "extraction_compat") -> pd.DataFrame:
    """Rows of a ci_extraction frame that are extracted flows; old-schema frames unchanged.

    Drops error rows (including flagged rows) and carried no-exchange rows,
    printing how many of each.
    """
    if not is_new_ci_schema(df):
        return df
    masks = ci_extraction_row_masks(df)
    drop = masks["error"] | masks["carried"]
    print(f"[{label}] new ci_extraction schema: dropped {int(masks['error'].sum())} "
          f"error/flagged rows and {int(masks['carried'].sum())} carried no-exchange "
          f"rows; {int((~drop).sum())} flow rows remain")
    return df[~drop]
