"""Per-stage data-quality scalars for W&B (2026-06-09 logging review).

Every extraction stage already logs a sampled table; this module adds the
numbers a reader actually wants on the run page: parse-failure rates,
label distributions, and chunk statistics. One flat dict per stage, all
keys namespaced ``data_quality/``, all values bounded scalars — verbose
enough to audit a run from W&B alone, with zero per-row noise.

A ``chunk_len_max`` over budget here would have surfaced the 2026-06-09
chunk-overflow finding (F3) the day the corpus was built.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

_PREFIX = "data_quality"


def _frac(series: pd.Series) -> float:
    """Fraction of truthy values, ignoring nulls in the denominator."""
    s = series.dropna()
    if len(s) == 0:
        return 0.0
    return float(s.astype(bool).mean())


def _error_rate(df: pd.DataFrame, col: str) -> float:
    """Fraction of rows whose error column holds a real error value."""
    s = df[col]
    return float((s.notna() & (s.astype(str).str.strip() != "")
                  & (s.astype(str) != "None") & (s.astype(str) != "False")).mean())


def _value_fracs(df: pd.DataFrame, col: str, values: tuple) -> dict[str, float]:
    s = df[col].dropna().astype(str).str.strip().str.lower()
    n = max(len(s), 1)
    return {f"{_PREFIX}/{col}_{v}_frac": float((s == v).sum()) / n for v in values}


def _len_stats(series: pd.Series, key: str) -> dict[str, float]:
    lens = series.dropna().astype(str).map(len)
    if lens.empty:
        return {}
    return {
        f"{_PREFIX}/{key}_mean": round(float(lens.mean()), 1),
        f"{_PREFIX}/{key}_p50": float(lens.quantile(0.50)),
        f"{_PREFIX}/{key}_p95": float(lens.quantile(0.95)),
        f"{_PREFIX}/{key}_max": float(lens.max()),
    }


def compute_stage_quality_metrics(stage: str, df: pd.DataFrame) -> dict[str, Any]:
    """Quality scalars for one stage's output dataframe.

    Unknown stages return the base counts only; missing columns are
    skipped, never raised — logging must not fail a pipeline.
    """
    m: dict[str, Any] = {f"{_PREFIX}/rows": len(df)}
    if df.empty:
        return m
    if "gutenberg_id" in df.columns:
        m[f"{_PREFIX}/books"] = int(df["gutenberg_id"].nunique())
        per_book = df.groupby("gutenberg_id").size()
        m[f"{_PREFIX}/rows_per_book_min"] = int(per_book.min())
        m[f"{_PREFIX}/rows_per_book_max"] = int(per_book.max())

    if stage == "fetch_gutenberg":
        if "article_text" in df.columns:
            m.update(_len_stats(df["article_text"], "chunk_len"))

    elif stage == "ci_reasoning":
        if "ci_reasoning_error" in df.columns:
            m[f"{_PREFIX}/parse_error_rate"] = _error_rate(df, "ci_reasoning_error")
        if "ci_reasoning_first_error" in df.columns:
            # Rows rerun at length_rerun.max_tokens after a length cut (lfpw d-0058).
            m[f"{_PREFIX}/length_rerun_rows"] = int(df["ci_reasoning_first_error"].notna().sum())
        if "has_information_exchange" in df.columns:
            m[f"{_PREFIX}/has_exchange_rate"] = _frac(df["has_information_exchange"])
        if "ci_flow_count" in df.columns:
            fc = pd.to_numeric(df["ci_flow_count"], errors="coerce").dropna()
            if not fc.empty:
                m[f"{_PREFIX}/flows_per_chunk_mean"] = round(float(fc.mean()), 3)
                m[f"{_PREFIX}/flows_per_chunk_max"] = float(fc.max())
                m[f"{_PREFIX}/zero_flow_frac"] = float((fc == 0).mean())
                if "ci_snippet_in_chunk_count" in df.columns:
                    sc = pd.to_numeric(df["ci_snippet_in_chunk_count"], errors="coerce").dropna()
                    if fc.sum() > 0:
                        # Flows whose snippet is found in its chunk (lfpw d-0038).
                        m[f"{_PREFIX}/snippet_in_chunk_rate"] = float(sc.sum() / fc.sum())

    elif stage == "ci_extraction":
        if "ci_extraction_error" in df.columns:
            m[f"{_PREFIX}/extraction_error_rate"] = _error_rate(df, "ci_extraction_error")
        if "ci_flow_index" in df.columns:
            flows = df["ci_flow_index"].notna()
            m[f"{_PREFIX}/flow_rows"] = int(flows.sum())
            # Chunks with no information exchange, kept once with null flow
            # columns (lfpw d-0048), plus flagged rows (an error is set).
            m[f"{_PREFIX}/carried_rows"] = int((~flows).sum())
        if "ci_appropriateness" in df.columns:
            m.update(_value_fracs(df, "ci_appropriateness",
                                  ("appropriate", "inappropriate", "ambiguous")))
        if "ci_novel_flow" in df.columns:
            m[f"{_PREFIX}/novel_flow_rate"] = _frac(df["ci_novel_flow"])

    elif stage == "norm_reasoning":
        if "norm_reasoning_error" in df.columns:
            m[f"{_PREFIX}/parse_error_rate"] = _error_rate(df, "norm_reasoning_error")
        if "norm_reasoning_first_error" in df.columns:
            m[f"{_PREFIX}/length_rerun_rows"] = int(df["norm_reasoning_first_error"].notna().sum())
        if "has_prescriptive_content" in df.columns:
            m[f"{_PREFIX}/prescriptive_content_rate"] = _frac(df["has_prescriptive_content"])
        if "norm_count" in df.columns:
            nc = pd.to_numeric(df["norm_count"], errors="coerce").dropna()
            if not nc.empty:
                m[f"{_PREFIX}/norms_per_chunk_mean"] = round(float(nc.mean()), 3)
                m[f"{_PREFIX}/norms_per_chunk_max"] = float(nc.max())
                if "norm_snippet_in_chunk_count" in df.columns and nc.sum() > 0:
                    sc = pd.to_numeric(df["norm_snippet_in_chunk_count"], errors="coerce").dropna()
                    m[f"{_PREFIX}/snippet_in_chunk_rate"] = float(sc.sum() / nc.sum())

    elif stage == "norm_extraction":
        if "norm_extraction_error" in df.columns:
            m[f"{_PREFIX}/extraction_error_rate"] = _error_rate(df, "norm_extraction_error")
        if "extracted_norm_index" in df.columns:
            m[f"{_PREFIX}/norm_rows"] = int(df["extracted_norm_index"].notna().sum())
        if "norm_quality_passed" in df.columns:
            m[f"{_PREFIX}/norm_quality_passed_rate"] = _frac(df["norm_quality_passed"])
        if "raz_governs_info_flow" in df.columns:
            m[f"{_PREFIX}/governs_info_flow_rate"] = _frac(df["raz_governs_info_flow"])
        if "raz_normative_force" in df.columns:
            m.update(_value_fracs(
                df, "raz_normative_force",
                ("obligatory", "prohibited", "permitted", "recommended", "discouraged"),
            ))

    elif stage == "front_matter":
        if "status" in df.columns:
            m[f"{_PREFIX}/books_failed"] = int((df["status"] == "failed").sum())
        if "cut_chars" in df.columns and "cleaned_chars" in df.columns:
            cut = pd.to_numeric(df["cut_chars"], errors="coerce") / df["cleaned_chars"]
            if cut.notna().any():
                m[f"{_PREFIX}/cut_frac_mean"] = round(float(cut.mean()), 4)

    elif stage == "party_multiparty":
        if "party_multiparty_error" in df.columns:
            m[f"{_PREFIX}/error_rate"] = _error_rate(df, "party_multiparty_error")
        for p in ("sender", "subject", "recipient"):
            if f"is_ci_{p}_multiparty" in df.columns:
                m[f"{_PREFIX}/{p}_multiparty_rate"] = _frac(df[f"is_ci_{p}_multiparty"])

    elif stage == "party_linking":
        if "party_linking_error" in df.columns:
            m[f"{_PREFIX}/error_rate"] = _error_rate(df, "party_linking_error")
        for p in ("sender", "subject", "recipient"):
            col = f"ci_{p}_link_status"
            if col in df.columns:
                m.update({f"{_PREFIX}/{p}_status_{k}": int(v)
                          for k, v in df[col].value_counts().items()})

    elif stage == "abstraction_level":
        if "abstraction_error" in df.columns:
            m[f"{_PREFIX}/error_rate"] = _error_rate(df, "abstraction_error")
        if "abstraction" in df.columns and "value" in df.columns:
            folded = df["abstraction"].dropna().astype(str).str.casefold().str.split().str.join(" ")
            m[f"{_PREFIX}/unique_abstractions"] = int(folded.nunique())
            m[f"{_PREFIX}/fixed_points"] = int(
                (df["abstraction"].astype(str).str.casefold().str.split().str.join(" ")
                 == df["value"].astype(str).str.casefold()).sum())

    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
