# Adopted 2026-12-20 from lfpw@a3cecf1:dagspaces/historical_norms/stages/ci_extraction.py; it replaces
# the COLM 2026 version (tag colm-extraction-2026). "trawler" below is this repo;
# d-NNNN ids are lfpw's decisions (/share/ju/matt/lfpw/notebooks/decisions.jsonl).
# Ported from trawler@d8261d0:dagspaces/historical_norms/stages/ci_extraction.py (2026-10-09, d-0044).
# Changes from trawler:
#   - rows with a ci_reasoning_error are dropped; rows with has_information_exchange
#     false are carried through once with null flow and extraction columns (d-0048).
#   - flows whose ci_snippet_in_chunk entry (d-0038) is false are skipped (d-0047).
#     A row with an information exchange whose every flow is skipped is kept once,
#     marked in ci_extraction_error, and printed as ROW FAILED (d-0052).
#   - each flow row carries all six reasoning-entry fields, adding
#     potential_appropriateness; is_new_flow is novel_flow (d-0049, d-0045).
#   - the prompt's Source Text is the flow's snippet only, with no fallback to
#     article_text (d-0046); no book summary (d-0008).
#   - output is parsed with strict json.loads and validated against
#     CIExtractionResult; a failing row is marked in ci_extraction_error and
#     printed, and the run continues (d-0001, d-0009, d-0019, d-0020, d-0050).
#     trawler's extract_json and list-to-string coercion are removed; usage is
#     kept (d-0015, d-0050).
#   - the reasoning stage's model-output columns are renamed with a ci_reasoning_
#     prefix so the extraction's generated_text, usage, etc. do not overwrite them.
#   - refuses to run while the prompt still names is_new_flow (d-0045).
#   - trawler's removed _validate_flow_quality note is not carried over.
"""CI extraction: convert CI reasoning flows to structured information flow tuples."""

import json
from typing import Any

import pandas as pd
from omegaconf import OmegaConf
from pydantic import ValidationError

from dagspaces.common.vllm_inference import run_vllm_inference

from ..ci_schema import CIExtractionResult, CIReasoningList
from ._utils import announce_prompt, as_list, clean_for_parquet

# Reasoning-stage columns that this stage or run_vllm_inference would overwrite.
_REASONING_OUTPUT_RENAMES = {
    "generated_text": "ci_reasoning_generated_text",
    "generated_reasoning": "ci_reasoning_generated_reasoning",
    "usage": "ci_reasoning_usage",
    "finish_reason": "ci_reasoning_finish_reason",
    "prompt_name": "ci_reasoning_prompt_name",
}

# Per-flow columns taken from the reasoning entry (d-0049).
_FLOW_FIELDS = {
    "original_text_snippet": "ci_flow_snippet",
    "reasoning": "ci_reasoning_trace",
    "context_identified": "ci_flow_context",
    "flow_direction": "ci_flow_direction",
    "potential_appropriateness": "ci_flow_potential_appropriateness",
    "novel_flow": "ci_novel_flow_reasoning",
}

_EXTRACTION_COLUMNS = (
    "ci_subject",
    "ci_sender",
    "ci_recipient",
    "ci_information_type",
    "ci_transmission_principle",
    "ci_context",
    "ci_appropriateness",
    "ci_norms_invoked",
    "ci_norm_source",
    "ci_novel_flow",
    "ci_confidence_qual",
    "ci_confidence_quant",
)


def expand_flows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a ci_reasoning table into one row per extractable flow, plus carried rows.

    Parameters
    ----------
    df : pd.DataFrame
        ci_reasoning output (one row per chunk).

    Returns
    -------
    flows : pd.DataFrame
        One row per flow whose snippet passed the d-0038 check (d-0047), with
        ``ci_flow_index`` (the flow's position in the reasoning output) and the
        six reasoning-entry fields (d-0049).
    carried : pd.DataFrame
        Rows with ``has_information_exchange`` false, unchanged apart from the
        column renames (d-0048), and rows with an information exchange whose
        every flow failed the check, with ``ci_extraction_error`` set (d-0052).

    Raises
    ------
    RuntimeError
        If a row's flow and check lists differ in length.
    """
    n_in = len(df)
    df = df[df["ci_reasoning_error"].isna()].rename(columns=_REASONING_OUTPUT_RENAMES)
    print(f"[ci_extraction] Dropped {n_in - len(df)} rows with a ci_reasoning_error (d-0048)", flush=True)

    carried = df[df["has_information_exchange"] == False].copy()
    exchange = df[df["has_information_exchange"] == True]

    rows: list[dict[str, Any]] = []
    flagged: list[dict[str, Any]] = []
    n_skipped = 0
    for _, row in exchange.iterrows():
        flows = CIReasoningList.model_validate_json(row["ci_reasoning_json"]).flows
        in_chunk = as_list(row["ci_snippet_in_chunk"])
        if len(in_chunk) != len(flows):
            raise RuntimeError(
                f"[ci_extraction] gutenberg_id={row['gutenberg_id']} chunk_id={row['chunk_id']}: "
                f"{len(flows)} flows but {len(in_chunk)} ci_snippet_in_chunk entries"
            )
        base = row.to_dict()
        if not any(in_chunk):
            # d-0052: kept once with null flow columns, marked as a failure.
            error = (f"all {len(flows)} flows failed the snippet check (d-0038); "
                     f"nothing to extract (d-0052)")
            print(f"[ci_extraction] ROW FAILED gutenberg_id={row['gutenberg_id']} "
                  f"chunk_id={row['chunk_id']}: {error}", flush=True)
            n_skipped += len(flows)
            flagged.append({**base, "ci_extraction_error": error})
            continue
        for i, (flow, ok) in enumerate(zip(flows, in_chunk)):
            if not ok:
                n_skipped += 1
                continue
            new_row = dict(base)
            new_row["ci_flow_index"] = i
            entry = flow.model_dump()
            for field, col in _FLOW_FIELDS.items():
                new_row[col] = entry[field]
            rows.append(new_row)

    print(f"[ci_extraction] {len(exchange)} rows with information exchange -> {len(rows)} flows "
          f"({n_skipped} skipped: snippet not found in chunk, d-0047; {len(flagged)} rows FAILED "
          f"with every flow skipped, d-0052); "
          f"{len(carried)} rows without information exchange carried with nulls", flush=True)
    if flagged:
        carried = pd.concat([carried, pd.DataFrame(flagged)], ignore_index=True)
    return pd.DataFrame(rows), carried


def run_ci_extraction_stage(df, cfg: Any) -> pd.DataFrame:
    """Run CI extraction over a ci_reasoning table.

    Parameters
    ----------
    df : pd.DataFrame
        ci_reasoning output (one row per chunk).
    cfg : Any
        Config with ``prompt_ci_extraction`` (or ``prompt``), ``sampling_params``,
        ``model`` and ``runtime``.

    Returns
    -------
    pd.DataFrame
        One row per extracted flow plus one row per carried no-exchange chunk,
        sorted by ``gutenberg_id``, ``chunk_id``, ``ci_flow_index``.

    Raises
    ------
    RuntimeError
        If the prompt config is missing or still names ``is_new_flow``.
    """
    if df is None or len(df) == 0:
        print("[ci_extraction] Empty input, returning empty")
        return pd.DataFrame()

    prompt_cfg = OmegaConf.select(cfg, "prompt_ci_extraction") or OmegaConf.select(cfg, "prompt")
    if prompt_cfg is None:
        raise RuntimeError(
            "[ci_extraction] No prompt config found at 'prompt_ci_extraction' or 'prompt'."
        )

    system_prompt = OmegaConf.select(prompt_cfg, "system_prompt")
    prompt_template = OmegaConf.select(prompt_cfg, "prompt_template")
    if not system_prompt or not prompt_template:
        raise RuntimeError(
            f"[ci_extraction] Prompt config is missing required fields. "
            f"system_prompt={'present' if system_prompt else 'MISSING'}, "
            f"prompt_template={'present' if prompt_template else 'MISSING'}"
        )
    system_prompt = str(system_prompt)
    prompt_template = str(prompt_template)
    # d-0045: the schema key is novel_flow.
    for label, text in (("system_prompt", system_prompt), ("prompt_template", prompt_template)):
        if "is_new_flow" in text:
            raise RuntimeError(
                f"[ci_extraction] {label} still names is_new_flow; the schema field is "
                f"novel_flow (d-0045)."
            )
    print(f"[ci_extraction] Loaded prompt from config "
          f"(system_prompt: {len(system_prompt)} chars, prompt_template: {len(prompt_template)} chars)",
          flush=True)
    prompt_name = announce_prompt("ci_extraction", prompt_cfg, system_prompt)

    flows_df, carried = expand_flows(df)

    def _format_prompt(row: dict[str, Any]) -> str:
        # d-0046: the snippet only, never the chunk.
        return (prompt_template
                .replace("{{article_text}}", str(row["ci_flow_snippet"]))
                .replace("{{reasoning_trace}}", str(row["ci_reasoning_trace"])))

    sampling_params = dict(
        OmegaConf.to_container(
            OmegaConf.select(cfg, "sampling_params"),
            resolve=True,
        ) or {}
    )
    sampling_params.setdefault("temperature", 0.0)
    sampling_params.setdefault("max_tokens", 2048)
    sampling_params["guided_decoding"] = {"json": CIExtractionResult.model_json_schema()}

    def _preprocess(row: dict[str, Any]) -> dict[str, Any]:
        result_row = dict(row)
        result_row["messages"] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": _format_prompt(result_row)},
        ]
        result_row["sampling_params"] = sampling_params
        return result_row

    def _fail(result_row: dict[str, Any], error: str) -> dict[str, Any]:
        print(
            f"[ci_extraction] ROW FAILED gutenberg_id={result_row.get('gutenberg_id')} "
            f"chunk_id={result_row.get('chunk_id')} ci_flow_index={result_row.get('ci_flow_index')}: "
            f"{error[:500]}",
            flush=True,
        )
        result_row["ci_extraction_error"] = error
        for col in _EXTRACTION_COLUMNS:
            result_row[col] = None
        return result_row

    def _postprocess(row: dict[str, Any]) -> dict[str, Any]:
        result_row = dict(row)
        result_row.pop("messages", None)
        result_row.pop("sampling_params", None)

        # Set by run_vllm_inference: preprocess failure or prompt too long for
        # the context window, request failure, and reasoning-split failure (d-0020).
        upstream = (result_row.get("__preprocess_error__") or result_row.get("__request_error__")
                    or result_row.get("__reasoning_error__"))
        if upstream:
            return _fail(result_row, f"upstream: {upstream}")

        gen_text = result_row.get("generated_text") or ""
        try:
            obj = json.loads(gen_text)
        except json.JSONDecodeError as e:
            return _fail(result_row, f"JSONDecodeError: {e}")
        try:
            ci_flow = CIExtractionResult.model_validate(obj).flow
        except ValidationError as e:
            return _fail(result_row, f"ValidationError: {e}")

        result_row["ci_extraction_error"] = None
        result_row["ci_subject"] = ci_flow.flow.subject
        result_row["ci_sender"] = ci_flow.flow.sender
        result_row["ci_recipient"] = ci_flow.flow.recipient
        result_row["ci_information_type"] = ci_flow.flow.information_type
        result_row["ci_transmission_principle"] = ci_flow.flow.transmission_principle
        result_row["ci_context"] = ci_flow.context
        result_row["ci_appropriateness"] = ci_flow.appropriateness
        result_row["ci_norms_invoked"] = ci_flow.norms_invoked
        result_row["ci_norm_source"] = ci_flow.norm_source
        result_row["ci_novel_flow"] = ci_flow.novel_flow
        result_row["ci_confidence_qual"] = ci_flow.confidence_qual
        result_row["ci_confidence_quant"] = ci_flow.confidence_quant
        return result_row

    result_df = run_vllm_inference(
        df=flows_df,
        cfg=cfg,
        preprocess=_preprocess,
        postprocess=_postprocess,
        stage_name="ci_extraction",
    )

    failed = pd.Series(False, index=result_df.index)
    for col in ("ci_extraction_error", "__postprocess_error__"):
        if col in result_df.columns:
            failed |= result_df[col].notna()
    print(f"[ci_extraction] Completed inference, {len(result_df)} flows: "
          f"{int((~failed).sum())} extracted, {int(failed.sum())} FAILED", flush=True)

    result_df["prompt_name"] = prompt_name
    # Carried rows hold nulls in every flow and extraction column (d-0048); rows
    # whose every flow failed the check also carry ci_extraction_error (d-0052).
    out = pd.concat([result_df, carried], ignore_index=True)
    out["ci_flow_index"] = out["ci_flow_index"].astype("Int64")
    out = out.sort_values(["gutenberg_id", "chunk_id", "ci_flow_index"], na_position="first",
                          ignore_index=True)
    return clean_for_parquet(out, stage_name="ci_extraction")
