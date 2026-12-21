# Adopted 2026-12-20 from lfpw@a3cecf1:dagspaces/historical_norms/stages/norm_extraction.py; it replaces
# the COLM 2026 version (tag colm-extraction-2026). "trawler" below is this repo;
# d-NNNN ids are lfpw's decisions (/share/ju/matt/lfpw/notebooks/decisions.jsonl).
# Ported from trawler@d8261d0:dagspaces/historical_norms/stages/norm_extraction.py (2026-10-12, d-0064).
# Changes from trawler, following the ci_extraction port:
#   - input is the norm_reasoning table, one row per chunk (d-0068). Rows with a
#     norm_reasoning_error are dropped; rows with has_prescriptive_content false
#     are carried through once with null norm and extraction columns (d-0068, as
#     d-0048).
#   - norms whose norm_snippet_in_chunk entry (d-0038) is false are skipped; a
#     row whose every norm is skipped is kept once, marked in
#     norm_extraction_error, and printed as ROW FAILED (d-0072, as d-0047, d-0052).
#   - each norm row carries the four reasoning-entry fields (d-0068).
#   - the prompt's Source Text is the norm's snippet only, with no fallback to
#     article_text (d-0065); no book context (d-0065, d-0008).
#   - each call is given one reasoning entry (d-0072) and returns a list of
#     norms, validated against PrescriptiveNormExtractionResult with
#     norm_extraction_decoding_schema() (d-0071, d-0078, d-0079, d-0080). The output
#     has one row per extracted norm, with extracted_norm_index (the norm's position
#     in the returned list) beside norm_index; a failed call stays one row (d-0079).
#     A call that returns an empty list stays one row with norm_extraction_error
#     set, printed as ROW FAILED (d-0081).
#   - output is parsed with strict json.loads; a failing row is marked in
#     norm_extraction_error and printed, and the run continues; usage is kept
#     (d-0067). trawler's extract_json, _to_str list join, and
#     extraction_failed/raz_norms_raw columns are removed (d-0073).
#   - rows that failed with finish_reason "length" are rerun once at twice the
#     first-pass max_tokens, with norm_extraction_max_tokens and
#     norm_extraction_first_error (d-0072, as d-0058).
#   - name flags use name_detection.PersonNameDetector with no character list
#     (d-0075): title regex and spaCy PERSON entities over subject, act,
#     condition and articulation.
#   - the reasoning stage's model-output columns are renamed with a
#     norm_reasoning_ prefix so the extraction's generated_text, usage, etc. do
#     not overwrite them.
#   - refuses to run while the prompt names a removed field, lacks act_polarity,
#     or allows a null condition (d-0071, d-0076).
"""Norm extraction: convert norm reasoning entries to structured Raz norm tuples."""

import json
from typing import Any

import pandas as pd
from omegaconf import OmegaConf
from pydantic import ValidationError

from dagspaces.common.vllm_inference import run_vllm_inference

from ..name_detection import PersonNameDetector
from ..norm_schema import (
    PrescriptiveNormExtraction,
    PrescriptiveNormExtractionResult,
    RazNormReasoningList,
    norm_extraction_decoding_schema,
)
from ._utils import announce_prompt, as_list, clean_for_parquet

# Reasoning-stage columns that this stage or run_vllm_inference would overwrite.
_REASONING_OUTPUT_RENAMES = {
    "generated_text": "norm_reasoning_generated_text",
    "generated_reasoning": "norm_reasoning_generated_reasoning",
    "usage": "norm_reasoning_usage",
    "finish_reason": "norm_reasoning_finish_reason",
    "prompt_name": "norm_reasoning_prompt_name",
}

# Per-norm columns taken from the reasoning entry (d-0068).
_NORM_FIELDS = {
    "original_text_snippet": "norm_snippet",
    "reasoning": "norm_reasoning_trace",
    "preliminary_normative_force": "norm_preliminary_normative_force",
    "governs_information_flow": "norm_governs_information_flow_reasoning",
}

_EXTRACTION_COLUMNS = (
    "raz_prescriptive_element",
    "raz_norm_subject",
    "raz_norm_act",
    "raz_act_polarity",
    "raz_condition_of_application",
    "raz_context",
    "raz_normative_force",
    "raz_norm_articulation",
    "raz_governs_info_flow",
    "raz_info_flow_note",
    "raz_confidence_qual",
    "norm_quality_flags",
    "norm_quality_passed",
)

# Prompt text that contradicts the d-0071/d-0076 schema; the user's wording replaces it.
_PROMPT_CONFLICTS = (
    ("confidence_quant", "confidence_quant is not in the schema (d-0071)"),
    ("norm_source", "norm_source is not in the schema (d-0071)"),
    ("use null in this case", "condition_of_application is never null (d-0076)"),
    ("may be null only if", "condition_of_application is never null (d-0076)"),
    ("or null if unconditional", "condition_of_application is never null (d-0076)"),
)


def expand_norms(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a norm_reasoning table into one row per extractable norm, plus carried rows.

    Parameters
    ----------
    df : pd.DataFrame
        norm_reasoning output (one row per chunk).

    Returns
    -------
    norms : pd.DataFrame
        One row per norm whose snippet passed the d-0038 check (d-0072), with
        ``norm_index`` (the norm's position in the reasoning output) and the
        four reasoning-entry fields (d-0068).
    carried : pd.DataFrame
        Rows with ``has_prescriptive_content`` false, unchanged apart from the
        column renames (d-0068), and rows with norms whose every norm failed
        the check, with ``norm_extraction_error`` set (d-0072).

    Raises
    ------
    RuntimeError
        If a row's norm and check lists differ in length.
    """
    n_in = len(df)
    df = df[df["norm_reasoning_error"].isna()].rename(columns=_REASONING_OUTPUT_RENAMES)
    print(f"[norm_extraction] Dropped {n_in - len(df)} rows with a norm_reasoning_error (d-0068)", flush=True)

    carried = df[df["has_prescriptive_content"] == False].copy()
    content = df[df["has_prescriptive_content"] == True]

    rows: list[dict[str, Any]] = []
    flagged: list[dict[str, Any]] = []
    n_skipped = 0
    for _, row in content.iterrows():
        norms = RazNormReasoningList.model_validate_json(row["norm_reasoning_json"]).norms
        in_chunk = as_list(row["norm_snippet_in_chunk"])
        if len(in_chunk) != len(norms):
            raise RuntimeError(
                f"[norm_extraction] gutenberg_id={row['gutenberg_id']} chunk_id={row['chunk_id']}: "
                f"{len(norms)} norms but {len(in_chunk)} norm_snippet_in_chunk entries"
            )
        base = row.to_dict()
        if not any(in_chunk):
            # d-0072: kept once with null norm columns, marked as a failure.
            error = (f"all {len(norms)} norms failed the snippet check (d-0038); "
                     f"nothing to extract (d-0072)")
            print(f"[norm_extraction] ROW FAILED gutenberg_id={row['gutenberg_id']} "
                  f"chunk_id={row['chunk_id']}: {error}", flush=True)
            n_skipped += len(norms)
            flagged.append({**base, "norm_extraction_error": error})
            continue
        for i, (norm, ok) in enumerate(zip(norms, in_chunk)):
            if not ok:
                n_skipped += 1
                continue
            new_row = dict(base)
            new_row["norm_index"] = i
            entry = norm.model_dump()
            for field, col in _NORM_FIELDS.items():
                new_row[col] = entry[field]
            rows.append(new_row)

    print(f"[norm_extraction] {len(content)} rows with prescriptive content -> {len(rows)} norms "
          f"({n_skipped} skipped: snippet not found in chunk; {len(flagged)} rows FAILED "
          f"with every norm skipped, d-0072); "
          f"{len(carried)} rows without prescriptive content carried with nulls", flush=True)
    if flagged:
        carried = pd.concat([carried, pd.DataFrame(flagged)], ignore_index=True)
    return pd.DataFrame(rows), carried


def run_norm_extraction_stage(df, cfg: Any) -> pd.DataFrame:
    """Run norm extraction over a norm_reasoning table.

    Parameters
    ----------
    df : pd.DataFrame
        norm_reasoning output (one row per chunk).
    cfg : Any
        Config with ``prompt_norm_extraction`` (or ``prompt``), ``sampling_params``,
        ``model`` and ``runtime``.

    Returns
    -------
    pd.DataFrame
        One row per extracted norm, one row per failed call, and one row per
        carried chunk, sorted by ``gutenberg_id``, ``chunk_id``, ``norm_index``,
        ``extracted_norm_index`` (d-0079).

    Raises
    ------
    RuntimeError
        If the prompt config is missing, names a removed field, lacks
        act_polarity, or allows a null condition.
    """
    if df is None or len(df) == 0:
        print("[norm_extraction] Empty input, returning empty")
        return pd.DataFrame()

    prompt_cfg = OmegaConf.select(cfg, "prompt_norm_extraction") or OmegaConf.select(cfg, "prompt")
    if prompt_cfg is None:
        raise RuntimeError(
            "[norm_extraction] No prompt config found at 'prompt_norm_extraction' or 'prompt'."
        )

    system_prompt = OmegaConf.select(prompt_cfg, "system_prompt")
    prompt_template = OmegaConf.select(prompt_cfg, "prompt_template")
    if not system_prompt or not prompt_template:
        raise RuntimeError(
            f"[norm_extraction] Prompt config is missing required fields. "
            f"system_prompt={'present' if system_prompt else 'MISSING'}, "
            f"prompt_template={'present' if prompt_template else 'MISSING'}"
        )
    system_prompt = str(system_prompt)
    prompt_template = str(prompt_template)
    problems = [f"{label} has {text!r}: {why}"
                for label, body in (("system_prompt", system_prompt), ("prompt_template", prompt_template))
                for text, why in _PROMPT_CONFLICTS if text in body]
    if "act_polarity" not in system_prompt + prompt_template:
        problems.append("the prompt does not describe act_polarity (d-0071)")
    if problems:
        raise RuntimeError("[norm_extraction] The user's prompt wording is needed: " + "; ".join(problems))
    print(f"[norm_extraction] Loaded prompt from config "
          f"(system_prompt: {len(system_prompt)} chars, prompt_template: {len(prompt_template)} chars)",
          flush=True)
    prompt_name = announce_prompt("norm_extraction", prompt_cfg, system_prompt)

    norms_df, carried = expand_norms(df)
    detector = PersonNameDetector(blocklist=None, use_ner=True)
    # Load spaCy now, so a missing model fails before inference, not in postprocess.
    detector.detect("Elizabeth Bennet")

    def _format_prompt(row: dict[str, Any]) -> str:
        # d-0065: the snippet only, never the chunk.
        return (prompt_template
                .replace("{{article_text}}", str(row["norm_snippet"]))
                .replace("{{reasoning_trace}}", str(row["norm_reasoning_trace"])))

    sampling_params = dict(
        OmegaConf.to_container(
            OmegaConf.select(cfg, "sampling_params"),
            resolve=True,
        ) or {}
    )
    sampling_params.setdefault("temperature", 0.0)
    sampling_params.setdefault("max_tokens", 2048)
    sampling_params["guided_decoding"] = {"json": norm_extraction_decoding_schema()}

    def _make_preprocess(sp: dict[str, Any]):
        def _preprocess(row: dict[str, Any]) -> dict[str, Any]:
            result_row = dict(row)
            result_row["messages"] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": _format_prompt(result_row)},
            ]
            result_row["sampling_params"] = sp
            return result_row
        return _preprocess

    def _fail(result_row: dict[str, Any], error: str) -> dict[str, Any]:
        print(
            f"[norm_extraction] ROW FAILED gutenberg_id={result_row.get('gutenberg_id')} "
            f"chunk_id={result_row.get('chunk_id')} norm_index={result_row.get('norm_index')}: "
            f"{error[:500]}",
            flush=True,
        )
        result_row["norm_extraction_error"] = error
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
            PrescriptiveNormExtractionResult.model_validate(obj)
        except ValidationError as e:
            return _fail(result_row, f"ValidationError: {e}")

        # The norms are split into rows after the length rerun (_explode).
        result_row["norm_extraction_error"] = None
        return result_row

    def _norm_columns(norm: PrescriptiveNormExtraction) -> dict[str, Any]:
        flags: list[str] = []
        for field_name, text in (("subject", norm.norm.norm_subject), ("act", norm.norm.norm_act),
                                 ("condition", norm.norm.condition_of_application),
                                 ("articulation", norm.norm_articulation)):
            flags.extend(f for f in detector.field_flags(field_name, text) if f not in flags)
        return {
            "raz_prescriptive_element": norm.norm.prescriptive_element,
            "raz_norm_subject": norm.norm.norm_subject,
            "raz_norm_act": norm.norm.norm_act,
            "raz_act_polarity": norm.norm.act_polarity,
            "raz_condition_of_application": norm.norm.condition_of_application,
            "raz_context": norm.context,
            "raz_normative_force": norm.normative_force,
            "raz_norm_articulation": norm.norm_articulation,
            "raz_governs_info_flow": norm.governs_information_flow,
            "raz_info_flow_note": norm.information_flow_note,
            "raz_confidence_qual": norm.confidence_qual,
            "norm_quality_flags": flags,
            "norm_quality_passed": not flags,
        }

    def _explode(calls: pd.DataFrame, failed: pd.Series) -> tuple[pd.DataFrame, int]:
        # d-0079: one row per extracted norm; a failed call stays one row with nulls.
        rows: list[dict[str, Any]] = []
        n_empty = 0
        for (_, row), is_failed in zip(calls.iterrows(), failed):
            base = row.to_dict()
            if is_failed:
                rows.append({**base, "extracted_norm_index": None})
                continue
            norms = PrescriptiveNormExtractionResult.model_validate_json(base["generated_text"]).norms
            if not norms:
                # d-0081: the model dropped the norm (d-0080); kept once, flagged.
                n_empty += 1
                failed_row = _fail(dict(base), "the model returned an empty norms list (d-0080, d-0081)")
                rows.append({**failed_row, "extracted_norm_index": None})
                continue
            for j, norm in enumerate(norms):
                rows.append({**base, "extracted_norm_index": j, **_norm_columns(norm)})
        return pd.DataFrame(rows), n_empty

    result_df = run_vllm_inference(
        df=norms_df,
        cfg=cfg,
        preprocess=_make_preprocess(sampling_params),
        postprocess=_postprocess,
        stage_name="norm_extraction",
    )
    result_df["norm_extraction_max_tokens"] = sampling_params["max_tokens"]
    result_df["norm_extraction_first_error"] = None

    # d-0072: rows cut at max_tokens get one rerun at twice the first-pass cap.
    rerun_max_tokens = 2 * int(sampling_params["max_tokens"])
    result_df = result_df.reset_index(drop=True)
    rerun_mask = result_df["norm_extraction_error"].notna() & (result_df["finish_reason"] == "length")
    positions = list(result_df.index[rerun_mask])
    print(f"[norm_extraction] length rerun (d-0072): {len(positions)} rows failed at max_tokens "
          f"{sampling_params['max_tokens']}; rerunning at {rerun_max_tokens}", flush=True)
    if positions:
        rerun_sp = dict(sampling_params, max_tokens=rerun_max_tokens)
        rerun_df = run_vllm_inference(
            df=result_df.loc[positions, list(norms_df.columns)].reset_index(drop=True),
            cfg=cfg,
            preprocess=_make_preprocess(rerun_sp),
            postprocess=_postprocess,
            stage_name="norm_extraction_length_rerun",
        )
        if len(rerun_df) != len(positions):
            raise RuntimeError(
                f"[norm_extraction] length rerun returned {len(rerun_df)} rows for {len(positions)} inputs"
            )
        rows = result_df.to_dict("records")
        for pos, new_row in zip(positions, rerun_df.to_dict("records")):
            first_error = rows[pos]["norm_extraction_error"]
            rows[pos] = {**new_row, "norm_extraction_max_tokens": rerun_max_tokens,
                         "norm_extraction_first_error": first_error}
        result_df = pd.DataFrame(rows)
        still = int(result_df.loc[positions, "norm_extraction_error"].notna().sum())
        print(f"[norm_extraction] length rerun (d-0072): {len(positions) - still} of {len(positions)} "
              f"rows parsed at max_tokens {rerun_max_tokens}, {still} still FAILED", flush=True)

    failed = pd.Series(False, index=result_df.index)
    for col in ("norm_extraction_error", "__postprocess_error__"):
        if col in result_df.columns:
            failed |= result_df[col].notna()
    n_calls = len(result_df)
    result_df, n_empty = _explode(result_df, failed)
    extracted = result_df["extracted_norm_index"].notna()
    n_flagged = int((result_df.loc[extracted, "norm_quality_passed"] == False).sum())
    print(f"[norm_extraction] Completed inference, {n_calls} reasoning entries: "
          f"{n_calls - int(failed.sum())} parsed into {int(extracted.sum())} norms "
          f"({n_flagged} with a name flag); {int(failed.sum()) + n_empty} FAILED "
          f"({int(failed.sum())} unparsed, {n_empty} empty lists, d-0081)", flush=True)

    result_df["prompt_name"] = prompt_name
    # Carried rows hold nulls in every norm and extraction column (d-0068); rows
    # whose every norm failed the check also carry norm_extraction_error (d-0072).
    out = pd.concat([result_df, carried], ignore_index=True)
    out["norm_index"] = out["norm_index"].astype("Int64")
    out["extracted_norm_index"] = out["extracted_norm_index"].astype("Int64")
    out = out.sort_values(["gutenberg_id", "chunk_id", "norm_index", "extracted_norm_index"],
                          na_position="first", ignore_index=True)
    return clean_for_parquet(out, stage_name="norm_extraction")
