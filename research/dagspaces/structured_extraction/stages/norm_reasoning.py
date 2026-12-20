# Adopted 2026-12-20 from lfpw@a3cecf1:dagspaces/historical_norms/stages/norm_reasoning.py; it replaces
# the COLM 2026 version (tag colm-extraction-2026). "trawler" below is this repo;
# d-NNNN ids are lfpw's decisions (/share/ju/matt/lfpw/notebooks/decisions.jsonl).
# Ported from trawler@e7100b0:dagspaces/historical_norms/stages/norm_reasoning.py (2026-10-12, d-0064).
# Changes from trawler, following the ci_reasoning port:
#   - guided decoding uses norm_reasoning_decoding_schema(): has_prescriptive_content
#     must match an empty or non-empty norms list, and norms has no length limit (d-0066).
#   - no book context in the prompt (d-0065, d-0008).
#   - output is parsed with strict json.loads, no repair, and validated against
#     RazNormReasoningList; a missing field or a d-0066 violation fails the row,
#     which is marked in norm_reasoning_error and printed, and the run continues
#     (d-0067, as d-0001, d-0009, d-0020). Failed rows carry nulls, not False/0.
#   - usage (prompt and completion token counts) is kept (d-0067, as d-0015).
#   - the top-level reasoning field is kept in norm_reasoning_text (d-0077).
#   - one row per chunk; trawler's explosion to one row per norm and its skip of
#     norms with empty reasoning are removed (d-0068). The norms are kept whole
#     in norm_reasoning_json.
#   - per-norm check of original_text_snippet against the row's article_text
#     under the d-0038 rule (d-0068), with ci_reasoning.snippet_in_chunk.
#   - refuses to run while the prompt still states the ten-norm cap the schema
#     no longer has (d-0066).
#   - when the config sets length_rerun.max_tokens, rows that failed with
#     finish_reason "length" are run once more at that cap; their output replaces
#     the row, with norm_reasoning_max_tokens and norm_reasoning_first_error
#     (d-0067, as d-0058).
"""Norm reasoning: identify the norms a text reveals, through Raz's anatomy of norms."""

import json
from typing import Any

import pandas as pd
from omegaconf import OmegaConf
from pydantic import ValidationError

from dagspaces.common.vllm_inference import run_vllm_inference

from ..norm_schema import RazNormReasoningList, norm_reasoning_decoding_schema
from ._utils import announce_prompt, clean_for_parquet
from .ci_reasoning import snippet_in_chunk

_FAILED_COLUMNS = (
    "norm_reasoning_json",
    "has_prescriptive_content",
    "norm_count",
    "norm_reasoning_text",
    "norm_snippet_in_chunk",
    "norm_snippet_in_chunk_count",
)

# trawler's Output Requirements item 4 names a cap the d-0066 schema does not have.
_TEN_NORM_CAP = "caps the array at 10"


def run_norm_reasoning_stage(df, cfg: Any) -> pd.DataFrame:
    """Run norm reasoning over a chunk table.

    Parameters
    ----------
    df : pd.DataFrame
        Chunk table with ``article_text`` (from fetch_gutenberg).
    cfg : Any
        Config with ``prompt_norm_reasoning`` (or ``prompt``), ``sampling_params``,
        ``model`` and ``runtime``; optional ``length_rerun.max_tokens`` (d-0067).

    Returns
    -------
    pd.DataFrame
        Input rows plus the norm_reasoning output columns, one row per chunk,
        with ``norm_reasoning_max_tokens`` and ``norm_reasoning_first_error``.

    Raises
    ------
    RuntimeError
        If the prompt config is missing or still states the ten-norm cap.
    """
    if df is None or len(df) == 0:
        print("[norm_reasoning] Empty input, returning empty")
        return pd.DataFrame()

    prompt_cfg = OmegaConf.select(cfg, "prompt_norm_reasoning") or OmegaConf.select(cfg, "prompt")
    if prompt_cfg is None:
        raise RuntimeError(
            "[norm_reasoning] No prompt config found at 'prompt_norm_reasoning' or 'prompt'."
        )

    system_prompt = OmegaConf.select(prompt_cfg, "system_prompt")
    prompt_template = OmegaConf.select(prompt_cfg, "prompt_template")
    if not system_prompt or not prompt_template:
        raise RuntimeError(
            f"[norm_reasoning] Prompt config is missing required fields. "
            f"system_prompt={'present' if system_prompt else 'MISSING'}, "
            f"prompt_template={'present' if prompt_template else 'MISSING'}"
        )
    system_prompt = str(system_prompt)
    prompt_template = str(prompt_template)
    # d-0066: the schema has no ten-norm cap; a prompt that states one contradicts it.
    for label, text in (("system_prompt", system_prompt), ("prompt_template", prompt_template)):
        if _TEN_NORM_CAP in text:
            raise RuntimeError(
                f"[norm_reasoning] {label} still says the output schema {_TEN_NORM_CAP}; the "
                f"schema has no limit (d-0066). The user's replacement wording is needed."
            )
    print(f"[norm_reasoning] Loaded prompt from config "
          f"(system_prompt: {len(system_prompt)} chars, prompt_template: {len(prompt_template)} chars)",
          flush=True)
    prompt_name = announce_prompt("norm_reasoning", prompt_cfg, system_prompt)

    def _format_prompt(row: dict[str, Any]) -> str:
        return prompt_template.replace("{{article_text}}", str(row.get("article_text") or ""))

    sampling_params = dict(
        OmegaConf.to_container(
            OmegaConf.select(cfg, "sampling_params"),
            resolve=True,
        ) or {}
    )
    sampling_params.setdefault("temperature", 0.0)
    sampling_params.setdefault("max_tokens", 4096)
    sampling_params["guided_decoding"] = {"json": norm_reasoning_decoding_schema()}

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
            f"[norm_reasoning] ROW FAILED gutenberg_id={result_row.get('gutenberg_id')} "
            f"chunk_id={result_row.get('chunk_id')}: {error[:500]}",
            flush=True,
        )
        result_row["norm_reasoning_error"] = error
        for col in _FAILED_COLUMNS:
            result_row[col] = None
        return result_row

    def _postprocess(row: dict[str, Any]) -> dict[str, Any]:
        result_row = dict(row)
        result_row.pop("messages", None)
        result_row.pop("sampling_params", None)

        # Set by run_vllm_inference: preprocess failure or prompt too long for
        # the context window, and reasoning-split failure (d-0020).
        upstream = result_row.get("__preprocess_error__") or result_row.get("__reasoning_error__")
        if upstream:
            return _fail(result_row, f"upstream: {upstream}")

        gen_text = result_row.get("generated_text") or ""
        try:
            obj = json.loads(gen_text)
        except json.JSONDecodeError as e:
            return _fail(result_row, f"JSONDecodeError: {e}")
        try:
            parsed = RazNormReasoningList.model_validate(obj)
        except ValidationError as e:
            return _fail(result_row, f"ValidationError: {e}")

        article_text = str(result_row.get("article_text") or "")
        in_chunk = [snippet_in_chunk(norm.original_text_snippet, article_text) for norm in parsed.norms]

        result_row["norm_reasoning_error"] = None
        result_row["norm_reasoning_json"] = json.dumps(obj)
        result_row["has_prescriptive_content"] = parsed.has_prescriptive_content
        result_row["norm_count"] = len(parsed.norms)
        result_row["norm_reasoning_text"] = parsed.reasoning
        result_row["norm_snippet_in_chunk"] = in_chunk
        result_row["norm_snippet_in_chunk_count"] = sum(in_chunk)
        return result_row

    result_df = run_vllm_inference(
        df=df,
        cfg=cfg,
        preprocess=_make_preprocess(sampling_params),
        postprocess=_postprocess,
        stage_name="norm_reasoning",
    )
    result_df["norm_reasoning_max_tokens"] = sampling_params["max_tokens"]
    result_df["norm_reasoning_first_error"] = None

    # d-0067: rows cut at max_tokens get one rerun at length_rerun.max_tokens.
    rerun_max_tokens = OmegaConf.select(cfg, "length_rerun.max_tokens")
    if rerun_max_tokens:
        result_df = result_df.reset_index(drop=True)
        rerun_mask = result_df["norm_reasoning_error"].notna() & (result_df["finish_reason"] == "length")
        positions = list(result_df.index[rerun_mask])
        print(f"[norm_reasoning] length rerun (d-0067): {len(positions)} rows failed at max_tokens "
              f"{sampling_params['max_tokens']}; rerunning at {int(rerun_max_tokens)}", flush=True)
        if positions:
            rerun_sp = dict(sampling_params, max_tokens=int(rerun_max_tokens))
            rerun_df = run_vllm_inference(
                df=result_df.loc[positions, list(df.columns)].reset_index(drop=True),
                cfg=cfg,
                preprocess=_make_preprocess(rerun_sp),
                postprocess=_postprocess,
                stage_name="norm_reasoning_length_rerun",
            )
            if len(rerun_df) != len(positions):
                raise RuntimeError(
                    f"[norm_reasoning] length rerun returned {len(rerun_df)} rows for {len(positions)} inputs"
                )
            rows = result_df.to_dict("records")
            for pos, new_row in zip(positions, rerun_df.to_dict("records")):
                first_error = rows[pos]["norm_reasoning_error"]
                rows[pos] = {**new_row, "norm_reasoning_max_tokens": int(rerun_max_tokens),
                             "norm_reasoning_first_error": first_error}
            result_df = pd.DataFrame(rows)
            still = int(result_df.loc[positions, "norm_reasoning_error"].notna().sum())
            print(f"[norm_reasoning] length rerun (d-0067): {len(positions) - still} of {len(positions)} "
                  f"rows parsed at max_tokens {int(rerun_max_tokens)}, {still} still FAILED", flush=True)

    failed = pd.Series(False, index=result_df.index)
    for col in ("norm_reasoning_error", "__postprocess_error__"):
        if col in result_df.columns:
            failed |= result_df[col].notna()
    ok = result_df[~failed]
    n_failed = int(failed.sum())
    n_with_norms = int((ok["has_prescriptive_content"] == True).sum())
    n_norms = int(ok["norm_count"].sum())
    n_snippets_in_chunk = int(ok["norm_snippet_in_chunk_count"].sum())
    print(f"[norm_reasoning] Completed inference, {len(result_df)} rows: "
          f"{len(ok)} parsed ({n_with_norms} with prescriptive content, {n_norms} norms, "
          f"{n_snippets_in_chunk} snippets found in their chunk under d-0038), {n_failed} FAILED",
          flush=True)

    result_df = clean_for_parquet(result_df, stage_name="norm_reasoning")
    result_df["prompt_name"] = prompt_name
    return result_df
