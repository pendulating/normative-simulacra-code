# Adopted 2026-12-20 from lfpw@a3cecf1:dagspaces/historical_norms/stages/ci_reasoning.py; it replaces
# the COLM 2026 version (tag colm-extraction-2026). "trawler" below is this repo;
# d-NNNN ids are lfpw's decisions (/share/ju/matt/lfpw/notebooks/decisions.jsonl).
# Ported from trawler@e7100b0:dagspaces/historical_norms/stages/ci_reasoning.py (2026-10-08).
# Changes from trawler:
#   - guided decoding uses ci_reasoning_decoding_schema() (d-0007, d-0017).
#   - no book summary in the prompt (d-0008).
#   - output is parsed with strict json.loads, no repair (d-0001), and validated
#     against CIReasoningList; a missing field or a d-0013 violation fails the
#     row (d-0009, d-0019). trawler's has_information_exchange fallback is removed.
#   - a failing row is marked in ci_reasoning_error and printed; the run
#     continues (d-0020). Failed rows carry nulls, not False/0.
#   - usage (prompt and completion token counts) is kept (d-0015).
#   - per-flow check of original_text_snippet against the row's article_text
#     (d-0014): whitespace runs and curly quotes normalized, ellipsis-separated
#     fragments found in order (d-0038, replacing d-0018's exact substring).
#   - refuses to run while the prompt still names is_new_flow (d-0016).
#   - when the config sets length_rerun.max_tokens, rows that failed with
#     finish_reason "length" are run once more at that cap; their output replaces
#     the row, with ci_reasoning_max_tokens and ci_reasoning_first_error (d-0058).
"""CI reasoning: identify information flows in text via Contextual Integrity."""

import json
import re
from typing import Any

import pandas as pd
from omegaconf import OmegaConf
from pydantic import ValidationError

from dagspaces.common.vllm_inference import run_vllm_inference

from ..ci_schema import CIReasoningList, ci_reasoning_decoding_schema
from ._utils import announce_prompt, clean_for_parquet

_FAILED_COLUMNS = (
    "ci_reasoning_json",
    "has_information_exchange",
    "ci_flow_count",
    "ci_reasoning_text",
    "ci_snippet_in_chunk",
    "ci_snippet_in_chunk_count",
)

# d-0038: curly quotes compared as straight quotes; "..." and "…" mark omissions.
_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})
_ELLIPSIS = re.compile(r"\.\.\.|…")


def _normalize_for_snippet_check(text: str) -> str:
    """Collapse every whitespace run to one space and straighten curly quotes (d-0038)."""
    return re.sub(r"\s+", " ", text).translate(_QUOTES).strip()


def snippet_in_chunk(snippet: str, chunk: str) -> bool:
    """Return whether a flow's snippet occurs in its chunk under the d-0038 rule.

    Both texts are normalized with ``_normalize_for_snippet_check``. The
    snippet is split at each ellipsis; every non-empty fragment must occur in
    the chunk, each starting after the end of the previous one.

    Parameters
    ----------
    snippet : str
        ``original_text_snippet`` from one flow.
    chunk : str
        The row's ``article_text``.

    Returns
    -------
    bool
        False when the snippet has no non-empty fragment.
    """
    text = _normalize_for_snippet_check(chunk)
    fragments = [f.strip() for f in _ELLIPSIS.split(_normalize_for_snippet_check(snippet))]
    fragments = [f for f in fragments if f]
    pos = 0
    for fragment in fragments:
        found = text.find(fragment, pos)
        if found == -1:
            return False
        pos = found + len(fragment)
    return bool(fragments)


def run_ci_reasoning_stage(df, cfg: Any) -> pd.DataFrame:
    """Run CI reasoning over a chunk table.

    Parameters
    ----------
    df : pd.DataFrame
        Chunk table with ``article_text`` (from fetch_gutenberg).
    cfg : Any
        Config with ``prompt_ci_reasoning`` (or ``prompt``), ``sampling_params``,
        ``model`` and ``runtime``; optional ``length_rerun.max_tokens`` (d-0058).

    Returns
    -------
    pd.DataFrame
        Input rows plus the ci_reasoning output columns, one row per chunk,
        with ``ci_reasoning_max_tokens`` and ``ci_reasoning_first_error``.

    Raises
    ------
    RuntimeError
        If the prompt config is missing or still names ``is_new_flow``.
    """
    if df is None or len(df) == 0:
        print("[ci_reasoning] Empty input, returning empty")
        return pd.DataFrame()

    prompt_cfg = OmegaConf.select(cfg, "prompt_ci_reasoning") or OmegaConf.select(cfg, "prompt")
    if prompt_cfg is None:
        raise RuntimeError(
            "[ci_reasoning] No prompt config found at 'prompt_ci_reasoning' or 'prompt'."
        )

    system_prompt = OmegaConf.select(prompt_cfg, "system_prompt")
    prompt_template = OmegaConf.select(prompt_cfg, "prompt_template")
    if not system_prompt or not prompt_template:
        raise RuntimeError(
            f"[ci_reasoning] Prompt config is missing required fields. "
            f"system_prompt={'present' if system_prompt else 'MISSING'}, "
            f"prompt_template={'present' if prompt_template else 'MISSING'}"
        )
    system_prompt = str(system_prompt)
    prompt_template = str(prompt_template)
    # d-0016: the schema key is novel_flow; a prompt that names is_new_flow
    # asks for a key the grammar cannot produce.
    for label, text in (("system_prompt", system_prompt), ("prompt_template", prompt_template)):
        if "is_new_flow" in text:
            raise RuntimeError(
                f"[ci_reasoning] {label} still names is_new_flow; the schema field is "
                f"novel_flow (d-0016). The user's replacement wording is needed."
            )
    print(f"[ci_reasoning] Loaded prompt from config "
          f"(system_prompt: {len(system_prompt)} chars, prompt_template: {len(prompt_template)} chars)",
          flush=True)
    prompt_name = announce_prompt("ci_reasoning", prompt_cfg, system_prompt)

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
    sampling_params["guided_decoding"] = {"json": ci_reasoning_decoding_schema()}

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
            f"[ci_reasoning] ROW FAILED gutenberg_id={result_row.get('gutenberg_id')} "
            f"chunk_id={result_row.get('chunk_id')}: {error[:500]}",
            flush=True,
        )
        result_row["ci_reasoning_error"] = error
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
            parsed = CIReasoningList.model_validate(obj)
        except ValidationError as e:
            return _fail(result_row, f"ValidationError: {e}")

        article_text = str(result_row.get("article_text") or "")
        in_chunk = [snippet_in_chunk(flow.original_text_snippet, article_text) for flow in parsed.flows]

        result_row["ci_reasoning_error"] = None
        result_row["ci_reasoning_json"] = json.dumps(obj)
        result_row["has_information_exchange"] = parsed.has_information_exchange
        result_row["ci_flow_count"] = len(parsed.flows)
        result_row["ci_reasoning_text"] = parsed.reasoning
        result_row["ci_snippet_in_chunk"] = in_chunk
        result_row["ci_snippet_in_chunk_count"] = sum(in_chunk)
        return result_row

    result_df = run_vllm_inference(
        df=df,
        cfg=cfg,
        preprocess=_make_preprocess(sampling_params),
        postprocess=_postprocess,
        stage_name="ci_reasoning",
    )
    result_df["ci_reasoning_max_tokens"] = sampling_params["max_tokens"]
    result_df["ci_reasoning_first_error"] = None

    # d-0058: rows cut at max_tokens get one rerun at length_rerun.max_tokens.
    rerun_max_tokens = OmegaConf.select(cfg, "length_rerun.max_tokens")
    if rerun_max_tokens:
        result_df = result_df.reset_index(drop=True)
        rerun_mask = result_df["ci_reasoning_error"].notna() & (result_df["finish_reason"] == "length")
        positions = list(result_df.index[rerun_mask])
        print(f"[ci_reasoning] length rerun (d-0058): {len(positions)} rows failed at max_tokens "
              f"{sampling_params['max_tokens']}; rerunning at {int(rerun_max_tokens)}", flush=True)
        if positions:
            rerun_sp = dict(sampling_params, max_tokens=int(rerun_max_tokens))
            rerun_df = run_vllm_inference(
                df=result_df.loc[positions, list(df.columns)].reset_index(drop=True),
                cfg=cfg,
                preprocess=_make_preprocess(rerun_sp),
                postprocess=_postprocess,
                stage_name="ci_reasoning_length_rerun",
            )
            if len(rerun_df) != len(positions):
                raise RuntimeError(
                    f"[ci_reasoning] length rerun returned {len(rerun_df)} rows for {len(positions)} inputs"
                )
            rows = result_df.to_dict("records")
            for pos, new_row in zip(positions, rerun_df.to_dict("records")):
                first_error = rows[pos]["ci_reasoning_error"]
                rows[pos] = {**new_row, "ci_reasoning_max_tokens": int(rerun_max_tokens),
                             "ci_reasoning_first_error": first_error}
            result_df = pd.DataFrame(rows)
            still = int(result_df.loc[positions, "ci_reasoning_error"].notna().sum())
            print(f"[ci_reasoning] length rerun (d-0058): {len(positions) - still} of {len(positions)} "
                  f"rows parsed at max_tokens {int(rerun_max_tokens)}, {still} still FAILED", flush=True)

    failed = pd.Series(False, index=result_df.index)
    for col in ("ci_reasoning_error", "__postprocess_error__"):
        if col in result_df.columns:
            failed |= result_df[col].notna()
    ok = result_df[~failed]
    n_failed = int(failed.sum())
    n_with_flows = int((ok["has_information_exchange"] == True).sum())  # noqa: E712
    n_flows = int(ok["ci_flow_count"].sum())
    n_snippets_in_chunk = int(ok["ci_snippet_in_chunk_count"].sum())
    print(f"[ci_reasoning] Completed inference, {len(result_df)} rows: "
          f"{len(ok)} parsed ({n_with_flows} with information exchange, {n_flows} flows, "
          f"{n_snippets_in_chunk} snippets found in their chunk under d-0038), {n_failed} FAILED",
          flush=True)

    result_df = clean_for_parquet(result_df, stage_name="ci_reasoning")
    result_df["prompt_name"] = prompt_name
    return result_df
