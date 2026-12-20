# Adopted 2026-12-20 from lfpw@a3cecf1:dagspaces/historical_norms/stages/party_passes.py.
# d-NNNN ids are lfpw decisions (/share/ju/matt/lfpw/notebooks/decisions.jsonl).
# The two party passes over the CI flows table (d-0087, d-0088), Qwen3.8-Flash-Next
# as the other stages (d-0085), prompts party_multiparty_fiction and
# party_linking_fiction, output fields in party_linking_schema.py.
#   - pass 1 (multiparty): every flow with at least one party string; a null
#     party string is shown as "(none)" and its flag fixed false by the
#     decoding schema; a flow whose three party strings are null is not sent
#     and gets three false flags (d-0089.4).
#   - pass 2 (linking): the candidates are the BookNLP characters mentioned in
#     the flow's chunk (d-0086, party_candidates.py); the reserved IDs are -1
#     (an individual not among the candidates), -2 (a group referred to as a
#     group) and -3 (the narrator or the reader, in a party string containing
#     either word, case-insensitive: d-0083, d-0093, d-0095.1). A null party
#     string is shown as "(none) (absent)" and its list fixed empty by the
#     decoding schema. ci_<party>_link_status (d-0093.6):
#       null                 the party string is null: [] (d-0088); not sent
#       narrator_or_reader   every entry is -3
#       booknlp_merged       the model repeated a candidate ID: one BookNLP
#                            character covers more than one of the individuals.
#                            The repeat is kept once, so a multiparty list may
#                            hold one ID. Printed (d-0091.1, d-0091.2).
#       linked               every entry is a candidate ID
#       partly_linked        some entries are candidate IDs, some reserved
#       no_candidate         every entry is -1. Printed (d-0086).
#       group                every entry is -2
#       unlinked             only reserved IDs, of more than one kind
#       failed               pass 1 failed for the flow, pass 2's output did not
#                            parse or validate (every party), or check_parties
#                            found a problem with this party (only this party,
#                            d-0091.2): null
#     Every other party is sent, whatever the number of candidates (d-0093.7,
#     d-0095.1).
#     A repeated reserved ID is kept (d-0093.5).
#     A flow with no party for the model is not sent.
#   - output is parsed with strict json.loads, validated against the schema and,
#     in pass 2, checked with check_parties per party; a failing row or party
#     is marked in party_multiparty_error / party_linking_error and printed,
#     and the run continues (as d-0050).
#   - the extraction's model-output columns are renamed with a ci_extraction_
#     prefix, and each pass's with party_multiparty_ / party_linking_, so no
#     pass overwrites another's generated_text, usage, etc.
"""Party passes over the CI flows: multiparty flags, then BookNLP character IDs."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from omegaconf import OmegaConf
from pydantic import ValidationError

from dagspaces.common.vllm_inference import run_vllm_inference

from ..party_linking_schema import (
    GROUP,
    NARRATOR_READER_ID,
    NO_CANDIDATE,
    PARTIES,
    MultipartyFlags,
    PartiesInvolved,
    check_parties,
    flags_decoding_schema,
    parties_decoding_schema,
)
from ._utils import announce_prompt, clean_for_parquet
from .party_candidates import book_chunk_candidates, format_candidates

# d-0083: a narrator or reader party is any party string containing either word.
NARRATOR_READER = re.compile(r"narrator|reader", re.IGNORECASE)

# Columns run_vllm_inference writes, renamed after each model call.
_MODEL_OUTPUT_COLUMNS = ("generated_text", "generated_reasoning", "generated_raw_text", "usage",
                         "finish_reason", "prompt_name")

_KEYS = ["gutenberg_id", "chunk_id", "ci_flow_index"]


def _prefix_outputs(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Rename the model-output columns of ``df`` with ``prefix``."""
    return df.rename(columns={c: f"{prefix}_{c}" for c in _MODEL_OUTPUT_COLUMNS if c in df.columns})


def _load_prompt(cfg: Any, key: str, stage_name: str) -> tuple[str, str, str]:
    """Return the system prompt, prompt template and name of the prompt config at ``key``."""
    prompt_cfg = OmegaConf.select(cfg, key)
    if prompt_cfg is None:
        raise RuntimeError(f"[{stage_name}] No prompt config found at '{key}'.")
    system_prompt = OmegaConf.select(prompt_cfg, "system_prompt")
    prompt_template = OmegaConf.select(prompt_cfg, "prompt_template")
    if not system_prompt or not prompt_template:
        raise RuntimeError(f"[{stage_name}] Prompt config '{key}' is missing system_prompt or prompt_template.")
    system_prompt, prompt_template = str(system_prompt), str(prompt_template)
    name = announce_prompt(stage_name, prompt_cfg, system_prompt)
    return system_prompt, prompt_template, name


def _sampling_params(cfg: Any) -> dict[str, Any]:
    """Return the run's sampling parameters as a plain dict."""
    sp = dict(OmegaConf.to_container(OmegaConf.select(cfg, "sampling_params"), resolve=True) or {})
    sp.setdefault("temperature", 0.0)
    return sp


def _upstream_error(row: dict[str, Any]) -> str | None:
    """Return the error run_vllm_inference set on a row, if any."""
    # Preprocess failure or prompt too long, request failure, reasoning-split failure (d-0020).
    error = (row.get("__preprocess_error__") or row.get("__request_error__")
             or row.get("__reasoning_error__"))
    return f"upstream: {error}" if error else None


def _where(row: dict[str, Any]) -> str:
    return " ".join(f"{k}={row.get(k)}" for k in _KEYS)


def _null_parties(row: dict[str, Any]) -> list[str]:
    return [p for p in PARTIES if pd.isna(row.get(f"ci_{p}"))]


def run_party_multiparty_stage(flows: pd.DataFrame, cfg: Any) -> pd.DataFrame:
    """Run pass 1: flag each party string of each flow as multiparty or single.

    Parameters
    ----------
    flows : pd.DataFrame
        The ci_extraction output (one row per flow, plus carried rows).
    cfg : Any
        Config with ``prompt_party_multiparty``, ``sampling_params``, ``model``
        and ``runtime``.

    Returns
    -------
    pd.DataFrame
        ``flows`` with ``is_ci_<party>_multiparty`` (boolean, null where the
        pass failed), ``party_multiparty_error`` and the pass's model-output
        columns (``party_multiparty_generated_text``, ...), sorted by
        ``gutenberg_id``, ``chunk_id``, ``ci_flow_index``.
    """
    stage = "party_multiparty"
    system_prompt, template, prompt_name = _load_prompt(cfg, "prompt_party_multiparty", stage)
    sp_base = _sampling_params(cfg)

    df = _prefix_outputs(flows, "ci_extraction")
    all_null = df[[f"ci_{p}" for p in PARTIES]].isna().all(axis=1)
    send, skip = df[~all_null].copy(), df[all_null].copy()
    print(f"[{stage}] {len(send)} flows sent; {len(skip)} rows with three null party strings "
          f"not sent, flags false", flush=True)

    def _preprocess(row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        text = template
        for p in PARTIES:
            value = row.get(f"ci_{p}")
            text = text.replace(f"{{{{ci_{p}}}}}", "(none)" if pd.isna(value) else str(value))
        sp = dict(sp_base)
        sp["guided_decoding"] = {"json": flags_decoding_schema(_null_parties(row))}
        out["messages"] = [{"role": "system", "content": system_prompt},
                           {"role": "user", "content": text}]
        out["sampling_params"] = sp
        return out

    def _fail(out: dict[str, Any], error: str) -> dict[str, Any]:
        print(f"[{stage}] ROW FAILED {_where(out)}: {error[:500]}", flush=True)
        out["party_multiparty_error"] = error
        for p in PARTIES:
            out[f"is_ci_{p}_multiparty"] = None
        return out

    def _postprocess(row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        out.pop("messages", None)
        out.pop("sampling_params", None)
        if error := _upstream_error(out):
            return _fail(out, error)
        try:
            flags = MultipartyFlags.model_validate(json.loads(out.get("generated_text") or ""))
        except json.JSONDecodeError as e:
            return _fail(out, f"JSONDecodeError: {e}")
        except ValidationError as e:
            return _fail(out, f"ValidationError: {e}")
        if any(getattr(flags, f"is_ci_{p}_multiparty") for p in _null_parties(out)):
            return _fail(out, "a null party string is flagged multiparty")
        out["party_multiparty_error"] = None
        for p in PARTIES:
            out[f"is_ci_{p}_multiparty"] = getattr(flags, f"is_ci_{p}_multiparty")
        return out

    result = run_vllm_inference(df=send, cfg=cfg, preprocess=_preprocess, postprocess=_postprocess,
                                stage_name=stage)
    result = _prefix_outputs(result, "party_multiparty")
    result["party_multiparty_prompt_name"] = prompt_name
    for p in PARTIES:
        skip[f"is_ci_{p}_multiparty"] = False
    skip["party_multiparty_error"] = None

    out = pd.concat([result, skip], ignore_index=True)
    for p in PARTIES:
        out[f"is_ci_{p}_multiparty"] = out[f"is_ci_{p}_multiparty"].astype("boolean")
    n_failed = int(out["party_multiparty_error"].notna().sum())
    counts = {p: int(out[f"is_ci_{p}_multiparty"].sum()) for p in PARTIES}
    print(f"[{stage}] {len(result)} flows run: {len(result) - n_failed} flagged, {n_failed} FAILED; "
          f"multiparty per party: {counts}", flush=True)
    out = out.sort_values(_KEYS, na_position="first", ignore_index=True)
    return clean_for_parquet(out, stage_name=stage)


def attach_candidates(df: pd.DataFrame, booknlp_dir: Path, chunk_size: int, overlap: int) -> dict[str, dict]:
    """Add each row's chunk span and candidate IDs; return the characters per book.

    Parameters
    ----------
    df : pd.DataFrame
        Rows with ``gutenberg_id``, ``chunk_id`` and ``article_text``; gets
        ``chunk_start``, ``chunk_end`` and ``party_candidate_ids`` in place.
    booknlp_dir : Path
        The BookNLP run directory (``texts/<id>.txt``, ``books/<id>/``).
    chunk_size, overlap : int
        The chunking parameters of the run that cut the chunks.

    Returns
    -------
    dict
        gutenberg_id to the book's characters (``load_book_characters``).
    """
    characters: dict[str, dict] = {}
    parts = []
    chunks = df[["gutenberg_id", "chunk_id", "article_text"]].drop_duplicates(["gutenberg_id", "chunk_id"])
    for gid, g in chunks.groupby("gutenberg_id"):
        gid = str(gid)
        text = (booknlp_dir / "texts" / f"{gid}.txt").read_text(encoding="utf-8")
        cand, characters[gid] = book_chunk_candidates(text, g, booknlp_dir / "books" / gid, gid,
                                                      chunk_size, overlap)
        parts.append(cand.assign(gutenberg_id=gid))
    cands = pd.concat(parts, ignore_index=True)
    merged = df[["gutenberg_id", "chunk_id"]].astype({"gutenberg_id": str}).merge(
        cands, on=["gutenberg_id", "chunk_id"], how="left", validate="many_to_one")
    for col in ("chunk_start", "chunk_end", "party_candidate_ids"):
        df[col] = merged[col].to_numpy()
    n = cands["party_candidate_ids"].map(len)
    print(f"[party_linking] candidates for {len(cands)} chunks of {len(characters)} books: "
          f"median {n.median():.0f}, max {n.max()}, {int((n == 0).sum())} chunks with none", flush=True)
    return characters


def _link_status(ids: list[int]) -> tuple[str, list[int]]:
    """Return the d-0093.6 status of a party the model answered, and its list.

    A repeated candidate ID is kept once (d-0091.2); reserved IDs are kept as
    they are, repeats included (d-0093.5).
    """
    real = [i for i in ids if i >= 0]
    if len(set(real)) < len(real):
        seen: set[int] = set()
        kept = []
        for i in ids:
            if i < 0 or i not in seen:
                kept.append(i)
            seen.add(i)
        return "booknlp_merged", kept
    if real:
        return ("linked" if len(real) == len(ids) else "partly_linked"), ids
    kinds = set(ids)
    if kinds == {NO_CANDIDATE}:
        return "no_candidate", ids
    if kinds == {GROUP}:
        return "group", ids
    if kinds == {NARRATOR_READER_ID}:
        return "narrator_or_reader", ids
    return "unlinked", ids


def run_party_linking_stage(flags: pd.DataFrame, cfg: Any, booknlp_dir: Path,
                            chunk_size: int, overlap: int) -> pd.DataFrame:
    """Run pass 2: link each party string of each flow to BookNLP character IDs.

    Parameters
    ----------
    flags : pd.DataFrame
        The pass-1 output (``run_party_multiparty_stage``).
    cfg : Any
        Config with ``prompt_party_linking``, ``sampling_params``, ``model``
        and ``runtime``.
    booknlp_dir : Path
        The BookNLP run directory over the same cleaned texts the chunks were cut from.
    chunk_size, overlap : int
        The chunking parameters of the run that cut the chunks.

    Returns
    -------
    pd.DataFrame
        ``flags`` with ``chunk_start``, ``chunk_end``, ``party_candidate_ids``,
        ``ci_<party>_parties_involved`` (list of int; null where failed),
        ``ci_<party>_link_status``, ``party_linking_error`` and the pass's
        model-output columns, sorted by ``gutenberg_id``, ``chunk_id``,
        ``ci_flow_index``.
    """
    stage = "party_linking"
    system_prompt, template, prompt_name = _load_prompt(cfg, "prompt_party_linking", stage)
    sp_base = _sampling_params(cfg)

    df = flags.copy()
    df["gutenberg_id"] = df["gutenberg_id"].astype(str)
    characters = attach_candidates(df, booknlp_dir, chunk_size, overlap)

    # Per row and party: the status, and the list a party not sent to the model gets.
    plans: list[dict[str, tuple[str, list[int] | None]]] = []
    for row in df.to_dict("records"):
        plan: dict[str, tuple[str, list[int] | None]] = {}
        for p in PARTIES:
            value = row[f"ci_{p}"]
            if pd.isna(value):
                plan[p] = ("null", [])
            elif pd.notna(row["party_multiparty_error"]):
                plan[p] = ("failed", None)
            else:
                plan[p] = ("model", None)
        plans.append(plan)
    df["_plan"] = plans
    sent = df["_plan"].map(lambda plan: any(s == "model" for s, _ in plan.values())
                           and not any(s == "failed" for s, _ in plan.values()))
    status_counts = Counter(s for plan in plans for s, _ in plan.values())
    print(f"[{stage}] {int(sent.sum())} flows sent, {int((~sent).sum())} not sent; party statuses "
          f"before the model: {dict(status_counts)}", flush=True)

    def _flags(row: dict[str, Any]) -> MultipartyFlags:
        return MultipartyFlags(**{f"is_ci_{p}_multiparty": bool(row[f"is_ci_{p}_multiparty"]) for p in PARTIES})

    def _forced(row: dict[str, Any]) -> list[str]:
        return [p for p, (s, _) in row["_plan"].items() if s != "model"]

    def _narrator(row: dict[str, Any]) -> list[str]:
        # Parties sent to the model whose string names the narrator or reader (d-0093.3, d-0095.1).
        return [p for p, (s, _) in row["_plan"].items()
                if s == "model" and NARRATOR_READER.search(str(row[f"ci_{p}"]))]

    def _preprocess(row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        forced = _forced(row)
        text = (template
                .replace("{{article_text}}", str(row["article_text"]))
                .replace("{{candidates}}", format_candidates(row["party_candidate_ids"],
                                                             characters[row["gutenberg_id"]])))
        for p in PARTIES:
            if p in forced:
                value, marking = "(none)", "absent"
            else:
                value = str(row[f"ci_{p}"])
                marking = "multiparty" if row[f"is_ci_{p}_multiparty"] else "single"
            text = text.replace(f"{{{{ci_{p}}}}}", value).replace(f"{{{{ci_{p}_marking}}}}", marking)
        sp = dict(sp_base)
        sp["guided_decoding"] = {"json": parties_decoding_schema(_flags(row), row["party_candidate_ids"],
                                                                 null_parties=forced,
                                                                 narrator_parties=_narrator(row))}
        out["messages"] = [{"role": "system", "content": system_prompt},
                           {"role": "user", "content": text}]
        out["sampling_params"] = sp
        return out

    def _fail(out: dict[str, Any], error: str) -> dict[str, Any]:
        print(f"[{stage}] ROW FAILED {_where(out)}: {error[:500]}", flush=True)
        out["party_linking_error"] = error
        for p in PARTIES:
            out[f"ci_{p}_parties_involved"] = None
            out[f"ci_{p}_link_status"] = "failed"
        return out

    def _postprocess(row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        out.pop("messages", None)
        out.pop("sampling_params", None)
        if error := _upstream_error(out):
            return _fail(out, error)
        try:
            parties = PartiesInvolved.model_validate(json.loads(out.get("generated_text") or ""))
        except json.JSONDecodeError as e:
            return _fail(out, f"JSONDecodeError: {e}")
        except ValidationError as e:
            return _fail(out, f"ValidationError: {e}")
        problems = check_parties(parties, _flags(out), out["party_candidate_ids"], null_parties=_forced(out),
                                 narrator_parties=_narrator(out))
        for p, (status, ids) in out["_plan"].items():
            if status == "model":
                ids = getattr(parties, f"ci_{p}_parties_involved")
                status, ids = ("failed", None) if p in problems else _link_status(ids)
            out[f"ci_{p}_parties_involved"] = ids
            out[f"ci_{p}_link_status"] = status
        out["party_linking_error"] = "; ".join(m for found in problems.values() for m in found) or None
        if problems:
            print(f"[{stage}] PARTY FAILED {_where(out)}: {out['party_linking_error'][:500]}", flush=True)
        return out

    result = run_vllm_inference(df=df[sent], cfg=cfg, preprocess=_preprocess, postprocess=_postprocess,
                                stage_name=stage)
    result = _prefix_outputs(result, "party_linking")
    result["party_linking_prompt_name"] = prompt_name

    rest = df[~sent].copy()
    rest_rows = []
    for row in rest.to_dict("records"):
        failed = any(s == "failed" for s, _ in row["_plan"].values())
        row["party_linking_error"] = "pass 1 failed for this flow" if failed else None
        for p, (status, ids) in row["_plan"].items():
            row[f"ci_{p}_parties_involved"] = None if failed else ids
            row[f"ci_{p}_link_status"] = "failed" if failed else status
        rest_rows.append(row)

    out = pd.concat([result, pd.DataFrame(rest_rows, columns=result.columns.union(rest.columns))],
                    ignore_index=True).drop(columns=["_plan"])
    for row in out.to_dict("records"):
        for p in PARTIES:
            if row[f"ci_{p}_link_status"] == "no_candidate":
                print(f"[{stage}] NO CANDIDATE {_where(row)} ci_{p}={row[f'ci_{p}']!r}", flush=True)
            elif row[f"ci_{p}_link_status"] == "booknlp_merged":
                print(f"[{stage}] BOOKNLP MERGED {_where(row)} ci_{p}={row[f'ci_{p}']!r} "
                      f"-> {row[f'ci_{p}_parties_involved']}", flush=True)
    n_failed = int(out["party_linking_error"].notna().sum())
    statuses = {p: out[f"ci_{p}_link_status"].value_counts().to_dict() for p in PARTIES}
    print(f"[{stage}] {len(result)} flows run, {n_failed} rows with a failed party (pass 1 or 2); "
          f"statuses per party: {statuses}", flush=True)
    out = out.sort_values(_KEYS, na_position="first", ignore_index=True)
    return clean_for_parquet(out, stage_name=stage)
