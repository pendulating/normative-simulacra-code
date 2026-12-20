# Adopted 2026-12-20 from lfpw@a3cecf1:dagspaces/historical_norms/stages/abstraction.py.
# d-NNNN ids are lfpw decisions (/share/ju/matt/lfpw/notebooks/decisions.jsonl).
# The abstraction stage (d-0102): "abstract this:" over every unique value of
# the CI flows, Qwen3.8-Flash-Next as the other stages (d-0085), prompt
# abstract_this, output field in abstraction_schema.py.
#   - values (d-0102.1, d-0102.2, d-0102.6): the strings of ci_sender,
#     ci_subject, ci_recipient (the raw party strings), ci_context,
#     ci_transmission_principle and ci_information_type of every flow (a row
#     with a ci_flow_index and no ci_extraction_error), stripped and with
#     whitespace runs collapsed to one space, case kept; null and empty
#     strings skipped; deduplicated across the six fields.
#   - build_value_tables writes, besides the unique strings, the map from each
#     flow and field to its value, with the party links of the party passes
#     (d-0102.2, d-0102.8), and the BookNLP characters per party string.
#   - levels (d-0102.4, d-0102.9): level 1 abstracts the unique strings; level
#     k abstracts the unique non-null abstractions of level k-1, normalized as
#     level 1 and case-folded (d-0105.1, d-0105.3). Each level is its own
#     process and table, keyed by value. A fixed point is a value whose
#     abstraction equals it, ignoring case (d-0105.4).
#   - memo (d-0107.1, d-0107.3): a value found in a memo table (earlier level
#     tables of the same prompt) is not sent; its abstraction is copied, its
#     model-output columns are null, and abstraction_from names the table the
#     abstraction was generated in. Keyed by the exact value; failed rows are
#     not used; the first table that has a value wins.
#   - replicates (d-0109): with K > 1 the values are sent in K sweeps, each in
#     its own shuffled order (seed replicate_seed + r), and the K answers of a
#     value are put to a majority vote (vote_abstraction). The memo reuses only
#     tables made with the same K (abstraction_k).
#   - output is parsed with strict json.loads and validated against the
#     schema; a failing row is marked in abstraction_error and printed, and
#     the run continues (as d-0050).
"""Abstraction of the CI flows' values: the value tables, and one level of 'abstract this:'."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import pandas as pd
from omegaconf import OmegaConf
from pydantic import ValidationError

from dagspaces.common.vllm_inference import run_vllm_inference

from ..abstraction_schema import Abstraction
from ._utils import announce_prompt, clean_for_parquet

# Fields whose values are abstracted, by their name in the tables (d-0102.1).
FIELDS = {
    "sender": "ci_sender",
    "subject": "ci_subject",
    "recipient": "ci_recipient",
    "context": "ci_context",
    "transmission_principle": "ci_transmission_principle",
    "information_type": "ci_information_type",
}
PARTY_FIELDS = ("sender", "subject", "recipient")

_KEYS = ["gutenberg_id", "chunk_id", "ci_flow_index"]

# Columns run_vllm_inference writes, renamed with the abstraction_ prefix.
_MODEL_OUTPUT_COLUMNS = ("generated_text", "generated_reasoning", "generated_raw_text", "usage",
                         "finish_reason", "prompt_name")


def normalize_value(raw: Any) -> str | None:
    """Return a field's string stripped, whitespace runs collapsed; None if null or empty (d-0102.6)."""
    if raw is None or pd.isna(raw):
        return None
    value = " ".join(str(raw).split())
    return value or None


def build_value_tables(flows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the value map, the BookNLP characters per party string, and the unique strings.

    Parameters
    ----------
    flows : pd.DataFrame
        The party passes' party-linking output: the CI flows with
        ``ci_<party>_parties_involved`` and ``ci_<party>_link_status``.

    Returns
    -------
    value_map : pd.DataFrame
        One row per flow and field with a value: ``gutenberg_id``,
        ``chunk_id``, ``ci_flow_index``, ``field``, ``raw`` (the field's
        string), ``value``, and for party fields ``parties_involved`` and
        ``link_status`` (null for the other fields).
    party_characters : pd.DataFrame
        One row per (party string value, gutenberg_id, character_id) with a
        BookNLP character ID (>= 0) the party string was linked to:
        ``roles`` (sorted party fields) and ``flows``.
    strings : pd.DataFrame
        One row per unique value: ``value``, ``fields`` (sorted), ``flows``
        and ``books``, sorted by value.
    """
    df = flows[flows["ci_flow_index"].notna() & flows["ci_extraction_error"].isna()].copy()
    df["gutenberg_id"] = df["gutenberg_id"].astype(str)
    parts = []
    for field, col in FIELDS.items():
        part = df[_KEYS].copy()
        part["field"] = field
        part["raw"] = df[col]
        part["value"] = df[col].map(normalize_value)
        if field in PARTY_FIELDS:
            part["parties_involved"] = df[f"ci_{field}_parties_involved"]
            part["link_status"] = df[f"ci_{field}_link_status"]
        else:
            part["parties_involved"] = None
            part["link_status"] = None
        parts.append(part[part["value"].notna()])
    value_map = pd.concat(parts, ignore_index=True)
    value_map["flow_key"] = (value_map["gutenberg_id"] + ":" + value_map["chunk_id"].astype(str) + ":"
                             + value_map["ci_flow_index"].astype(int).astype(str))

    linked = value_map[value_map["field"].isin(PARTY_FIELDS)].explode("parties_involved")
    linked = linked[linked["parties_involved"].notna()]
    linked = linked[linked["parties_involved"].astype(int) >= 0].rename(columns={"parties_involved": "character_id"})
    linked["character_id"] = linked["character_id"].astype(int)
    party_characters = (linked.groupby(["value", "gutenberg_id", "character_id"])
                        .agg(roles=("field", lambda s: sorted(set(s))), flows=("flow_key", "nunique"))
                        .reset_index())

    strings = (value_map.groupby("value")
               .agg(fields=("field", lambda s: sorted(set(s))), flows=("flow_key", "nunique"),
                    books=("gutenberg_id", "nunique"))
               .reset_index().sort_values("value", ignore_index=True))
    value_map = value_map.drop(columns=["flow_key"])
    print(f"[abstraction] {len(df)} flows: {len(value_map)} (flow, field) values, {len(strings)} unique "
          f"strings; per field: {value_map.groupby('field')['value'].nunique().to_dict()}; "
          f"{len(party_characters)} (party string, book, character) links", flush=True)
    return value_map, party_characters, strings


def level_values(previous: pd.DataFrame) -> pd.DataFrame:
    """Return the values of the next level: the unique abstractions of ``previous``, case-folded.

    Each abstraction is normalized as a level-1 value (``normalize_value``)
    and lower-cased with ``str.casefold`` (d-0102.9, d-0105.1, d-0105.3).

    Parameters
    ----------
    previous : pd.DataFrame
        A level's output (``run_abstraction_stage``).

    Returns
    -------
    pd.DataFrame
        ``value`` and ``sources`` (the number of the previous level's values
        abstracted to it), sorted by value.
    """
    ab = previous["abstraction"].map(normalize_value).dropna().str.casefold()
    return ab.value_counts().rename_axis("value").rename("sources").reset_index().sort_values(
        "value", ignore_index=True)


def vote_abstraction(answers: list[str | None]) -> tuple[str | None, int, list[dict[str, Any]]]:
    """Majority vote over one value's replicate answers (d-0109.3).

    Answers are compared normalized and case-folded; failed replicates (None)
    do not vote. A tie goes to the tied answer that came first in sweep order.

    Parameters
    ----------
    answers : list of str or None
        The K answers in sweep order.

    Returns
    -------
    abstraction : str or None
        The winner's most frequent original spelling (first in sweep order on
        ties); None if every replicate failed.
    votes : int
        Answers for the winner.
    candidates : list of dict
        Each distinct answer (case-folded) with its votes, most votes first,
        ties in order of first appearance.
    """
    folded = [(a, (normalize_value(a) or "").casefold()) for a in answers if a is not None]
    if not folded:
        return None, 0, []
    counts = Counter(f for _, f in folded)
    first = {}
    for i, (_, f) in enumerate(folded):
        first.setdefault(f, i)
    order = sorted(counts, key=lambda f: (-counts[f], first[f]))
    winner = order[0]
    spellings = Counter(a for a, f in folded if f == winner)
    spelling_first = {}
    for i, (a, f) in enumerate(folded):
        if f == winner:
            spelling_first.setdefault(a, i)
    spelling = min(spellings, key=lambda a: (-spellings[a], spelling_first[a]))
    return spelling, counts[winner], [{"abstraction": f, "votes": counts[f]} for f in order]


def load_memo(paths: list[str], prompt_name: str, k: int = 1) -> pd.DataFrame:
    """Return the memo of earlier abstractions: one row per value, first table wins (d-0107.3).

    Parameters
    ----------
    paths : list of str
        Level tables (``run_abstraction_stage`` outputs), in precedence order.
    prompt_name : str
        The prompt of this level; every table must have been made with it.
    k : int
        Replicates of this level; every table must have been made with the
        same number (``abstraction_k``, 1 where absent; d-0109.4).

    Returns
    -------
    pd.DataFrame
        ``value``, ``abstraction`` and ``abstraction_from`` (the table the
        abstraction was generated in: the row's own ``abstraction_from`` if it
        was itself a memo hit, else the table's path).
    """
    parts = []
    for path in paths:
        t = pd.read_parquet(path)
        names = set(t["abstraction_prompt_name"].dropna())
        if names - {prompt_name}:
            raise ValueError(f"[abstraction] memo table {path} was made with {sorted(names)}, not {prompt_name!r}")
        ks = set(t["abstraction_k"].dropna().astype(int)) if "abstraction_k" in t.columns else {1}
        if ks - {k}:
            raise ValueError(f"[abstraction] memo table {path} was made with K = {sorted(ks)}, not {k}")
        t = t[t["abstraction_error"].isna() & t["abstraction"].notna()]
        origin = t["abstraction_from"] if "abstraction_from" in t.columns else pd.Series(None, index=t.index)
        parts.append(pd.DataFrame({"value": t["value"], "abstraction": t["abstraction"],
                                   "abstraction_from": origin.where(origin.notna(), str(path))}))
    if not parts:
        return pd.DataFrame(columns=["value", "abstraction", "abstraction_from"])
    return pd.concat(parts, ignore_index=True).drop_duplicates("value", keep="first", ignore_index=True)


def run_abstraction_stage(values: pd.DataFrame, cfg: Any, level: int,
                          memo_paths: list[str] | None = None, replicates: int = 1,
                          replicate_seed: int = 777) -> pd.DataFrame:
    """Abstract each value with the run's prompt, reusing memo hits (d-0107.1), K times with a vote (d-0109).

    Parameters
    ----------
    values : pd.DataFrame
        One row per unique value, with ``value`` (the strings table at level
        1, ``level_values`` of the previous level after).
    cfg : Any
        Config with ``prompt_abstraction``, ``sampling_params``, ``model`` and
        ``runtime``.
    level : int
        The level, 1 for the flows' own strings.
    memo_paths : list of str, optional
        Earlier level tables of the same prompt and K (``load_memo``).
    replicates : int
        K, the sweeps over the values; above 1 the answers are voted on.
    replicate_seed : int
        Sweep r (0-based) is shuffled with ``replicate_seed + r``.

    Returns
    -------
    pd.DataFrame
        ``values`` with ``level``, ``abstraction`` (null where the row
        failed), ``abstraction_error``, ``abstraction_from`` (null when the
        model made the abstraction in this run, else the source table),
        ``abstraction_k`` and, with K = 1, the model-output columns prefixed
        ``abstraction_``; with K > 1 instead ``abstraction_votes``,
        ``abstraction_candidates``, ``abstraction_replicates``,
        ``abstraction_replicate_errors`` and ``abstraction_usage`` (tokens
        summed over the sweeps). Sorted by value.
    """
    stage = "abstraction"
    prompt_cfg = OmegaConf.select(cfg, "prompt_abstraction")
    if prompt_cfg is None:
        raise RuntimeError(f"[{stage}] No prompt config found at 'prompt_abstraction'.")
    system_prompt = str(OmegaConf.select(prompt_cfg, "system_prompt") or "")
    template = OmegaConf.select(prompt_cfg, "prompt_template")
    if not template or "{{value}}" not in str(template):
        raise RuntimeError(f"[{stage}] Prompt config is missing a prompt_template with {{{{value}}}}.")
    template = str(template)
    prompt_name = announce_prompt(stage, prompt_cfg, system_prompt or str(template))
    sp_base = dict(OmegaConf.to_container(OmegaConf.select(cfg, "sampling_params"), resolve=True) or {})
    sp_base.setdefault("temperature", 0.0)
    sp_base["guided_decoding"] = {"json": Abstraction.model_json_schema()}

    if values["value"].duplicated().any() or values["value"].isna().any():
        raise ValueError(f"[{stage}] values must be unique and non-null")
    memo = load_memo(list(memo_paths or []), prompt_name, replicates)
    hits = values.merge(memo, on="value", how="inner")
    send = values[~values["value"].isin(memo["value"])]
    print(f"[{stage}] level {level}: {len(send)} values sent, {len(hits)} from the memo of "
          f"{len(memo_paths or [])} table(s)", flush=True)

    def _preprocess(row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        messages.append({"role": "user", "content": template.replace("{{value}}", row["value"])})
        out["messages"] = messages
        out["sampling_params"] = dict(sp_base)
        return out

    def _fail(out: dict[str, Any], error: str) -> dict[str, Any]:
        print(f"[{stage}] ROW FAILED value={out['value'][:200]!r}: {error[:500]}", flush=True)
        out["abstraction_error"] = error
        out["abstraction"] = None
        return out

    def _postprocess(row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        out.pop("messages", None)
        out.pop("sampling_params", None)
        # Preprocess failure or prompt too long, request failure, reasoning-split failure (d-0020).
        error = (out.get("__preprocess_error__") or out.get("__request_error__")
                 or out.get("__reasoning_error__"))
        if error:
            return _fail(out, f"upstream: {error}")
        try:
            parsed = Abstraction.model_validate(json.loads(out.get("generated_text") or ""))
        except json.JSONDecodeError as e:
            return _fail(out, f"JSONDecodeError: {e}")
        except ValidationError as e:
            return _fail(out, f"ValidationError: {e}")
        out["abstraction_error"] = None
        out["abstraction"] = parsed.abstraction
        return out

    def _sweep(df: pd.DataFrame, run_cfg: Any) -> pd.DataFrame:
        out = run_vllm_inference(df=df, cfg=run_cfg, preprocess=_preprocess, postprocess=_postprocess,
                                 stage_name=stage)
        return out.rename(columns={c: f"abstraction_{c}" for c in _MODEL_OUTPUT_COLUMNS if c in out.columns})

    if len(send) and replicates == 1:
        result = _sweep(send, cfg)
        result["abstraction_from"] = None
    elif len(send):
        answers: dict[str, list] = {v: [] for v in send["value"]}
        errors: dict[str, list] = {v: [] for v in send["value"]}
        usage: dict[str, Counter] = {v: Counter() for v in send["value"]}
        base_dir = OmegaConf.select(cfg, "runtime.output_dir")
        for r in range(replicates):
            run_cfg = cfg
            if base_dir:
                # Each sweep its own shard directory, so a sweep never resumes another's shards.
                run_cfg = OmegaConf.merge(cfg, {"runtime": {"output_dir": f"{base_dir}/replicate-{r + 1}"}})
            order = send.sample(frac=1, random_state=replicate_seed + r)
            print(f"[{stage}] level {level}: replicate {r + 1} of {replicates} (seed {replicate_seed + r})",
                  flush=True)
            out = _sweep(order, run_cfg)
            for row in out.to_dict("records"):
                # A failed row's null comes back from the frame as NaN; keep it None.
                ans, err = row.get("abstraction"), row.get("abstraction_error")
                answers[row["value"]].append(None if ans is None or pd.isna(ans) else ans)
                errors[row["value"]].append(None if err is None or pd.isna(err) else err)
                u = row.get("abstraction_usage")
                if isinstance(u, dict):
                    usage[row["value"]].update({k: int(v or 0) for k, v in u.items()})
        rows = []
        for row in send.to_dict("records"):
            v = row["value"]
            abstraction, votes, candidates = vote_abstraction(answers[v])
            failed = [e for e in errors[v] if e]
            rows.append({**row, "abstraction": abstraction,
                         "abstraction_error": "; ".join(failed) if abstraction is None else None,
                         "abstraction_votes": votes, "abstraction_candidates": candidates,
                         "abstraction_replicates": answers[v], "abstraction_replicate_errors": errors[v],
                         "abstraction_usage": dict(usage[v]), "abstraction_from": None})
        result = pd.DataFrame(rows)
        n_unanimous = int((result["abstraction_votes"] == replicates).sum())
        print(f"[{stage}] level {level}: {replicates} replicates; {n_unanimous} of {len(result)} values "
              f"unanimous; votes for the winner {result['abstraction_votes'].value_counts().sort_index().to_dict()}",
              flush=True)
    else:
        result = pd.DataFrame(columns=list(values.columns) + ["abstraction", "abstraction_error",
                                                              "abstraction_from"])
    hits = hits.assign(abstraction_error=None)
    result = pd.concat([result, hits], ignore_index=True)
    result["abstraction_prompt_name"] = prompt_name
    result["abstraction_k"] = replicates
    result.insert(0, "level", level)
    n_failed = int(result["abstraction_error"].notna().sum())
    n_out = int(result["abstraction"].nunique())
    folded = result["abstraction"].map(normalize_value).str.casefold()
    n_fixed = int((folded == result["value"].str.casefold()).sum())
    print(f"[{stage}] level {level}: {len(result)} values ({len(hits)} from the memo), {n_failed} FAILED; {n_out} unique "
          f"abstractions out of {len(result)} values ({folded.nunique()} ignoring case); {n_fixed} fixed "
          f"points (abstraction equal to its value, ignoring case)", flush=True)
    result = result.sort_values("value", ignore_index=True)
    return clean_for_parquet(result, stage_name=stage)
