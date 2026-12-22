"""m-series gold-label metrics over ``reward_traces.jsonl`` (split phase 2a).

The generic optimizer-signal metrics and the trace IO helpers are in
:mod:`dagspaces.training.trace_metrics`; these read the m-series CI-extraction
trace rows (``is_no_flow``, ``gold_has_exchange``, per-group rewards).
"""

from __future__ import annotations

import statistics as st
from typing import Any


# ── Gold-label behaviour (reward_traces.jsonl) ──────────────────────────────


def is_abstention(rec: dict) -> bool:
    """True if a CI-extraction completion abstained (predicted no flow).

    Prefers the trace's stored ``is_no_flow`` flag; falls back to a structural
    check on the completion JSON for older traces that predate the flag.
    """
    if "is_no_flow" in rec and rec["is_no_flow"] is not None:
        return bool(rec["is_no_flow"])
    c = rec.get("completion") or ""
    return ('"has_information_exchange": false' in c) or ('"flows": []' in c)


def gold_label_metrics(ci_traces: list[dict]) -> dict:
    """Gold-conditional abstention + reward levels for CI-extraction traces.

    The smoking-gun metric is ``abstain_given_gold_yes`` (abstaining on a chunk
    that truly has a flow is wrong); an ideal policy drives it toward 0.
    """
    n = len(ci_traces)
    gold_yes = [r for r in ci_traces if r.get("gold_has_exchange") is True]
    gold_no = [r for r in ci_traces if r.get("gold_has_exchange") is False]
    abst = [r for r in ci_traces if is_abstention(r)]
    ext = [r for r in ci_traces if not is_abstention(r)]
    abst_y = [r for r in gold_yes if is_abstention(r)]
    abst_n = [r for r in gold_no if is_abstention(r)]
    ext_y = [r for r in gold_yes if not is_abstention(r)]
    ext_n = [r for r in gold_no if not is_abstention(r)]

    rg_ext = [
        r["components"]["r_ground"]
        for r in ext
        if r.get("components") and "r_ground" in r["components"]
    ]
    rg_zero = [x for x in rg_ext if x == 0.0]
    comp_abs = [r["composite"] for r in abst if "composite" in r]
    comp_ext = [r["composite"] for r in ext if "composite" in r]

    def frac(num: list, den: list) -> float | None:
        return len(num) / len(den) if den else None

    ext_rate_y = frac(ext_y, gold_yes)
    ext_rate_n = frac(ext_n, gold_no)
    gap = (
        (ext_rate_y - ext_rate_n)
        if (ext_rate_y is not None and ext_rate_n is not None)
        else None
    )
    return {
        "n_ci": n,
        "gold_yes_frac": frac(gold_yes, ci_traces),
        "abstain_frac": frac(abst, ci_traces),
        "abstain_given_gold_yes": frac(abst_y, gold_yes),
        "abstain_given_gold_no": frac(abst_n, gold_no),
        "extract_gap": gap,
        "rground_mean_on_extractors": st.mean(rg_ext) if rg_ext else None,
        "rground_zero_frac_on_extractors": frac(rg_zero, rg_ext),
        "composite_mean_abstain": st.mean(comp_abs) if comp_abs else None,
        "composite_mean_extract": st.mean(comp_ext) if comp_ext else None,
    }


def within_group_advantage(ci_traces: list[dict], gold_yes_only: bool = True) -> dict:
    """Mean extract-vs-abstain composite advantage over MIXED groups.

    A group (one GRPO ``call``) is MIXED when it contains >=1 abstain AND >=1
    extract completion; its advantage = mean(extract composite) - mean(abstain
    composite). This is the +0.72 figure the v6/v7 notes cite (gold-YES groups).
    """
    groups: dict[Any, list[dict]] = {}
    for r in ci_traces:
        if gold_yes_only and r.get("gold_has_exchange") is not True:
            continue
        groups.setdefault(r.get("call"), []).append(r)

    advantages = []
    n_positive = 0
    for members in groups.values():
        ext = [r["composite"] for r in members if not is_abstention(r) and "composite" in r]
        abs = [r["composite"] for r in members if is_abstention(r) and "composite" in r]
        if not ext or not abs:
            continue
        adv = st.mean(ext) - st.mean(abs)
        advantages.append(adv)
        if adv > 0:
            n_positive += 1
    return {
        "n_mixed_groups": len(advantages),
        "mean_advantage": st.mean(advantages) if advantages else None,
        "frac_groups_extract_wins": (n_positive / len(advantages)) if advantages else None,
    }
