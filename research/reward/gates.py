"""m-series promotion gates (d) and (e), on top of the framework's (a)-(c).

  d. no_flow_rate       — fraction of no-flow completions in the most
                          recent reward traces must stay within
                          ``no_flow_tolerance`` of the gold base rate
                          (guards against collapse onto the lazy path).
  e. direct_discrimination — pooled Youden's J over the per-flow gold/pred
                          records in the trace tail must reach
                          ``min_youden_j`` (m-series chunk-denominator core
                          only; total reward can rise for reasons that are
                          not discrimination — format, hedge mass — and the
                          m1 wave promoted four cells at the blanket floor).

Gates (a)-(c) and the report format are in :mod:`dagspaces.training.gates`.
Use via ``scripts/models/check_grpo_promotion_gates.py <checkpoint_dir>`` (exits
non-zero on failure, for sweep scripting) or import ``check_promotion_gates``
(``training.grpo.promotion_gates`` in ``m_series.yaml``).
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

from dagspaces.training.gates import DEFAULT_THRESHOLDS as FRAMEWORK_THRESHOLDS
from dagspaces.training.gates import check_promotion_gates as check_framework_gates

#: Gate (d) and (e) thresholds; (a)-(c) are ``dagspaces.training.gates.DEFAULT_THRESHOLDS``.
M_SERIES_THRESHOLDS: dict[str, float] = {
    "no_flow_tolerance": 0.15,   # |trace no-flow rate − gold base rate|
    "trace_tail_calls": 20,      # reward-trace calls used for gate (d)
    "min_youden_j": 0.05,        # LABEL-only pooled J floor over the trace
                                 # tail (gate e); matched flows only, so 0 =
                                 # blanket floor and ±0.05 = m1 noise band
                                 # (recall is reported as miss_frac, not
                                 # gated — audit 2026-07-28)
    "j_trace_tail_calls": 100,   # reward-trace calls pooled for gate (e)
}

#: All thresholds, in report order.
DEFAULT_THRESHOLDS: dict[str, float] = {**FRAMEWORK_THRESHOLDS, **M_SERIES_THRESHOLDS}


def _gate_no_flow(
    traces_path: str,
    gold_base_rate: float | None,
    tolerance: float,
    tail_calls: int,
) -> dict[str, Any]:
    if gold_base_rate is None:
        return {"status": "skipped", "reason": "gold base rate unavailable"}
    if not os.path.exists(traces_path):
        return {"status": "skipped", "reason": f"no traces at {traces_path}"}

    rows: list[dict[str, Any]] = []
    with open(traces_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            # Keeper traces: task_type == "ci_extraction" with `is_no_flow`.
            # Modular traces: task_type == "extract" with `no_flow` set only
            # on abstain-routed rows. The gate was DEAD on every modular run
            # until 2026-07-28 (m1's gates all show it skipped) because it
            # only knew the keeper schema.
            if row.get("task_type") in ("ci_extraction", "extract"):
                rows.append(row)
    if not rows:
        return {"status": "skipped", "reason": "no extract-task trace rows"}

    max_call = max(r.get("call", 0) for r in rows)
    tail = [r for r in rows if r.get("call", 0) > max_call - tail_calls]
    rate = sum(
        1 for r in tail if r.get("is_no_flow", r.get("no_flow", False))
    ) / len(tail)
    deviation = abs(rate - gold_base_rate)
    return {
        "status": "pass" if deviation <= tolerance else "fail",
        "trace_no_flow_rate": round(rate, 4),
        "gold_base_rate": round(gold_base_rate, 4),
        "deviation": round(deviation, 4),
        "tolerance": tolerance,
        "n_tail_completions": len(tail),
    }


def _gate_direct_discrimination(
    traces_path: str,
    min_j: float,
    tail_calls: int,
) -> dict[str, Any]:
    """Gate (e): pooled Youden's J from the traces' per-flow gold/pred records.

    Reads the ``direct_flows`` lists the chunk-denominator R-DIRECT scorer
    logs per scored completion (modular_reward, 2026-07-28) — deliberately
    disk-only so a W&B crash cannot lose the verdict (m1's core lost its
    last 150 steps of discrimination metrics exactly that way). A hit is
    ``pred == gold``; a miss, hedge, or unmatched teacher flow all score 0
    for their class — J here prices recall as well as labelling, matching
    the reward. Skipped (never failed) when the traces carry no
    ``direct_flows`` (−outcome cells, per-flow fallback path, pre-R2 runs).
    """
    if not os.path.exists(traces_path):
        return {"status": "skipped", "reason": f"no traces at {traces_path}"}

    rows: list[dict[str, Any]] = []
    global_max_call = -1
    with open(traces_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            global_max_call = max(global_max_call, int(row.get("call", 0) or 0))
            if row.get("direct_flows"):
                rows.append(row)
    if not rows:
        return {"status": "skipped",
                "reason": "no direct_flows trace rows (not a chunk-"
                          "denominator direct-core run?)"}

    max_call = max(r.get("call", 0) for r in rows)
    # Staleness guard (audit 2026-07-28, gates C1): if the direct core
    # silently stopped scoring (embedding outage -> group-neutral), the last
    # direct_flows rows predate the end of training and a verdict on them
    # would describe a policy from N calls earlier — while LOOKING healthy.
    if global_max_call - max_call > 2:
        return {
            "status": "fail",
            "reason": (f"direct core stopped scoring at call {max_call} of "
                       f"{global_max_call} — the tail is stale (embedding "
                       "outage?); no discrimination verdict is possible"),
            "last_direct_call": max_call,
            "last_trace_call": global_max_call,
            "threshold": min_j,
        }
    tail = [r for r in rows if r.get("call", 0) > max_call - tail_calls]
    # LABEL-only J (audit 2026-07-28, R2-M5): unmatched teacher flows
    # (pred None) are EXCLUDED here — including them makes J carry the match
    # rate, whose blanket floor is m-1 (launch J ~= -0.23), so the 0.05
    # threshold would fail every cell for a recall reason. Recall is reported
    # alongside as miss_frac; the REWARD still prices it.
    hits_by_class: dict[str, list[int]] = {}
    n_missed = 0
    n_teacher = 0
    for r in tail:
        for fl in r["direct_flows"]:
            gold = fl.get("gold")
            if gold is None:
                continue
            n_teacher += 1
            if fl.get("pred") is None:
                n_missed += 1
                continue
            hits_by_class.setdefault(str(gold), []).append(
                1 if fl.get("pred") == gold else 0
            )
    if len(hits_by_class) < 2:
        return {"status": "skipped",
                "reason": f"tail carries {len(hits_by_class)} matched gold "
                          "class(es); J needs both"}

    recalls = {c: sum(v) / len(v) for c, v in hits_by_class.items()}
    j = sum(recalls.values()) - 1.0
    return {
        "status": "pass" if j >= min_j else "fail",
        "youden_j": round(j, 4),
        "recalls": {c: round(r, 4) for c, r in recalls.items()},
        "miss_frac": round(n_missed / n_teacher, 4) if n_teacher else None,
        "n_flow_judgments": sum(len(v) for v in hits_by_class.values()),
        "n_tail_completions": len(tail),
        "threshold": min_j,
    }


def _gold_base_rate(checkpoint_dir: str) -> float | None:
    gold_base_rate: float | None = None
    meta_path = os.path.join(checkpoint_dir, "training_metadata.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            n_flow = meta.get("n_flow_chunks")
            n_no_flow = meta.get("n_no_flow_chunks")
            if n_flow is not None and n_no_flow is not None and (n_flow + n_no_flow) > 0:
                gold_base_rate = n_no_flow / (n_flow + n_no_flow)
        except Exception as e:
            # Do NOT swallow silently. gold_base_rate stays None, and
            # _gate_no_flow then returns status="skipped". A silently skipped
            # promotion gate is a known failure mode in this file — see the
            # comment in _gate_no_flow about the gate being DEAD on every
            # modular run until 2026-07-28. The verdict must say WHY.
            print(
                f"[gates] could not read n_flow_chunks / n_no_flow_chunks from "
                f"{meta_path}, so the no-flow gate will SKIP: "
                f"{type(e).__name__}: {e}",
                file=sys.stderr,
                flush=True,
            )

    return gold_base_rate


def gate_no_flow_rate(checkpoint_dir: str, th: dict[str, float]) -> dict[str, Any]:
    """Gate (d), against the gold base rate in ``training_metadata.json``."""
    return _gate_no_flow(
        os.path.join(checkpoint_dir, "reward_traces.jsonl"),
        _gold_base_rate(checkpoint_dir),
        th["no_flow_tolerance"],
        int(th["trace_tail_calls"]),
    )


def gate_direct_discrimination(checkpoint_dir: str, th: dict[str, float]) -> dict[str, Any]:
    """Gate (e)."""
    return _gate_direct_discrimination(
        os.path.join(checkpoint_dir, "reward_traces.jsonl"),
        th["min_youden_j"],
        int(th["j_trace_tail_calls"]),
    )


def check_promotion_gates(
    checkpoint_dir: str,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Gates (a)-(e) for an m-series GRPO checkpoint directory.

    Expects the layout the training stage writes: ``checkpoint-N/
    trainer_state.json``, ``reward_traces.jsonl``, ``training_metadata.json``.
    Returns the framework report (per-gate results and ``promote``).
    """
    return check_framework_gates(
        checkpoint_dir,
        thresholds,
        extra_thresholds=M_SERIES_THRESHOLDS,
        extra_gates={
            "no_flow_rate": gate_no_flow_rate,
            "direct_discrimination": gate_direct_discrimination,
        },
    )
