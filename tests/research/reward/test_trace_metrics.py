"""The m-series gold-label trace metrics (research/reward/trace_metrics.py).

Moved from tests/grpo_training/test_trace_metrics.py in split phase 2a; the
optimizer-signal tests stay in tests/training/test_trace_metrics.py.
"""

from __future__ import annotations

import pytest

from research.reward.trace_metrics import (
    gold_label_metrics,
    is_abstention,
    within_group_advantage,
)


def test_is_abstention_prefers_flag_then_falls_back():
    assert is_abstention({"is_no_flow": True}) is True
    assert is_abstention({"is_no_flow": False}) is False
    # no flag -> structural fallback on completion JSON
    assert is_abstention({"completion": '{"flows": []}'}) is True
    assert is_abstention({"completion": '{"has_information_exchange": false}'}) is True
    assert is_abstention({"completion": '{"flows": [{"x": 1}]}'}) is False


def _ci_traces():
    """Two GRPO groups (call 0/1), gold=YES, each mixed (1 abstain + 1 extract)."""
    def rec(call, no_flow, gold_yes, rground, composite):
        return {
            "task_type": "ci_extraction",
            "call": call,
            "is_no_flow": no_flow,
            "gold_has_exchange": gold_yes,
            "components": {"r_ground": rground},
            "composite": composite,
        }
    return [
        rec(0, True, True, 0.0, -0.10),   # abstain on gold-YES (wrong)
        rec(0, False, True, 0.80, 0.62),  # extract on gold-YES
        rec(1, True, True, 0.0, -0.08),   # abstain on gold-YES (wrong)
        rec(1, False, True, 0.00, 0.40),  # extract, but R_ground==0
    ]


def test_gold_label_metrics_conditional_abstention():
    m = gold_label_metrics(_ci_traces())
    assert m["n_ci"] == 4
    assert m["gold_yes_frac"] == pytest.approx(1.0)
    assert m["abstain_frac"] == pytest.approx(0.5)
    # 2 of 4 gold-YES rows abstained
    assert m["abstain_given_gold_yes"] == pytest.approx(0.5)
    assert m["abstain_given_gold_no"] is None  # no gold-NO rows present


def test_gold_label_rground_and_composite():
    m = gold_label_metrics(_ci_traces())
    # extractors: r_ground 0.80 and 0.00 -> mean 0.40, half are zero
    assert m["rground_mean_on_extractors"] == pytest.approx(0.40)
    assert m["rground_zero_frac_on_extractors"] == pytest.approx(0.5)
    assert m["composite_mean_extract"] == pytest.approx(0.51)   # (0.62+0.40)/2
    assert m["composite_mean_abstain"] == pytest.approx(-0.09)  # (-0.10-0.08)/2


def test_within_group_advantage_gold_yes():
    a = within_group_advantage(_ci_traces(), gold_yes_only=True)
    assert a["n_mixed_groups"] == 2
    # group0: 0.62-(-0.10)=0.72 ; group1: 0.40-(-0.08)=0.48 ; mean 0.60
    assert a["mean_advantage"] == pytest.approx(0.60)
    assert a["frac_groups_extract_wins"] == pytest.approx(1.0)


def test_within_group_skips_homogeneous_groups():
    # A group with only extractors contributes no advantage (no contrast).
    traces = [
        {"task_type": "ci_extraction", "call": 5, "is_no_flow": False,
         "gold_has_exchange": True, "composite": 0.5},
        {"task_type": "ci_extraction", "call": 5, "is_no_flow": False,
         "gold_has_exchange": True, "composite": 0.6},
    ]
    a = within_group_advantage(traces, gold_yes_only=True)
    assert a["n_mixed_groups"] == 0
    assert a["mean_advantage"] is None


# ── IO helpers ──────────────────────────────────────────────────────────────
