"""Tests for the June 2026 GRPO reward/optimizer improvements.

Covers the pure-logic pieces introduced by the Phase 2–5 redesign
(see wiki/changelog/2026-06-09_grpo_phase1_optimizer_revision.md):

* ``_rankings_to_scores`` — listwise rank → per-candidate reward blending
* ``check_promotion_gates`` — trainer-state / trace gate evaluation

Network-dependent paths (judge/embedding clients, vLLM sampling) are
exercised on the cluster, not here.
"""

from __future__ import annotations

import json
import os

import pytest

from dagspaces.grpo_training.gates import check_promotion_gates
from dagspaces.grpo_training.stages.online_rground import _rankings_to_scores


# ---------------------------------------------------------------------------
# _rankings_to_scores
# ---------------------------------------------------------------------------

class TestRankingsToScores:
    def test_full_ranking_orders_scores(self):
        rankings = [
            {"candidate_index": 0, "rank": 2, "grounding_score": 0.8},
            {"candidate_index": 1, "rank": 1, "grounding_score": 0.9},
            {"candidate_index": 2, "rank": 3, "grounding_score": 0.1},
        ]
        scores = _rankings_to_scores(rankings, 3, rank_weight=0.5)
        # rank 1 → rank_component 1.0; rank 3 → 0.0
        assert scores[1] == pytest.approx(0.5 * 1.0 + 0.5 * 0.9)
        assert scores[0] == pytest.approx(0.5 * 0.5 + 0.5 * 0.8)
        assert scores[2] == pytest.approx(0.5 * 0.0 + 0.5 * 0.1)
        assert scores[1] > scores[0] > scores[2]

    def test_strict_ranking_always_discriminates(self):
        # Identical grounding scores (the absolute-mode failure) must still
        # produce distinct rewards — this is the point of ranked mode.
        rankings = [
            {"candidate_index": i, "rank": i + 1, "grounding_score": 0.9}
            for i in range(4)
        ]
        scores = _rankings_to_scores(rankings, 4, rank_weight=0.5)
        assert len(set(scores)) == 4

    def test_single_candidate_uses_grounding_only(self):
        scores = _rankings_to_scores(
            [{"candidate_index": 0, "rank": 1, "grounding_score": 0.7}], 1,
        )
        assert scores == [pytest.approx(0.7)]

    def test_out_of_range_indices_ignored(self):
        rankings = [
            {"candidate_index": 5, "rank": 1, "grounding_score": 1.0},
            {"candidate_index": -1, "rank": 2, "grounding_score": 1.0},
            {"candidate_index": 0, "rank": 1, "grounding_score": 0.4},
        ]
        scores = _rankings_to_scores(rankings, 2, rank_weight=0.5)
        assert scores[0] == pytest.approx(0.5 * 1.0 + 0.5 * 0.4)
        assert scores[1] == 0.0

    def test_rank_and_grounding_clamped(self):
        rankings = [
            {"candidate_index": 0, "rank": 99, "grounding_score": 7.0},
            {"candidate_index": 1, "rank": 0, "grounding_score": -3.0},
        ]
        scores = _rankings_to_scores(rankings, 2, rank_weight=0.5)
        assert scores[0] == pytest.approx(0.5 * 0.0 + 0.5 * 1.0)
        assert scores[1] == pytest.approx(0.5 * 1.0 + 0.5 * 0.0)


# ---------------------------------------------------------------------------
# Promotion gates
# ---------------------------------------------------------------------------

def _write_checkpoint(tmp_path, rewards, frac_zero_std=0.05, kl=0.02,
                      no_flow_frac=0.5, gold_no_flow_rate=0.5,
                      eval_rewards=None, direct_recalls=(0.9, 0.6)):
    """Synthesize the artifacts check_promotion_gates reads.

    ``direct_recalls`` = (appropriate, inappropriate) per-class hit rates for
    the synthesized ``direct_flows`` trace records (gate e); pass ``None`` to
    omit them (pre-R2 runs / −outcome cells → gate skips).
    """
    ckpt = tmp_path / "checkpoint"
    step_dir = ckpt / f"checkpoint-{len(rewards) * 10}"
    step_dir.mkdir(parents=True)

    log_history = []
    for i, r in enumerate(rewards):
        entry = {"step": (i + 1) * 10, "reward": r,
                 "frac_reward_zero_std": frac_zero_std}
        if kl is not None:
            entry["kl"] = kl
        log_history.append(entry)
    for i, r in enumerate(eval_rewards or []):
        log_history.append({"step": (i + 1) * 10, "eval_reward": r})
    (step_dir / "trainer_state.json").write_text(
        json.dumps({"log_history": log_history})
    )

    n_no_flow_rows = int(round(no_flow_frac * 8))
    trace_rows = []
    for call in range(30):
        for idx in range(8):
            trace_rows.append({
                "call": call,
                "task_type": "ci_extraction",
                "is_no_flow": idx < n_no_flow_rows,
            })
        if direct_recalls is not None:
            ra, ri = direct_recalls
            flows = []
            for j in range(10):
                hit = j < int(round(ra * 10))
                flows.append({"gold": "appropriate",
                              "pred": "appropriate" if hit else "inappropriate",
                              "sim": 0.8})
            for j in range(10):
                hit = j < int(round(ri * 10))
                flows.append({"gold": "inappropriate",
                              "pred": "inappropriate" if hit else "appropriate",
                              "sim": 0.8})
            trace_rows.append({"call": call, "task_type": "extract",
                               "route": "scored", "direct_flows": flows})
    (ckpt / "reward_traces.jsonl").write_text(
        "\n".join(json.dumps(r) for r in trace_rows)
    )

    n_total = 100
    n_no_flow = int(round(gold_no_flow_rate * n_total))
    (ckpt / "training_metadata.json").write_text(json.dumps({
        "n_flow_chunks": n_total - n_no_flow,
        "n_no_flow_chunks": n_no_flow,
    }))
    return str(ckpt)


class TestPromotionGates:
    def test_healthy_run_promotes(self, tmp_path):
        ckpt = _write_checkpoint(
            tmp_path, rewards=[0.40, 0.42, 0.45, 0.47, 0.50, 0.55],
        )
        report = check_promotion_gates(ckpt)
        assert report["promote"] is True
        assert all(g["status"] == "pass" for g in report["gates"].values())
        # fixture recalls (0.9, 0.6) → J = 0.5, comfortably above the floor
        assert report["gates"]["direct_discrimination"]["youden_j"] == \
            pytest.approx(0.5)

    def test_m1_scale_gain_now_fails_trend_gate(self, tmp_path):
        # Regression on the m1 incident: core's +0.0027 "gain" was promoted
        # by the old 0.0 threshold. Under min_reward_gain=0.02 a run must
        # beat launch noise, not tie it.
        ckpt = _write_checkpoint(
            tmp_path,
            rewards=[0.5455, 0.5460, 0.5455, 0.5470, 0.5465, 0.5481],
        )
        report = check_promotion_gates(ckpt)
        assert report["gates"]["reward_trend"]["status"] == "fail"
        assert report["promote"] is False

    def test_blanket_labeler_fails_discrimination_gate(self, tmp_path):
        # Total reward rises but the policy labels EVERYTHING appropriate:
        # recalls 1.0 / 0.0 → J = 0 → gate e fails. This is the m1 failure
        # mode (reward 0.73 at the blanket floor) that gates a-d cannot see.
        ckpt = _write_checkpoint(
            tmp_path,
            rewards=[0.40, 0.42, 0.45, 0.47, 0.50, 0.55],
            direct_recalls=(1.0, 0.0),
        )
        report = check_promotion_gates(ckpt)
        gate = report["gates"]["direct_discrimination"]
        assert gate["status"] == "fail"
        assert gate["youden_j"] == pytest.approx(0.0)
        assert report["promote"] is False

    def test_discrimination_gate_skips_without_direct_flows(self, tmp_path):
        # −outcome cells / pre-R2 traces carry no direct_flows: skip, never
        # fail (a skipped gate must not block promotion).
        ckpt = _write_checkpoint(
            tmp_path,
            rewards=[0.40, 0.42, 0.45, 0.47, 0.50, 0.55],
            direct_recalls=None,
        )
        report = check_promotion_gates(ckpt)
        assert report["gates"]["direct_discrimination"]["status"] == "skipped"
        assert report["promote"] is True

    def test_flat_reward_fails_trend_gate(self, tmp_path):
        # The May 2026 production curve: flat-to-declining.
        ckpt = _write_checkpoint(
            tmp_path,
            rewards=[0.458, 0.405, 0.450, 0.399, 0.423, 0.419, 0.403, 0.393, 0.405],
            kl=None,  # beta=0 → no KL logged
        )
        report = check_promotion_gates(ckpt)
        assert report["gates"]["reward_trend"]["status"] == "fail"
        assert report["gates"]["reward_trend"]["source"] == "reward"
        assert report["gates"]["kl_bounded"]["status"] == "skipped"
        assert report["promote"] is False

    def test_trend_gate_prefers_eval_reward(self, tmp_path):
        # 2026-06-09 review, S3: a rising training-batch reward can be
        # reward hacking; the held-out dev curve is authoritative when
        # logged. Train rises but eval is flat → fail.
        ckpt = _write_checkpoint(
            tmp_path,
            rewards=[0.40, 0.42, 0.45, 0.47, 0.50, 0.55],
            eval_rewards=[0.45, 0.44, 0.46, 0.45, 0.44, 0.45],
        )
        report = check_promotion_gates(ckpt)
        assert report["gates"]["reward_trend"]["source"] == "eval_reward"
        assert report["gates"]["reward_trend"]["status"] == "fail"

    def test_trend_gate_eval_reward_rising_promotes(self, tmp_path):
        ckpt = _write_checkpoint(
            tmp_path,
            rewards=[0.40, 0.41, 0.40, 0.41, 0.40, 0.41],
            eval_rewards=[0.40, 0.43, 0.46, 0.49, 0.52, 0.55],
        )
        report = check_promotion_gates(ckpt)
        assert report["gates"]["reward_trend"]["source"] == "eval_reward"
        assert report["gates"]["reward_trend"]["status"] == "pass"

    def test_trend_gate_falls_back_with_sparse_eval_logs(self, tmp_path):
        ckpt = _write_checkpoint(
            tmp_path,
            rewards=[0.40, 0.42, 0.45, 0.47, 0.50, 0.55],
            eval_rewards=[0.45, 0.44],  # < 3 points → train fallback
        )
        report = check_promotion_gates(ckpt)
        assert report["gates"]["reward_trend"]["source"] == "reward"
        assert report["gates"]["reward_trend"]["status"] == "pass"

    def test_tied_groups_fail_zero_std_gate(self, tmp_path):
        ckpt = _write_checkpoint(
            tmp_path, rewards=[0.4, 0.45, 0.5, 0.55], frac_zero_std=0.4,
        )
        report = check_promotion_gates(ckpt)
        assert report["gates"]["zero_std_groups"]["status"] == "fail"
        assert report["promote"] is False

    def test_no_flow_collapse_fails_gate(self, tmp_path):
        # 75% no-flow completions against a 50% gold base rate (May sweep
        # observed 77.6%).
        ckpt = _write_checkpoint(
            tmp_path, rewards=[0.4, 0.45, 0.5, 0.55],
            no_flow_frac=0.75, gold_no_flow_rate=0.5,
        )
        report = check_promotion_gates(ckpt)
        assert report["gates"]["no_flow_rate"]["status"] == "fail"
        assert report["promote"] is False

    def test_kl_blowup_fails_gate(self, tmp_path):
        ckpt = _write_checkpoint(
            tmp_path, rewards=[0.4, 0.45, 0.5, 0.55], kl=2.5,
        )
        report = check_promotion_gates(ckpt)
        assert report["gates"]["kl_bounded"]["status"] == "fail"
        assert report["promote"] is False

    def test_missing_trainer_state_blocks_promotion(self, tmp_path):
        report = check_promotion_gates(str(tmp_path / "nonexistent"))
        assert report["promote"] is False
        assert "error" in report


class TestGateAuditFixes:
    """Audit 2026-07-28: staleness guard, label-only J, modular no_flow schema."""

    def test_stale_direct_tail_fails_loudly(self, tmp_path):
        # Direct core silently stops (embedding outage -> group-neutral):
        # the last direct_flows rows predate the end of training. The gate
        # must FAIL with a staleness reason, not pass on old data.
        ckpt = _write_checkpoint(
            tmp_path, rewards=[0.40, 0.42, 0.45, 0.47, 0.50, 0.55],
            direct_recalls=None,
        )
        rows = []
        for call in range(30):
            row = {"call": call, "task_type": "extract", "route": "scored"}
            if call < 15:  # direct core died at call 15
                row["direct_flows"] = [
                    {"gold": "appropriate", "pred": "appropriate", "sim": 0.8},
                    {"gold": "inappropriate", "pred": "inappropriate", "sim": 0.8},
                ]
            rows.append(row)
        (tmp_path / "checkpoint" / "reward_traces.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows))
        report = check_promotion_gates(ckpt)
        gate = report["gates"]["direct_discrimination"]
        assert gate["status"] == "fail"
        assert "stale" in gate["reason"]
        assert report["promote"] is False

    def test_misses_reported_not_gated(self, tmp_path):
        # Label-only J: unmatched teacher flows (pred None) must not drag J
        # below the floor — they are reported as miss_frac instead.
        ckpt = _write_checkpoint(
            tmp_path, rewards=[0.40, 0.42, 0.45, 0.47, 0.50, 0.55],
            direct_recalls=None,
        )
        rows = []
        for call in range(30):
            flows = [
                {"gold": "appropriate", "pred": "appropriate", "sim": 0.8},
                {"gold": "inappropriate", "pred": "inappropriate", "sim": 0.8},
                {"gold": "appropriate", "pred": None, "sim": None},
                {"gold": "inappropriate", "pred": None, "sim": None},
            ]
            rows.append({"call": call, "task_type": "extract",
                         "route": "scored", "direct_flows": flows})
        (tmp_path / "checkpoint" / "reward_traces.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows))
        report = check_promotion_gates(ckpt)
        gate = report["gates"]["direct_discrimination"]
        assert gate["status"] == "pass"      # label J = 1.0 despite 50% misses
        assert gate["youden_j"] == 1.0
        assert gate["miss_frac"] == 0.5

    def test_no_flow_gate_reads_modular_schema(self, tmp_path):
        # The gate was DEAD on every modular run (keeper-only keys). Modular
        # rows: task_type "extract", `no_flow` on abstain routes.
        ckpt = _write_checkpoint(
            tmp_path, rewards=[0.40, 0.42, 0.45, 0.47, 0.50, 0.55],
            no_flow_frac=0.0, gold_no_flow_rate=0.5, direct_recalls=(0.9, 0.6),
        )
        rows = []
        for call in range(30):
            for idx in range(8):
                row = {"call": call, "task_type": "extract"}
                if idx < 4:
                    row["no_flow"] = True   # modular abstain-route key
                rows.append(row)
        # keep gate (e) alive alongside
        for call in range(30):
            flows = [{"gold": "appropriate", "pred": "appropriate", "sim": 0.8},
                     {"gold": "inappropriate", "pred": "inappropriate", "sim": 0.8}]
            rows.append({"call": call, "task_type": "extract",
                         "route": "scored", "direct_flows": flows})
        (tmp_path / "checkpoint" / "reward_traces.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows))
        report = check_promotion_gates(ckpt)
        gate = report["gates"]["no_flow_rate"]
        assert gate["status"] == "pass"
        assert gate["trace_no_flow_rate"] > 0.3   # not the dead-gate constant 0
