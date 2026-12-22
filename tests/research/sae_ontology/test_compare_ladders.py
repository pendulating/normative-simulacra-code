"""Tests for the prose-vs-prompted ladder contrast.

The property worth protecting: an arm present in only ONE ladder must never
be folded into the comparison. The prose ladder cut its two 32,768 arms after
3.2 h, so a partial ladder is the normal case here, not the exception — and a
table that silently compared 3 arms while looking like it compared 5 would
misstate the result.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "scripts", "sae_ontology"))

import compare_ladders as C  # noqa: E402


def _ladder(tmp_path, name, arms):
    d = tmp_path / name
    d.mkdir()
    rows = [
        {
            "tag": tag,
            "d_sae": d_sae,
            "alive_pct": 100.0,
            **{f"{lvl}_ratio": r for lvl, r in ratios.items()},
        }
        for tag, d_sae, ratios in arms
    ]
    (d / "ladder_summary.json").write_text(json.dumps(rows))
    return str(d)


FLAT = {"L1": 1.0, "L2": 1.1, "L3": 1.0}


class TestLoad:
    def test_a_missing_summary_raises_rather_than_returning_empty(self, tmp_path):
        with pytest.raises(SystemExit, match="no ladder_summary.json"):
            C.load(str(tmp_path))

    def test_rows_are_keyed_by_tag(self, tmp_path):
        path = _ladder(tmp_path, "a", [("w00512", 512, FLAT)])
        assert set(C.load(path)) == {"w00512"}


class TestComparison:
    def test_arms_in_only_one_ladder_are_excluded_and_announced(
        self, tmp_path, monkeypatch, capsys
    ):
        a = _ladder(tmp_path, "a", [("w00512", 512, FLAT), ("w32768", 32768, FLAT)])
        b = _ladder(tmp_path, "b", [("w00512", 512, FLAT)])
        monkeypatch.setattr(sys, "argv", ["cmp", "--a", a, "--b", b])
        assert C.main() == 0
        out = capsys.readouterr().out
        assert "w32768" in out and "EXCLUDED" in out
        # The excluded arm must not appear as a compared row.
        assert len([l for l in out.splitlines() if l.strip().startswith("w32768 ")]) == 0

    def test_no_shared_arms_raises(self, tmp_path, monkeypatch):
        a = _ladder(tmp_path, "a", [("w00512", 512, FLAT)])
        b = _ladder(tmp_path, "b", [("w08192", 8192, FLAT)])
        monkeypatch.setattr(sys, "argv", ["cmp", "--a", a, "--b", b])
        with pytest.raises(SystemExit, match="no shared arms"):
            C.main()

    def test_delta_is_b_minus_a(self, tmp_path, monkeypatch):
        a = _ladder(tmp_path, "a", [("w02048", 2048, {"L1": 1.0, "L2": 1.1, "L3": 1.0})])
        b = _ladder(tmp_path, "b", [("w02048", 2048, {"L1": 1.5, "L2": 1.4, "L3": 1.2})])
        out = tmp_path / "cmp.json"
        monkeypatch.setattr(
            sys, "argv", ["cmp", "--a", a, "--b", b, "--out", str(out)]
        )
        assert C.main() == 0
        arm = json.loads(out.read_text())["arms"][0]
        assert arm["L2_delta"] == pytest.approx(0.3)
        assert arm["L1_delta"] == pytest.approx(0.5)

    def test_the_removed_sphere_level_is_not_compared(self, tmp_path):
        # L0 was removed from the ontology on 2026-08-20. Old summaries still
        # carry L0_ratio, and it must not reappear in a results table.
        assert "L0" not in C.LEVELS
