"""Tests for the interpret_top_activations null overhaul and the
span_signal_survival reps-cache identity guard.

Two properties worth protecting:

* The null must be a real SAMPLE now. The old code cycled three fixed
  fracs, so every run reported the same three rotations and no dispersion;
  the random per-feature offsets must be reproducible under --null-seed,
  stay inside the open unit interval (frac 0 and frac 1 both rotate a
  window back onto itself, which would make the "null" a copy of the
  observation), and support mean-vs-SD / p_emp / z readings.
* A reps-cache hit must never stand in for arms it does not contain. The
  old gate was record count alone, so rerunning with different SAE arms
  into the same --out silently returned stale numbers.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "scripts", "sae_ontology")
)

import interpret_top_activations as ITA  # noqa: E402
import span_signal_survival as SSS  # noqa: E402


class TestSampleNullFracs:
    def test_deterministic_under_a_fixed_seed(self):
        a = ITA.sample_null_fracs(np.random.default_rng(0), 16)
        b = ITA.sample_null_fracs(np.random.default_rng(0), 16)
        assert np.array_equal(a, b)

    def test_different_seeds_draw_different_offsets(self):
        a = ITA.sample_null_fracs(np.random.default_rng(0), 16)
        b = ITA.sample_null_fracs(np.random.default_rng(1), 16)
        assert not np.array_equal(a, b)

    def test_fracs_stay_inside_the_valid_rotation_range(self):
        # Endpoints excluded: frac=0 and frac=1 both step a window onto
        # itself, reproducing the OBSERVED statistic instead of a null.
        fracs = ITA.sample_null_fracs(np.random.default_rng(0), 1000)
        assert fracs.shape == (1000,)
        assert ((fracs > 0.0) & (fracs < 1.0)).all()

    def test_per_feature_offsets_reach_different_positions(self):
        # One feature rotated onto the labelled band, its neighbour rotated
        # off it, from the SAME draw — proves offsets are applied per feature.
        class _Rotation:
            ctx = 4

            def __call__(self, flat, frac):
                row, pos = divmod(flat, self.ctx)
                step = max(1, int(8 * frac))
                return ((row + step) % 8) * self.ctx + pos

        topn, d_sae = 4, 2
        tv = np.ones((topn, d_sae))
        tp = np.tile(np.arange(topn), (d_sae, 1)).T  # row-0 flats for both
        pos_labels = {f: ["a"] for f in (8, 9, 10, 11)}
        base = {"a": 4 / 32}
        per_feature = ITA.modal_labels(
            tv, tp, pos_labels, base, topn=topn, min_labelled=2,
            rotation=_Rotation(), frac=np.array([0.25, 0.75]),
        )
        # frac .25 -> step 2 -> row 2 (labelled); frac .75 -> step 6 -> row 6
        # (unlabelled, filtered by min_labelled).
        assert set(per_feature["feature"]) == {0}
        assert (per_feature["share"] == 1.0).all()
        shared = ITA.modal_labels(
            tv, tp, pos_labels, base, topn=topn, min_labelled=2,
            rotation=_Rotation(), frac=0.25,
        )
        assert set(shared["feature"]) == {0, 1}


class TestNullStats:
    def test_p_emp_is_the_expected_fraction_on_a_toy_case(self):
        stats = ITA.null_stats(5.0, [1.0, 2.0, 3.0, 4.0, 5.0])
        assert 0.0 <= stats["p_emp"] <= 1.0
        assert stats["p_emp"] == pytest.approx(1 / 5)

    def test_p_emp_bounds_hold(self):
        lo = ITA.null_stats(10.0, [1.0, 2.0, 3.0])
        hi = ITA.null_stats(0.0, [1.0, 2.0, 3.0])
        assert lo["p_emp"] == 0.0
        assert hi["p_emp"] == 1.0

    def test_null_sd_is_positive_across_draws(self):
        stats = ITA.null_stats(3.0, [1.0, 2.0, 3.0, 5.0, 8.0])
        assert stats["null_sd"] > 0.0

    def test_z_is_none_when_the_null_has_no_dispersion(self):
        stats = ITA.null_stats(2.0, [2.0, 2.0, 2.0])
        assert stats["null_sd"] == 0.0
        assert stats["z"] is None

    def test_n_null_draws_is_reported(self):
        stats = ITA.null_stats(1.0, [0.0, 1.0])
        assert stats["n_null_draws"] == 2


_IDENTITY_KWARGS = dict(
    cache_path="/data/cache",
    token_index_path="/data/token_index.parquet",
    label_spans_path="/data/spans.parquet",
    ontology_path="/data/onto.parquet",
    level="L3",
    family="L3:tp",
    min_tokens=3,
    max_classes=10,
    min_count=100,
    pooling_params={"k": 32},
)


class TestRepsCacheIdentity:
    def test_identity_changes_with_the_sae_arm_set(self):
        base = SSS.cache_identity(sae_specs=["a=/x"], **_IDENTITY_KWARGS)
        more = SSS.cache_identity(sae_specs=["a=/x", "b=/y"], **_IDENTITY_KWARGS)
        assert base != more

    def test_arm_order_does_not_change_identity(self):
        ab = SSS.cache_identity(sae_specs=["a=/x", "b=/y"], **_IDENTITY_KWARGS)
        ba = SSS.cache_identity(sae_specs=["b=/y", "a=/x"], **_IDENTITY_KWARGS)
        assert ab == ba

    def test_identity_changes_with_pooling_and_span_definition(self):
        base = SSS.cache_identity(sae_specs=["a=/x"], **_IDENTITY_KWARGS)
        other_k = SSS.cache_identity(
            sae_specs=["a=/x"], **{**_IDENTITY_KWARGS, "pooling_params": {"k": 64}}
        )
        other_level = SSS.cache_identity(
            sae_specs=["a=/x"], **{**_IDENTITY_KWARGS, "level": "L1"}
        )
        assert base != other_k
        assert base != other_level

    def test_a_matching_blob_missing_a_tag_raises_not_proceeds(self, tmp_path):
        import torch

        identity = SSS.cache_identity(sae_specs=["a=/x", "b=/y"], **_IDENTITY_KWARGS)
        path = tmp_path / "pooled_reps.pt"
        torch.save(
            {"n": 7, "identity": identity,
             "reps": {"a_mean": torch.zeros(2, 4), "a_max": torch.zeros(2, 4),
                      "a_random": torch.zeros(2, 4)}},
            path,
        )
        with pytest.raises(ValueError, match="delete the stale file"):
            SSS.load_reps_blob(
                str(path), identity=identity, required_tags=["a", "b"], n_records=7
            )

    def test_a_stale_blob_returns_none_for_rebuild(self, tmp_path):
        import torch

        path = tmp_path / "pooled_reps.pt"
        torch.save({"n": 7, "reps": {"a_mean": torch.zeros(2)}}, path)
        # Legacy blob without an identity field, and a wrong-record-count blob,
        # are both stale — rebuilt, never trusted.
        assert SSS.load_reps_blob(
            str(path), identity="whatever", required_tags=["a"], n_records=7
        ) is None
        assert SSS.load_reps_blob(
            str(path), identity="whatever", required_tags=["a"], n_records=8
        ) is None

    def test_a_fully_matching_blob_is_returned(self, tmp_path):
        import torch

        identity = SSS.cache_identity(sae_specs=["a=/x"], **_IDENTITY_KWARGS)
        reps = {"a_mean": torch.ones(3, 2)}
        path = tmp_path / "pooled_reps.pt"
        torch.save({"n": 5, "identity": identity, "reps": reps}, path)
        out = SSS.load_reps_blob(
            str(path), identity=identity, required_tags=["a"], n_records=5
        )
        assert out is not None and torch.equal(out["a_mean"], reps["a_mean"])
