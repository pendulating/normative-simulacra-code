"""Tests for the label-family clustering that gates phase C.

The invariant these guard: **clustering must fire on sparse families and stay
away from dense ones.** Measured on the full top100 corpus:

    family    labels    mentions/label   verdict
    L2        53,381         1.00        must cluster
    L3:attr   70,605         1.28        must cluster
    L3:tp        123       732.44        must NOT cluster

``L3:tp`` is a fixed extraction vocabulary. Clustering it would destroy
resolution for no gain, and a rule that only looked at the level name rather
than at measured density would do exactly that.

No GPU is needed: the embedding call is isolated in the stage, and every
function here takes vectors as an argument.
"""

from __future__ import annotations

import numpy as np
import pytest

from research.dagspaces.sae_ontology.clustering import (
    build_cluster_map,
    cluster_quality,
    label_family,
    plan_family,
    spherical_kmeans,
)


class TestLabelFamily:
    @pytest.mark.parametrize(
        "label_id,family",
        [
            ("L2:a_gentleman_disclose_a_confidence", "L2"),
            ("L3:attr:location_and_movements", "L3:attr"),
            ("L3:tp:discretion", "L3:tp"),
            ("L1:social_etiquette", "L1"),
        ],
    )
    def test_family_is_everything_before_the_final_slug(self, label_id, family):
        assert label_family(label_id) == family

    def test_the_two_l3_slots_are_separate_families(self):
        # This split is the whole reason clustering is per family, not per
        # level: one L3 slot is dense and one is pathological.
        assert label_family("L3:attr:x") != label_family("L3:tp:x")


class TestPlanFamily:
    def test_a_sparse_family_is_clustered(self):
        counts = {f"L2:n{i}": 1 for i in range(1000)}
        plan = plan_family("L2", counts, target_mentions_per_label=5.0)
        assert plan.should_cluster
        assert plan.k == 200  # floor(1000 mentions / 5)

    def test_a_dense_family_is_left_alone(self):
        # The L3:tp shape: few labels, very many mentions each.
        counts = {f"L3:tp:p{i}": 700 for i in range(123)}
        plan = plan_family("L3:tp", counts, target_mentions_per_label=5.0)
        assert not plan.should_cluster
        assert plan.action == "skip_dense"

    def test_a_tiny_family_is_left_alone(self):
        counts = {f"L1:c{i}": 1 for i in range(10)}
        plan = plan_family("L1", counts, target_mentions_per_label=5.0, min_labels=50)
        assert plan.action == "skip_small"

    def test_the_result_reaches_the_target_not_just_approaches_it(self):
        # The bug the phase-B smoke run exposed. `ceil` guarantees
        # n/k <= target, so the family lands just UNDER the gate: 3,996 L2
        # mentions at target 5 gave k=800 and 4.995 mentions/label, and the
        # stage printed LOW. `floor` gives k=799 and 5.001.
        counts = {f"L2:n{i}": 1 for i in range(3996)}
        plan = plan_family("L2", counts, target_mentions_per_label=5.0)
        assert plan.k == 799
        assert plan.n_mentions / plan.k >= 5.0

    @pytest.mark.parametrize("n_mentions", [999, 1000, 1001, 4997, 4999])
    def test_the_target_is_met_for_any_corpus_size(self, n_mentions):
        # The gate must hold whatever the mention count, not only when it
        # divides evenly by the target.
        counts = {f"L2:n{i}": 1 for i in range(n_mentions)}
        plan = plan_family("L2", counts, target_mentions_per_label=5.0)
        assert plan.n_mentions / plan.k >= 5.0

    def test_a_marginal_but_real_gain_is_taken(self):
        # 400 mentions over 100 labels at target 4.5. The target is the
        # contract, so a small gain is still a gain.
        counts = {f"L2:n{i}": 4 for i in range(100)}
        plan = plan_family("L2", counts, target_mentions_per_label=4.5, min_labels=10)
        assert plan.should_cluster
        assert plan.k == 88
        assert plan.n_mentions / plan.k >= 4.5

    def test_k_stays_below_the_label_count_so_no_guard_is_needed(self):
        # The reason skip_no_gain does not exist: with floor, a family that is
        # under target always yields k < n_labels.
        for n_labels, per in ((100, 4.99), (7000, 1.0), (53381, 1.0)):
            counts = {f"L2:n{i}": per for i in range(n_labels)}
            plan = plan_family("L2", counts, target_mentions_per_label=5.0)
            assert plan.should_cluster
            assert plan.k < n_labels

    def test_k_targets_the_requested_density(self):
        counts = {f"L2:n{i}": 1 for i in range(53381)}
        plan = plan_family("L2", counts, target_mentions_per_label=5.0)
        # The real corpus figure: 53,381 singleton norm types.
        assert plan.k == 10676  # floor(53381 / 5)

    def test_plan_is_serialisable_for_the_stats_file(self):
        counts = {f"L2:n{i}": 1 for i in range(1000)}
        d = plan_family("L2", counts, target_mentions_per_label=5.0).as_dict()
        assert d["action"] == "cluster"
        assert set(d) >= {"family", "n_labels", "n_mentions", "k", "reason"}


def _three_blobs(seed: int = 0) -> np.ndarray:
    """Three well-separated directions, ten vectors each."""
    rng = np.random.default_rng(seed)
    centres = np.eye(3)[:, :3] * 10.0
    rows = [c + rng.normal(0, 0.05, size=3) for c in centres for _ in range(10)]
    return np.array(rows, dtype=np.float64)


class TestSphericalKMeans:
    def test_recovers_separated_groups(self):
        vectors = _three_blobs()
        assignments = spherical_kmeans(vectors, 3, seed=0)
        # Each block of ten must land in one cluster.
        for block in range(3):
            block_labels = set(assignments[block * 10 : (block + 1) * 10].tolist())
            assert len(block_labels) == 1

    def test_is_deterministic_for_a_fixed_seed(self):
        vectors = _three_blobs()
        a = spherical_kmeans(vectors, 3, seed=7)
        b = spherical_kmeans(vectors, 3, seed=7)
        assert (a == b).all()

    def test_unnormalised_input_is_normalised_not_trusted(self):
        # Same directions, wildly different magnitudes. Cosine clustering must
        # ignore the magnitudes; a caller who forgets to normalise must not get
        # a silently wrong answer.
        vectors = _three_blobs()
        scaled = vectors * np.linspace(1, 100, len(vectors))[:, None]
        assert (
            spherical_kmeans(vectors, 3, seed=0).tolist()
            == spherical_kmeans(scaled, 3, seed=0).tolist()
        )

    def test_k_of_one_puts_everything_together(self):
        assert set(spherical_kmeans(_three_blobs(), 1).tolist()) == {0}

    @pytest.mark.parametrize("k", [0, -1])
    def test_non_positive_k_is_an_error(self, k):
        with pytest.raises(ValueError):
            spherical_kmeans(_three_blobs(), k)

    def test_k_above_the_row_count_is_an_error(self):
        with pytest.raises(ValueError, match="exceeds"):
            spherical_kmeans(_three_blobs(), 999)

    def test_zero_vectors_do_not_divide_by_zero(self):
        vectors = np.zeros((6, 3))
        vectors[:3, 0] = 1.0
        assignments = spherical_kmeans(vectors, 2, seed=0)
        assert len(assignments) == 6


class TestBuildClusterMap:
    def test_every_old_label_maps_somewhere(self):
        ids = ["L2:a", "L2:b", "L2:c"]
        mapping, _ = build_cluster_map("L2", ids, [0, 0, 1], {i: 1 for i in ids})
        assert set(mapping) == set(ids)
        assert mapping["L2:a"] == mapping["L2:b"] != mapping["L2:c"]

    def test_the_new_name_comes_from_the_commonest_member(self):
        ids = ["L2:rare", "L2:common"]
        counts = {"L2:rare": 1, "L2:common": 40}
        _, names = build_cluster_map("L2", ids, [0, 0], counts)
        assert list(names.values()) == ["L2:common"]

    def test_ties_break_deterministically_not_on_row_order(self):
        counts = {"L2:a": 5, "L2:b": 5}
        _, forward = build_cluster_map("L2", ["L2:a", "L2:b"], [0, 0], counts)
        _, reverse = build_cluster_map("L2", ["L2:b", "L2:a"], [0, 0], counts)
        assert forward == reverse

    def test_new_ids_carry_the_family_prefix(self):
        mapping, _ = build_cluster_map(
            "L3:attr", ["L3:attr:x"], [0], {"L3:attr:x": 1}
        )
        assert mapping["L3:attr:x"].startswith("L3:attr:c")


class TestClusterQuality:
    def test_tight_clusters_score_near_one(self):
        vectors = _three_blobs()
        q = cluster_quality(vectors, spherical_kmeans(vectors, 3, seed=0))
        assert q["mean_intra_cosine"] > 0.99
        assert q["n_clusters"] == 3

    def test_merging_unrelated_directions_lowers_the_score(self):
        # The failure this metric exists to expose: k pushed so far that
        # unrelated norms get merged just to hit the density target.
        vectors = _three_blobs()
        tight = cluster_quality(vectors, spherical_kmeans(vectors, 3, seed=0))
        forced = cluster_quality(vectors, np.zeros(len(vectors), dtype=int))
        assert forced["mean_intra_cosine"] < tight["mean_intra_cosine"]

    def test_reports_the_size_distribution(self):
        q = cluster_quality(np.eye(4), [0, 0, 0, 1])
        assert q["max_cluster"] == 3
        assert q["singleton_clusters"] == 1

    def test_empty_input_is_not_an_error(self):
        assert cluster_quality(np.zeros((0, 3)), [])["mean_intra_cosine"] == 0.0
