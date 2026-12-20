"""Tests for the L1-L3 ontology ladder.

The invariant these guard: **each level must be coarser than the one below it.**
Probe P5 (2026-08-16, top100) measured why that is not free — `ci_context` holds
14,704 unique strings, more than there are norms, so a raw context level would
be *finer* than the norm level and H1 would have no meaning. The atom split is
what makes the ladder a ladder.
"""

from __future__ import annotations

import pytest

from research.dagspaces.sae_ontology.ontology import (
    OTHER,
    Ontology,
    atomise,
    build_context_vocabulary,
    flow_slot_labels,
    norm_type_label,
)


class TestAtomise:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("social etiquette", ["social etiquette"]),
            ("Social Etiquette", ["social etiquette"]),
            ("family/social etiquette", ["family", "social etiquette"]),
            ("family / social etiquette", ["family", "social etiquette"]),
            ("family and social etiquette", ["family", "social etiquette"]),
            ("legal; governance", ["legal", "governance"]),
            ("class/status", ["class", "status"]),
        ],
    )
    def test_splits_the_collisions_p5_measured(self, raw, expected):
        assert atomise(raw) == expected

    @pytest.mark.parametrize("raw", [None, "", "   ", "nan", "None"])
    def test_blank_values_yield_nothing(self, raw):
        assert atomise(raw) == []

    def test_trims_stray_punctuation(self):
        assert atomise(" -family. ") == ["family"]


class TestContextVocabulary:
    def test_takes_the_head_to_the_coverage_target(self):
        values = ["family"] * 80 + ["legal"] * 15 + ["rare one"] * 3 + ["rare two"] * 2
        vocab, counts, achieved = build_context_vocabulary(values, coverage=0.90)
        assert vocab[:2] == ["family", "legal"]
        assert achieved >= 0.90
        assert counts["family"] == 80

    def test_max_size_caps_the_vocabulary_and_reports_lower_coverage(self):
        values = [f"ctx {i}" for i in range(100)]
        vocab, _, achieved = build_context_vocabulary(
            values, coverage=0.99, max_size=10
        )
        assert len(vocab) == 10
        assert achieved < 0.99

    def test_empty_corpus_is_not_an_error(self):
        assert build_context_vocabulary([]) == ([], {}, 0.0)

    def test_the_ladder_narrows_the_context_level(self):
        # The P5 finding in miniature: many raw strings, few atoms.
        raw = [
            "social etiquette",
            "Social etiquette",
            "family/social etiquette",
            "family / social etiquette",
            "social etiquette/gossip",
        ]
        assert len({r.lower() for r in raw}) == 4
        vocab, _, _ = build_context_vocabulary(raw, coverage=1.0)
        assert "social etiquette" in vocab
        assert len(vocab) < len(raw)


class TestNormAndFlowLabels:
    def test_norm_type_keys_on_the_full_tuple(self):
        row = {
            "raz_norm_subject": "a gentleman",
            "raz_norm_act": "disclose a confidence",
            "raz_condition_of_application": "in company",
            "raz_normative_force": "prohibited",
        }
        label_id, name = norm_type_label(row)
        assert label_id.startswith("L2:")
        assert "gentleman" in name

    def test_force_is_part_of_the_key(self):
        base = {
            "raz_norm_subject": "a gentleman",
            "raz_norm_act": "disclose a confidence",
            "raz_condition_of_application": "in company",
        }
        prohibited = norm_type_label({**base, "raz_normative_force": "prohibited"})
        permitted = norm_type_label({**base, "raz_normative_force": "permitted"})
        assert prohibited[0] != permitted[0]

    def test_empty_norm_row_yields_no_label(self):
        assert norm_type_label({}) == ("", "")

    def test_flow_yields_one_label_per_filled_slot(self):
        labels = flow_slot_labels(
            {
                "ci_information_type": "a private engagement",
                "ci_transmission_principle": "confidentiality",
            }
        )
        assert len(labels) == 2
        assert {lid.split(":")[1] for lid, _ in labels} == {"attr", "tp"}

    def test_flow_skips_empty_slots(self):
        labels = flow_slot_labels({"ci_information_type": "a rumour"})
        assert len(labels) == 1


class TestOntologyTree:
    def test_parents_resolve_to_the_modal_vote(self):
        from collections import Counter

        onto = Ontology()
        onto.add("L1:social_etiquette", "L1", "social etiquette")
        onto.add("L2:disclose", "L2", "disclose", parent_id="L1:social_etiquette")
        onto.add("L1:family", "L1", "family")

        onto.resolve_parents(
            {"L2:disclose": Counter({"L1:social_etiquette": 9, "L1:family": 1})}
        )
        assert onto.labels["L2:disclose"][2] == "L1:social_etiquette"
        assert onto.stats["parent_modal_agreement"] == pytest.approx(0.9)

    def test_level_sizes_count_distinct_labels(self):
        onto = Ontology()
        onto.add("L1:social", "L1", "social")
        onto.add("L1:social", "L1", "social")  # a second mention, not a second label
        onto.add("L1:gossip", "L1", "gossip")
        assert onto.level_sizes() == {"L1": 2, "L2": 0, "L3": 0}

    def test_rows_carry_mention_counts(self):
        onto = Ontology()
        for _ in range(3):
            onto.add("L1:social", "L1", "social")
        rows = {r["label_id"]: r for r in onto.to_rows()}
        assert rows["L1:social"]["n_mentions"] == 3

    def test_empty_label_id_is_ignored(self):
        onto = Ontology()
        onto.add("", "L2", "")
        assert onto.level_sizes()["L2"] == 0
