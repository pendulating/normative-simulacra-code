"""Tests for the activation-cache window planner.

The invariant these guard: **every cached position must keep a valid character
span back into its chunk.** That table is the only link from a firing SAE
feature to a labelled span, so a silent misalignment here would corrupt every
number in stage 7 without failing anything.

No GPU and no model are needed — the planner is deliberately split out from the
forward pass for exactly that reason.
"""

from __future__ import annotations

import pytest

from research.dagspaces.sae_ontology.stages.activation_cache import (
    TokenWindow,
    _token_index_rows,
    plan_windows,
)


class FakeEncoding(dict):
    pass


class FakeTokenizer:
    """A whitespace tokenizer that reports real character offsets."""

    is_fast = True

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids, offsets = [], []
        pos = 0
        for word in text.split(" "):
            if word:
                ids.append(len(word))
                offsets.append((pos, pos + len(word)))
            pos += len(word) + 1
        out = FakeEncoding(input_ids=ids)
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


@pytest.fixture
def tokenizer():
    return FakeTokenizer()


def _text(n_words: int) -> str:
    return " ".join(f"w{i:04d}" for i in range(n_words))


class TestPlanWindows:
    def test_cuts_whole_windows_only(self, tokenizer):
        windows, counters = plan_windows(
            tokenizer, [_text(25)], ["9:0"], context_size=10
        )
        assert len(windows) == 2
        assert all(len(w.input_ids) == 10 for w in windows)
        assert counters["tokens_kept"] == 20
        assert counters["tokens_dropped_partial"] == 5

    def test_offsets_stay_aligned_with_the_tokens(self, tokenizer):
        text = _text(20)
        windows, _ = plan_windows(tokenizer, [text], ["9:0"], context_size=10)
        second = windows[1]
        assert len(second.offsets) == len(second.input_ids) == 10
        # Window 1 must start at the 11th word, not the 1st.
        start, end = second.offsets[0]
        assert text[start:end] == "w0010"

    def test_a_short_chunk_is_dropped_and_counted(self, tokenizer):
        windows, counters = plan_windows(
            tokenizer, [_text(3)], ["9:0"], context_size=10
        )
        assert windows == []
        assert counters["chunks_too_short"] == 1
        assert counters["tokens_dropped_partial"] == 3

    def test_chunk_keys_ride_along(self, tokenizer):
        windows, _ = plan_windows(
            tokenizer, [_text(20), _text(20)], ["11:0", "11:1"], context_size=10
        )
        assert [w.chunk_key for w in windows] == ["11:0", "11:0", "11:1", "11:1"]

    def test_max_tokens_stops_the_plan(self, tokenizer):
        windows, counters = plan_windows(
            tokenizer,
            [_text(20)] * 10,
            [f"9:{i}" for i in range(10)],
            context_size=10,
            max_tokens=40,
        )
        assert counters["tokens_kept"] == 40
        assert len(windows) == 4

    def test_padding_is_refused_rather_than_guessed(self, tokenizer):
        # Padding would put meaningless positions into the SAE's training
        # distribution, so the planner refuses instead of silently doing it.
        with pytest.raises(NotImplementedError):
            plan_windows(
                tokenizer, [_text(25)], ["9:0"], context_size=10, drop_partial=False
            )

    def test_zero_context_size_is_an_error(self, tokenizer):
        with pytest.raises(ValueError):
            plan_windows(tokenizer, [_text(10)], ["9:0"], context_size=0)

    def test_blank_chunks_are_counted_not_crashed(self, tokenizer):
        windows, counters = plan_windows(
            tokenizer, ["", None, _text(10)], ["9:0", "9:1", "9:2"], context_size=10
        )
        assert len(windows) == 1
        assert counters["chunks_too_short"] == 2


class TestTokenIndex:
    def test_row_index_is_global_across_windows(self):
        windows = [
            TokenWindow("11:0", [1, 2], [(0, 1), (2, 3)]),
            TokenWindow("11:1", [3, 4], [(0, 1), (2, 3)]),
        ]
        rows = _token_index_rows(windows)
        assert [r["row"] for r in rows] == [0, 0, 1, 1]
        assert [r["pos"] for r in rows] == [0, 1, 0, 1]
        assert [r["chunk_key"] for r in rows] == ["11:0", "11:0", "11:1", "11:1"]

    def test_empty_spans_are_skipped(self):
        # A fast tokenizer emits (0, 0) for tokens with no source text. Those
        # can never carry a label, so they must not enter the join table.
        windows = [TokenWindow("11:0", [1, 2, 3], [(0, 0), (0, 4), (0, 0)])]
        rows = _token_index_rows(windows)
        assert len(rows) == 1
        assert rows[0]["pos"] == 1

    def test_spans_round_trip_against_the_source_text(self):
        tokenizer = FakeTokenizer()
        text = _text(20)
        windows, _ = plan_windows(tokenizer, [text], ["9:0"], context_size=10)
        for row in _token_index_rows(windows):
            span = text[row["char_start"] : row["char_end"]]
            assert span.startswith("w")
            assert " " not in span


class FakeTower:
    def __init__(self, n):
        self.layers = list(range(n))


class FakeModel:
    """Just enough of the wrapper for get_submodule("model.language_model")."""

    def __init__(self, n_layers=48):
        self._tower = FakeTower(n_layers)

    def get_submodule(self, path):
        from research.dagspaces.sae_ontology.stages.activation_cache import TEXT_TOWER_PATH

        if path != TEXT_TOWER_PATH:
            raise AttributeError(path)
        return self._tower


class TestTruncateToHookedLayer:
    """Truncation must be free: no block above the hook can affect the cache.

    Verified against the real 12B on 2026-08-16 — hooking layer 25 with 48
    blocks and with 26 gave bitwise identical activations (max abs diff 0.0).
    These tests hold the bookkeeping that made that true.
    """

    def test_keeps_the_hooked_layer_and_everything_below(self):
        from research.dagspaces.sae_ontology.stages.activation_cache import (
            truncate_to_hooked_layer,
        )

        model = FakeModel(48)
        tower, kept = truncate_to_hooked_layer(model, 25)
        assert kept == 26  # blocks 0..25 inclusive
        assert tower.layers == list(range(26))

    def test_the_hooked_layer_is_never_cut_off(self):
        # An off-by-one here would silently cache the wrong layer.
        from research.dagspaces.sae_ontology.stages.activation_cache import (
            truncate_to_hooked_layer,
        )

        for layer in (0, 1, 25, 46):
            tower, kept = truncate_to_hooked_layer(FakeModel(48), layer)
            assert kept == layer + 1
            assert tower.layers[-1] == layer

    def test_a_hook_past_the_last_block_is_an_error(self):
        from research.dagspaces.sae_ontology.stages.activation_cache import (
            truncate_to_hooked_layer,
        )

        with pytest.raises(ValueError, match="does not exist"):
            truncate_to_hooked_layer(FakeModel(48), 48)

    def test_the_deepest_hook_wins_when_several_layers_are_cached(self):
        from research.dagspaces.sae_ontology.stages.activation_cache import (
            truncate_to_hooked_layer,
        )

        tower, kept = truncate_to_hooked_layer(FakeModel(48), max([13, 25, 33]))
        assert kept == 34
