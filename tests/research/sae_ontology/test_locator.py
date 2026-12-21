"""Tests for the snippet locator.

The invariant these guard: **every span the locator returns must index the RAW
chunk text**, because stage 7 joins those offsets against character offsets that
the tokenizer produced from the raw text. A span that is correct in canonical
space but off by the collapsed whitespace would silently mislabel tokens, and
nothing downstream would notice.

Probe P4 (2026-08-16, full top100 corpus) is the reason the fuzzy path exists:
exact substring match reaches only ~6% of norm snippets and ~11% of flow
snippets, because the extractor reflows whitespace.
"""

from __future__ import annotations

import pytest

from research.dagspaces.sae_ontology.locator import (
    LocateStats,
    canonicalise,
    locate,
    locate_prepared,
    prepare_chunk,
)


class TestCanonicalise:
    def test_offset_map_points_back_at_raw_indices(self):
        raw = "the  cat\n\nsat"
        canon, offsets = canonicalise(raw)
        assert canon == "the cat sat"
        assert len(offsets) == len(canon)
        # Every canonical character maps to a raw index holding either the same
        # character or the whitespace run it replaced.
        for i, ch in enumerate(canon):
            if ch != " ":
                assert raw[offsets[i]] == ch

    def test_folds_curly_quotes_and_dashes(self):
        canon, _ = canonicalise("“don’t” — he said")
        assert canon == '"don\'t" - he said'

    def test_collapses_whitespace_and_strips_edges(self):
        canon, _ = canonicalise("   a \t\n b   ")
        assert canon == "a b"

    def test_nfkc_expansion_keeps_the_map_aligned(self):
        # The ellipsis expands to three characters, so a 1:1 map would break.
        canon, offsets = canonicalise("a…b")
        assert canon == "a...b"
        assert len(offsets) == len(canon)
        assert offsets == [0, 1, 1, 1, 2]

    def test_empty_input(self):
        assert canonicalise("") == ("", [])
        assert canonicalise("   ") == ("", [])


class TestLocateExact:
    def test_verbatim_substring(self):
        chunk = "She told him the secret at once."
        hit = locate(chunk, "told him the secret")
        assert hit is not None
        assert hit.method == "exact"
        assert hit.coverage == 1.0
        assert chunk[hit.start : hit.end] == "told him the secret"


class TestLocateCanonical:
    def test_reflowed_whitespace_still_locates_into_raw_offsets(self):
        # This is the top100 failure mode: the extractor joined a line break.
        chunk = "She told him\nthe secret   at once."
        hit = locate(chunk, "told him the secret at once")
        assert hit is not None
        assert hit.method == "canonical"
        # The span must cover the RAW text, newline and double spaces included.
        assert chunk[hit.start : hit.end] == "told him\nthe secret   at once"

    def test_curly_quote_difference_still_locates(self):
        chunk = "He said, “I shall not tell.”"
        hit = locate(chunk, 'He said, "I shall not tell."')
        assert hit is not None
        assert hit.method == "canonical"
        assert hit.start == 0
        assert hit.end == len(chunk)


class TestLocateFuzzy:
    def test_small_edit_is_recovered(self):
        chunk = (
            "Mr. Bennet was so odd a mixture of quick parts, sarcastic humour, "
            "reserve, and caprice, that the experience of three-and-twenty years "
            "had been insufficient to make his wife understand his character."
        )
        # One word changed — the shape of the residual misses P4 measured.
        snippet = (
            "Mr. Bennet was so odd a mixture of quick parts, sarcastic wit, "
            "reserve, and caprice, that the experience of three-and-twenty years"
        )
        hit = locate(chunk, snippet)
        assert hit is not None
        assert hit.method == "fuzzy"
        assert hit.coverage >= 0.90
        located = chunk[hit.start : hit.end]
        assert located.startswith("Mr. Bennet was so odd")
        assert located.endswith("three-and-twenty years")

    def test_coverage_floor_rejects_a_paraphrase(self):
        chunk = "She told him the secret at once, and regretted it after."
        hit = locate(chunk, "A completely different sentence about horses and hay.")
        assert hit is None

    def test_floor_is_configurable(self):
        chunk = "alpha beta gamma delta epsilon zeta eta theta"
        snippet = "alpha beta gamma XXXX YYYY ZZZZ eta theta"
        assert locate(chunk, snippet, coverage_floor=0.99) is None
        assert locate(chunk, snippet, coverage_floor=0.40) is not None


class TestLocateRejects:
    @pytest.mark.parametrize(
        "chunk,snippet",
        [("", "something"), ("something", ""), ("something", "   ")],
    )
    def test_empty_inputs_return_none(self, chunk, snippet):
        assert locate(chunk, snippet) is None


class TestPreparedChunk:
    def test_prepared_matches_the_one_shot_path(self):
        chunk = "She told him\nthe secret   at once."
        snippet = "told him the secret at once"
        prepared = prepare_chunk(chunk)
        assert locate_prepared(prepared, snippet) == locate(chunk, snippet)

    def test_one_prepared_chunk_serves_many_snippets(self):
        chunk = "Alpha one two.  Beta three four.\nGamma five six."
        prepared = prepare_chunk(chunk)
        for snippet in ("Alpha one two.", "Beta three four.", "Gamma five six."):
            hit = locate_prepared(prepared, snippet)
            assert hit is not None, snippet
            assert chunk[hit.start : hit.end].strip() == snippet


class TestLocateStats:
    def test_counts_every_outcome_including_misses(self):
        stats = LocateStats()
        stats.record(locate("She told him the secret.", "told him the secret"))
        stats.record(locate("She told him\nthe secret.", "told him the secret"))
        stats.record(locate("She told him the secret.", "unrelated text entirely"))

        assert stats.exact == 1
        assert stats.canonical == 1
        assert stats.missed == 1
        assert stats.total == 3
        assert stats.located == 2
        assert stats.as_dict()["locate_rate"] == pytest.approx(2 / 3)

    def test_a_miss_is_never_invisible(self):
        # The whole point of the counter: a dropped snippet must show up.
        stats = LocateStats()
        for _ in range(5):
            stats.record(None)
        assert stats.as_dict()["missed"] == 5
        assert stats.as_dict()["locate_rate"] == 0.0
