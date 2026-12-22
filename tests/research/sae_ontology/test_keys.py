"""Regression tests for the chunk key.

These exist because of a bug the 2026-08-16 smoke run caught. `ontology_build`
grouped rows by ``chunk_id`` so it could fold each chunk once. But ``chunk_id``
restarts at 0 for every book: the top100 norms parquet holds 53,494 rows under
only 705 distinct ``chunk_id`` values, 661 of which appear in more than one
book, and one of which appears in all 100.

So the group held rows from many books, the first book's text was folded, and
every other book's snippet was matched against the wrong text. **The locate rate
fell from ~100% to 19.7% and nothing raised.** That is the failure mode these
tests lock out.
"""

from __future__ import annotations

import pandas as pd
import pytest

from research.dagspaces.sae_ontology.keys import (
    CHUNK_KEY_COLUMNS,
    chunk_key,
    chunk_key_series,
)


class TestChunkKey:
    def test_key_combines_book_and_chunk(self):
        assert chunk_key(84, 0) == "84:0"

    def test_same_chunk_id_in_two_books_gives_two_keys(self):
        # The exact collision that caused the bug.
        assert chunk_key(84, 0) != chunk_key(1342, 0)

    def test_series_matches_the_scalar_form(self):
        df = pd.DataFrame({"gutenberg_id": [84, 1342], "chunk_id": [0, 0]})
        assert list(chunk_key_series(df)) == ["84:0", "1342:0"]

    def test_series_separates_books_that_share_chunk_ids(self):
        df = pd.DataFrame(
            {
                "gutenberg_id": [84, 84, 1342, 1342],
                "chunk_id": [0, 1, 0, 1],
                "article_text": ["a", "b", "c", "d"],
            }
        )
        keys = chunk_key_series(df)
        assert keys.nunique() == 4
        # One key must map to exactly one text — the property the join needs.
        assert df.assign(k=keys).groupby("k")["article_text"].nunique().max() == 1

    def test_chunk_id_alone_would_collide(self):
        # Kept as a contrast so the reason for the composite key stays visible.
        df = pd.DataFrame(
            {
                "gutenberg_id": [84, 1342],
                "chunk_id": [0, 0],
                "article_text": ["frankenstein text", "pride and prejudice text"],
            }
        )
        assert df["chunk_id"].nunique() == 1  # the trap
        assert chunk_key_series(df).nunique() == 2  # the fix

    @pytest.mark.parametrize("drop", CHUNK_KEY_COLUMNS)
    def test_a_missing_column_raises_rather_than_falling_back(self, drop):
        # A fallback to chunk_id here would silently restore the bug, so the
        # only acceptable behaviour is to fail.
        df = pd.DataFrame({c: [1] for c in CHUNK_KEY_COLUMNS}).drop(columns=[drop])
        with pytest.raises(KeyError, match="NOT unique"):
            chunk_key_series(df)

    def test_mixed_column_dtypes_still_key_consistently(self):
        df = pd.DataFrame({"gutenberg_id": ["84", 84], "chunk_id": [0, "0"]})
        assert list(chunk_key_series(df)) == ["84:0", "84:0"]
