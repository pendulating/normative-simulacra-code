"""The chunk key. One definition, used by every stage that joins on a chunk.

⚠️ **``chunk_id`` is NOT unique across the corpus.** It restarts at 0 for each
book. Measured on the top100 norms parquet (2026-08-16): 53,494 rows hold only
705 distinct ``chunk_id`` values, 661 of which appear in more than one book, and
one of which appears in all 100. The composite ``(gutenberg_id, chunk_id)`` gives
15,665 groups, and every one of those maps to exactly one ``article_text``.

This matters twice, and both are silent failures:

1. ``ontology_build`` groups rows by chunk so it folds each chunk once. Grouping
   by ``chunk_id`` alone mixes books together, and every snippet then gets
   matched against the wrong book's text. A smoke run on 2026-08-16 measured the
   damage: the locate rate fell from ~100% to 19.7%, with no error raised.
2. ``token_index`` and ``label_spans`` join on the chunk. A non-unique key there
   would attach a labelled span to a different book's tokens, and stage 7 would
   report confident nonsense.

So no stage may join on the bare ``chunk_id``. Use `chunk_key_series`.
"""

from __future__ import annotations

import pandas as pd

__all__ = ["CHUNK_KEY_COLUMNS", "chunk_key", "chunk_key_series"]

CHUNK_KEY_COLUMNS = ("gutenberg_id", "chunk_id")


def chunk_key(gutenberg_id: object, chunk_id: object) -> str:
    """The composite key for one chunk."""
    return f"{gutenberg_id}:{chunk_id}"


def chunk_key_series(df: pd.DataFrame) -> pd.Series:
    """Build the composite chunk key for a whole frame.

    Raises when either column is absent, rather than falling back to
    ``chunk_id``. A fallback here would reintroduce exactly the silent
    mis-join this module exists to stop.
    """
    missing = [c for c in CHUNK_KEY_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(
            f"Cannot build a chunk key: missing {missing}. chunk_id alone is "
            "NOT unique — it restarts per book. See research/dagspaces/sae_ontology/keys.py."
        )
    return (
        df[CHUNK_KEY_COLUMNS[0]].astype(str)
        + ":"
        + df[CHUNK_KEY_COLUMNS[1]].astype(str)
    )
