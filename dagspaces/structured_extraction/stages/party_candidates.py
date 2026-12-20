# Adopted 2026-12-20 from lfpw@a3cecf1:dagspaces/historical_norms/stages/party_candidates.py.
# d-NNNN ids are lfpw decisions (/share/ju/matt/lfpw/notebooks/decisions.jsonl).
# Candidates for pass 2 of the party passes (d-0086, d-0088): the BookNLP
# characters mentioned in a flow's chunk, each with its ID, names and
# descriptions.
#   - chunk positions: chunks hold no offsets into the cleaned text, and
#     chunk_text rebuilds them (paragraphs rejoined with "\n\n", overlap seeds,
#     strip), so chunk_spans replays chunk_text with a per-character map back
#     to the text. Every replayed chunk is checked against the flows table's
#     article_text before it is used.
#   - a character is mentioned in a chunk when one of its BookNLP mentions
#     (any of proper, common, pronoun) lies wholly inside the chunk's span.
#   - names are the character's proper mentions and descriptions its common
#     mentions, from BookNLP's .book file, case-folded, most frequent first,
#     at most CANDIDATE_ENTRIES each (d-0090.1).
#   - characters with neither a proper nor a common mention (pronoun-only
#     clusters) are not candidates (d-0090.2).
"""BookNLP character candidates for each chunk of the CI flows table."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

# Most names and descriptions listed per candidate.
CANDIDATE_ENTRIES = 5


def chunk_spans(text: str, chunk_size: int = 6000, overlap: int = 1000) -> list[tuple[str, int, int]]:
    """Replay ``fetch_gutenberg.chunk_text`` and return each chunk with its span in ``text``.

    The chunks are built by the same steps as ``chunk_text``; alongside each
    chunk a map from its characters to positions in ``text`` is kept, with
    the inserted separators (``"\\n\\n"`` and ``" "``) mapped to -1.

    Parameters
    ----------
    text : str
        The cleaned book text ``chunk_text`` was called on.
    chunk_size : int
        As ``chunk_text``.
    overlap : int
        As ``chunk_text``.

    Returns
    -------
    list of (str, int, int)
        Each chunk (equal to ``chunk_text``'s), the position in ``text`` of
        its first character, and the position after its last.

    Raises
    ------
    AssertionError
        If a mapped character differs from the character of ``text`` it maps to.
    """
    chunks: list[tuple[str, list[int]]] = []
    cur, cur_map = "", []
    seed_len = 0

    def strip(s: str, m: list[int]) -> tuple[str, list[int]]:
        lead = len(s) - len(s.lstrip())
        out = s.strip()
        return out, m[lead:lead + len(out)]

    def emit(s: str, m: list[int]) -> None:
        chunks.append(strip(s, m))

    def seed(sep: str) -> tuple[str, list[int]]:
        prev, prev_map = chunks[-1]
        if overlap and len(prev) > overlap:
            return prev[-overlap:] + sep, prev_map[-overlap:] + [-1] * len(sep)
        return "", []

    pos = 0
    bounds = [(m.start(), m.end()) for m in re.finditer(r"\n\s*\n", text)] + [(len(text), len(text))]
    for sep_start, sep_end in bounds:
        raw, raw_start = text[pos:sep_start], pos
        pos = sep_end
        para = raw.strip()
        if not para:
            continue
        p0 = raw_start + len(raw) - len(raw.lstrip())

        if len(cur) + len(para) + 2 < chunk_size:
            cur += para + "\n\n"
            cur_map += list(range(p0, p0 + len(para))) + [-1, -1]
            continue

        if len(cur) > seed_len:
            emit(cur, cur_map)
            prev, prev_map = strip(cur, cur_map)
            if overlap and len(prev) > overlap:
                cur, cur_map = prev[-overlap:] + "\n\n", prev_map[-overlap:] + [-1, -1]
            else:
                cur, cur_map = "", []
            seed_len = len(cur)

        if len(cur) + len(para) + 2 < chunk_size:
            cur += para + "\n\n"
            cur_map += list(range(p0, p0 + len(para))) + [-1, -1]
            continue

        s_pos = 0
        s_bounds = [(m.start(), m.end()) for m in re.finditer(r"(?<=[.!?])\s+", para)] + [(len(para), len(para))]
        for s_end, s_next in s_bounds:
            sentence, s0 = para[s_pos:s_end], p0 + s_pos
            s_pos = s_next
            if len(cur) + len(sentence) + 1 < chunk_size:
                cur += sentence + " "
                cur_map += list(range(s0, s0 + len(sentence))) + [-1]
                continue
            if len(cur) > seed_len:
                emit(cur, cur_map)
                cur, cur_map = seed(" ")
                seed_len = len(cur)
            while len(cur) + len(sentence) + 1 >= chunk_size:
                room = max(1, chunk_size - len(cur) - 1)
                emit(cur + sentence[:room], cur_map + list(range(s0, s0 + len(sentence[:room]))))
                sentence, s0 = sentence[room:], s0 + room
                cur, cur_map = seed(" ")
                seed_len = len(cur)
            cur += sentence + " "
            cur_map += list(range(s0, s0 + len(sentence))) + [-1]

    if cur.strip() and len(cur) > seed_len:
        emit(cur, cur_map)

    out = []
    for chunk, m in chunks:
        mapped = [(c, i) for c, i in zip(chunk, m) if i >= 0]
        assert all(text[i] == c for c, i in mapped), "chunk_spans map disagrees with the text"
        out.append((chunk, mapped[0][1], mapped[-1][1] + 1))
    return out


def _top_forms(mentions: Iterable[dict[str, Any]]) -> list[str]:
    """Case-fold BookNLP mention forms, sum their counts, and return the most frequent."""
    counts: dict[str, int] = {}
    for m in mentions:
        form = " ".join(str(m["n"]).split()).lower()
        counts[form] = counts.get(form, 0) + int(m["c"])
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [form for form, _ in ranked[:CANDIDATE_ENTRIES]]


def load_book_characters(book_dir: Path, text_id: str) -> tuple[dict[int, dict[str, Any]], pd.DataFrame]:
    """Read one book's BookNLP characters and their mention spans.

    Parameters
    ----------
    book_dir : Path
        ``<booknlp run>/books/<id>``.
    text_id : str
        The book's gutenberg_id.

    Returns
    -------
    characters : dict
        Character ID to ``{"names": [...], "descriptions": [...]}`` for every
        character of the ``.book`` file with a proper or common mention.
    mentions : pd.DataFrame
        ``COREF``, ``start``, ``end``: character positions in the cleaned text
        of each mention of those characters.
    """
    with open(book_dir / f"{text_id}.book", encoding="utf-8") as f:
        book = json.load(f)
    characters = {}
    for c in book["characters"]:
        names = _top_forms(c["mentions"]["proper"])
        descriptions = _top_forms(c["mentions"]["common"])
        if names or descriptions:
            characters[int(c["id"])] = {"names": names, "descriptions": descriptions}
    read = {"sep": "\t", "quoting": 3, "keep_default_na": False}
    tokens = pd.read_csv(book_dir / f"{text_id}.tokens", usecols=["byte_onset", "byte_offset"], **read)
    entities = pd.read_csv(book_dir / f"{text_id}.entities", usecols=["COREF", "start_token", "end_token"], **read)
    entities = entities[entities["COREF"].isin(characters)]
    mentions = pd.DataFrame({
        "COREF": entities["COREF"].to_numpy(),
        "start": tokens["byte_onset"].to_numpy()[entities["start_token"].to_numpy()],
        "end": tokens["byte_offset"].to_numpy()[entities["end_token"].to_numpy()],
    })
    return characters, mentions


def book_chunk_candidates(text: str, chunks: pd.DataFrame, book_dir: Path, text_id: str,
                          chunk_size: int, overlap: int) -> tuple[pd.DataFrame, dict[int, dict[str, Any]]]:
    """Return the candidate character IDs of each chunk of one book.

    Parameters
    ----------
    text : str
        The cleaned text BookNLP read (``<booknlp run>/texts/<id>.txt``).
    chunks : pd.DataFrame
        ``chunk_id`` and ``article_text`` of this book's chunks in the flows table.
    book_dir, text_id
        As ``load_book_characters``.
    chunk_size, overlap : int
        The chunking parameters of the run that cut the chunks.

    Returns
    -------
    candidates : pd.DataFrame
        ``chunk_id``, ``chunk_start``, ``chunk_end``, ``party_candidate_ids``
        (sorted list of int).
    characters : dict
        As ``load_book_characters``.

    Raises
    ------
    ValueError
        If a chunk of ``chunks`` differs from the replayed chunk of the same id.
    """
    spans = chunk_spans(text, chunk_size=chunk_size, overlap=overlap)
    characters, mentions = load_book_characters(book_dir, text_id)
    rows = []
    for chunk_id, article_text in chunks[["chunk_id", "article_text"]].itertuples(index=False):
        chunk_id = int(chunk_id)
        if chunk_id >= len(spans) or spans[chunk_id][0] != article_text:
            raise ValueError(f"[party_candidates] book '{text_id}' chunk {chunk_id}: the replayed chunk "
                             f"differs from article_text; the BookNLP text is not the chunked text")
        _, start, end = spans[chunk_id]
        inside = mentions[(mentions["start"] >= start) & (mentions["end"] <= end)]
        rows.append({"chunk_id": chunk_id, "chunk_start": start, "chunk_end": end,
                     "party_candidate_ids": sorted({int(i) for i in inside["COREF"]})})
    return pd.DataFrame(rows), characters


def format_candidates(candidate_ids: list[int], characters: dict[int, dict[str, Any]]) -> str:
    """Render the ``{{candidates}}`` slot of the pass-2 prompt.

    Parameters
    ----------
    candidate_ids : list of int
        The flow's candidates, in ID order.
    characters : dict
        As ``load_book_characters``.

    Returns
    -------
    str
        One line per candidate: ID, names, descriptions; ``(none)`` for an
        empty list, and for no candidates at all.
    """
    if not candidate_ids:
        return "(none)"

    def show(forms: list[str]) -> str:
        return ", ".join(f'"{f}"' for f in forms) if forms else "(none)"

    return "\n".join(f"- ID {i}: names: {show(characters[i]['names'])}; "
                     f"descriptions: {show(characters[i]['descriptions'])}"
                     for i in candidate_ids)
