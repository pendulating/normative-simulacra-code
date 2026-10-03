"""Locate an extractor snippet inside its source chunk.

Probe P4 (2026-08-16, full top100 corpus) measured why this module exists:

    locator                                    norms      flows
    exact substring                             ~6%       ~11%
    canonical (NFKC + quotes + dashes + ws)    81.5%      67.1%
    + fuzzy fallback                           ~100%      ~100%

The extractor reflows whitespace, so a plain ``snippet in chunk`` finds almost
nothing. The residual misses are near-verbatim rather than paraphrase: on a
400-miss sample of each corpus, 99.8% and 100% reached >=0.90 character
coverage under ``difflib.SequenceMatcher``. So a fuzzy pass recovers them.

Every span this module returns is an offset into the **raw** chunk text, so it
stays valid against ``article_text``. Canonicalisation keeps a per-character
offset map for exactly that reason.

A snippet that still does not locate returns ``None``, and the caller counts it.
Never drop one silently — see ``feedback_congruence``.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass

__all__ = [
    "CanonicalChunk",
    "Located",
    "LocateStats",
    "canonicalise",
    "locate",
    "locate_prepared",
    "prepare_chunk",
]

# 1:1 punctuation folds. NFKC leaves these alone, but the extractor rewrites
# them freely, so they are the single largest source of canonical-match misses
# after whitespace.
_PUNCT_FOLD = {
    "‘": "'",  # left single quote
    "’": "'",  # right single quote
    "‚": "'",
    "‛": "'",
    "“": '"',  # left double quote
    "”": '"',  # right double quote
    "„": '"',
    "′": "'",  # prime
    "″": '"',  # double prime
    "‐": "-",
    "‑": "-",
    "‒": "-",
    "–": "-",  # en dash
    "—": "-",  # em dash
    "―": "-",
    "−": "-",  # minus sign
    " ": " ",  # non-breaking space
    " ": " ",
    " ": " ",
}

_WORD_RE = re.compile(r"\S+")

# Fuzzy-anchor word-run lengths, longest first. A long run is a rarer string
# and so a safer anchor; short runs are the fallback for heavily edited
# snippets.
_ANCHOR_LENGTHS = (8, 6, 4, 3, 2)

DEFAULT_COVERAGE_FLOOR = 0.90


@dataclass(frozen=True)
class Located:
    """A snippet's span inside the raw chunk text.

    ``start`` and ``end`` index ``chunk`` directly, so ``chunk[start:end]``
    is the located text. ``coverage`` is the share of the snippet's canonical
    characters that matched; it is 1.0 for the two exact methods.
    """

    start: int
    end: int
    method: str  # "exact" | "canonical" | "fuzzy"
    coverage: float


@dataclass
class LocateStats:
    """Per-stage tally. The caller reports it; it must never stay silent."""

    exact: int = 0
    canonical: int = 0
    fuzzy: int = 0
    missed: int = 0
    empty: int = 0

    @property
    def total(self) -> int:
        return self.exact + self.canonical + self.fuzzy + self.missed + self.empty

    @property
    def located(self) -> int:
        return self.exact + self.canonical + self.fuzzy

    def record(self, hit: Located | None) -> None:
        if hit is None:
            self.missed += 1
        else:
            setattr(self, hit.method, getattr(self, hit.method) + 1)

    def as_dict(self) -> dict[str, float | int]:
        total = self.total
        return {
            "total": total,
            "located": self.located,
            "exact": self.exact,
            "canonical": self.canonical,
            "fuzzy": self.fuzzy,
            "missed": self.missed,
            "empty": self.empty,
            "locate_rate": (self.located / total) if total else 0.0,
        }


def canonicalise(text: str) -> tuple[str, list[int]]:
    """Fold a string to its canonical form, and keep the way back.

    Returns ``(canonical_text, offset_map)`` where ``offset_map[i]`` is the
    index in ``text`` that produced ``canonical_text[i]``. The map is what
    keeps the returned spans valid against the raw chunk.

    The fold is: NFKC per character, punctuation to ASCII, then whitespace runs
    to one space, with leading and trailing whitespace removed.

    NFKC can expand one source character into several (``…`` becomes ``...``),
    so the map is built per output character rather than assumed 1:1.
    """
    out: list[str] = []
    offsets: list[int] = []
    pending_space = False
    seen_non_space = False

    for raw_idx, ch in enumerate(text):
        folded = _PUNCT_FOLD.get(ch)
        if folded is None:
            folded = unicodedata.normalize("NFKC", ch)

        for sub in folded:
            if sub.isspace():
                # Collapse a whitespace run, and never emit a leading one.
                if seen_non_space:
                    pending_space = True
                continue
            if pending_space:
                out.append(" ")
                offsets.append(raw_idx)
                pending_space = False
            out.append(sub)
            offsets.append(raw_idx)
            seen_non_space = True

    # `pending_space` is deliberately dropped: it can only be trailing space.
    return "".join(out), offsets


def _map_span(offsets: list[int], start: int, end: int) -> tuple[int, int]:
    """Map a canonical [start, end) span back to raw character offsets."""
    if not offsets or start >= end:
        return 0, 0
    raw_start = offsets[start]
    raw_end = offsets[min(end, len(offsets)) - 1] + 1
    return raw_start, raw_end


def _anchor_offset(canon_chunk: str, canon_snippet: str) -> int | None:
    """Find where in the chunk the snippet most likely begins.

    Takes a contiguous run of words from the snippet and looks for it verbatim.
    Runs are tried longest first, and each length is tried at every start
    position, so an edit anywhere in the snippet still leaves an anchor
    somewhere else in it.

    Returns the chunk index the snippet is estimated to start at, or ``None``.
    """
    words = [(m.group(0), m.start()) for m in _WORD_RE.finditer(canon_snippet)]
    if not words:
        return None

    for run_len in _ANCHOR_LENGTHS:
        if run_len > len(words):
            continue
        for i in range(len(words) - run_len + 1):
            probe = " ".join(w for w, _ in words[i : i + run_len])
            found = canon_chunk.find(probe)
            if found >= 0:
                # Step back by the anchor's own offset inside the snippet, so
                # the estimate points at the snippet's start, not the anchor's.
                return max(0, found - words[i][1])
    return None


def _fuzzy(
    canon_chunk: str,
    canon_snippet: str,
    coverage_floor: float,
) -> tuple[int, int, float] | None:
    """Best-window fuzzy match. Returns a canonical span plus its coverage."""
    n = len(canon_snippet)
    if n == 0:
        return None

    anchor = _anchor_offset(canon_chunk, canon_snippet)

    # Try the anchored window first, then the whole chunk. The window is much
    # cheaper, but it can clip a snippet whose edits pushed its true span past
    # the padding — so a window miss must not end the search. Measured on the
    # top100 smoke run: the widening retry is worth several points of locate
    # rate on flows, whose snippets carry more dialogue punctuation.
    attempts: list[tuple[int, str]] = []
    if anchor is not None:
        pad = max(64, n // 2)
        start = max(0, anchor - pad)
        attempts.append((start, canon_chunk[start : anchor + n + pad]))
    attempts.append((0, canon_chunk))

    for window_start, window in attempts:
        matcher = difflib.SequenceMatcher(None, window, canon_snippet, autojunk=False)
        blocks = [b for b in matcher.get_matching_blocks() if b.size > 0]
        if not blocks:
            continue
        coverage = sum(b.size for b in blocks) / n
        if coverage < coverage_floor:
            continue
        start = window_start + blocks[0].a
        end = window_start + blocks[-1].a + blocks[-1].size
        return start, end, coverage

    return None


@dataclass(frozen=True)
class CanonicalChunk:
    """One chunk, folded once and reused across all its snippets.

    A chunk carries many snippets — the top100 corpus averages ~9 labelled
    rows per chunk — and `canonicalise` is the expensive part of a locate. So
    the stage groups rows by chunk, calls `prepare_chunk` once, and then calls
    `locate_prepared` per snippet. Holding one prepared chunk at a time keeps
    the offset maps out of memory; caching all 15,875 of them would not fit.
    """

    raw: str
    canon: str
    offsets: list[int]


def prepare_chunk(chunk: str) -> CanonicalChunk:
    """Fold a chunk once, for reuse across its snippets."""
    canon, offsets = canonicalise(chunk)
    return CanonicalChunk(raw=chunk, canon=canon, offsets=offsets)


def locate_prepared(
    prepared: CanonicalChunk,
    snippet: str,
    *,
    coverage_floor: float = DEFAULT_COVERAGE_FLOOR,
) -> Located | None:
    """`locate`, against an already-folded chunk."""
    if not prepared.raw or not snippet or not snippet.strip():
        return None

    hit = prepared.raw.find(snippet)
    if hit >= 0:
        return Located(hit, hit + len(snippet), "exact", 1.0)

    canon_snippet, _ = canonicalise(snippet)
    if not canon_snippet:
        return None

    hit = prepared.canon.find(canon_snippet)
    if hit >= 0:
        start, end = _map_span(prepared.offsets, hit, hit + len(canon_snippet))
        return Located(start, end, "canonical", 1.0)

    fuzzy = _fuzzy(prepared.canon, canon_snippet, coverage_floor)
    if fuzzy is None:
        return None

    canon_start, canon_end, coverage = fuzzy
    start, end = _map_span(prepared.offsets, canon_start, canon_end)
    return Located(start, end, "fuzzy", coverage)


def locate(
    chunk: str,
    snippet: str,
    *,
    coverage_floor: float = DEFAULT_COVERAGE_FLOOR,
) -> Located | None:
    """Find ``snippet`` inside ``chunk`` and return its raw character span.

    Tries three methods in order, and stops at the first that succeeds:

    1. ``exact`` — the snippet is a verbatim substring.
    2. ``canonical`` — it is a substring after the fold in `canonicalise`.
    3. ``fuzzy`` — a best window reaches ``coverage_floor`` of the snippet's
       characters.

    Returns ``None`` when all three fail. The caller counts that; see
    `LocateStats`.

    Use `prepare_chunk` plus `locate_prepared` when one chunk carries several
    snippets. This function folds the chunk on every call.
    """
    if not chunk or not snippet or not snippet.strip():
        return None
    return locate_prepared(
        prepare_chunk(chunk), snippet, coverage_floor=coverage_floor
    )
