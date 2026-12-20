"""Boilerplate stripping + paragraph-aware chunking.

Lifted from ``research/dagspaces/structured_extraction/stages/fetch_gutenberg.py`` so the
Gutenberg cache and the legacy fetch stage can share one implementation.

Cleaner versions. The cache stores cleaned text only, so a change to
``clean_gutenberg_boilerplate`` bumps ``CLEANER_VERSION`` and the cache paths
(``paths.raw_dir`` / ``paths.chunks_dir``) move to new folders. Old entries are
never mixed with new ones, and code at an older commit keeps reading its own.

  1  The cleaner of the COLM 2026 corpus (tag ``colm-extraction-2026``).
  2  2026-12-20, from lfpw (d-0027, d-0039): the Gutenberg Australia header and
     footer; whole ``[Illustration ...]`` captions with nested brackets (v1's
     regex stopped at the inner ``]`` and left fragments); ``/* NIND|RIGHT */``
     layout markers; ``_underscore_`` emphasis; the Chiswick Press colophon.
"""

from __future__ import annotations

import re

CLEANER_VERSION = 2

START_MARKERS = (
    r"\*\*\* START OF THIS PROJECT GUTENBERG EBOOK .* \*\*\*",
    r"\*\*\* START OF THE PROJECT GUTENBERG EBOOK .* \*\*\*",
    # lfpw d-0027: the Gutenberg Australia license header ends with this line.
    r"To contact Project Gutenberg of Australia go to gutenberg\.net\.au",
)
END_MARKERS = (
    r"\*\*\* END OF THIS PROJECT GUTENBERG EBOOK .* \*\*\*",
    r"\*\*\* END OF THE PROJECT GUTENBERG EBOOK .* \*\*\*",
    # lfpw d-0027: the Gutenberg Australia footer, a last line of its own.
    r"\n\s*Project Gutenberg Australia\s*\Z",
)


def clean_gutenberg_boilerplate(text: str) -> str:
    """Strip Gutenberg headers/footers, illustrations, and normalize whitespace."""
    start_idx = 0
    for marker in START_MARKERS:
        m = re.search(marker, text, re.IGNORECASE)
        if m:
            start_idx = m.end()
            break

    end_idx = len(text)
    for marker in END_MARKERS:
        m = re.search(marker, text, re.IGNORECASE)
        if m:
            end_idx = m.start()
            break

    text = text[start_idx:end_idx].strip()
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # lfpw d-0039: whole captions, nested pairs included, e.g.
    # "[Illustration: ... [_Copyright 1894 by George Allen._]]".
    text = remove_illustration_captions(text)
    # lfpw d-0039: "/* NIND ... */" and "/* RIGHT ... */" layout blocks keep
    # their text; the markers and the layout keyword go.
    text = re.sub(r"/\*[ \t]*(?:(?:NIND|RIGHT)[ \t]+)?(.*?)[ \t]*\*/", r"\1", text, flags=re.DOTALL)
    # lfpw d-0039: underscore emphasis "_word_" becomes "word" (may span lines).
    text = re.sub(r"_([^_]+)_", r"\1", text)
    # lfpw d-0039: the printer's colophon of the gutenberg.org Pride and Prejudice.
    text = re.sub(
        r"CHISWICK PRESS:--CHARLES WHITTINGHAM AND CO\.\s+TOOKS COURT, CHANCERY LANE, LONDON\.",
        "",
        text,
    )
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def remove_illustration_captions(text: str) -> str:
    """Remove every ``[Illustration ...]`` caption, nested brackets included.

    Raises ``ValueError`` if a caption is not closed before the end of the text.
    """
    out = []
    pos = 0
    while (start := text.find("[Illustration", pos)) != -1:
        out.append(text[pos:start])
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "[":
                depth += 1
            elif text[i] == "]":
                depth -= 1
                if depth == 0:
                    break
        else:
            raise ValueError(
                f"unclosed illustration caption at offset {start}: {text[start:start + 80]!r}"
            )
        pos = i + 1
    out.append(text[pos:])
    return "".join(out)


def chunk_text(text: str, chunk_size: int = 6000, overlap: int = 1000) -> list[str]:
    """Paragraph-aware chunking with character overlap; matches the legacy stage.

    Invariant: no emitted chunk exceeds *chunk_size* characters.  Content
    that does not fit alongside the overlap seed is packed sentence-by-
    sentence, and sentences that cannot fit on a freshly seeded chunk are
    hard-split at the character level.  A chunk is only emitted once it
    holds content beyond its overlap seed (no duplicate-only chunks).
    """
    paragraphs = re.split(r"\n\s*\n", text)
    chunks: list[str] = []
    current = ""
    seed_len = 0  # length of the overlap seed at the head of `current`

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(current) + len(para) + 2 < chunk_size:
            current += para + "\n\n"
            continue

        if len(current) > seed_len:
            chunks.append(current.strip())
            prev = current.strip()
            current = prev[-overlap:] + "\n\n" if overlap and len(prev) > overlap else ""
            seed_len = len(current)

        if len(current) + len(para) + 2 < chunk_size:
            current += para + "\n\n"
            continue

        # Paragraph doesn't fit even on a freshly seeded chunk: pack it
        # sentence-by-sentence so no chunk exceeds chunk_size.
        sentences = re.split(r"(?<=[.!?])\s+", para)
        for sentence in sentences:
            if len(current) + len(sentence) + 1 < chunk_size:
                current += sentence + " "
                continue
            if len(current) > seed_len:
                chunks.append(current.strip())
                prev = current.strip()
                current = prev[-overlap:] + " " if overlap and len(prev) > overlap else ""
                seed_len = len(current)
            # Sentence doesn't fit even on a fresh seed: hard-split it.
            while len(current) + len(sentence) + 1 >= chunk_size:
                room = max(1, chunk_size - len(current) - 1)
                chunks.append((current + sentence[:room]).strip())
                sentence = sentence[room:]
                prev = chunks[-1]
                current = prev[-overlap:] + " " if overlap and len(prev) > overlap else ""
                seed_len = len(current)
            current += sentence + " "

    if current.strip() and len(current) > seed_len:
        chunks.append(current.strip())
    return chunks
