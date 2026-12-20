"""fetch_gutenberg stage: clean and chunk books into the extraction input table.

Fetching, boilerplate stripping and chunking live in ``dagspaces.common.gutenberg``
(one implementation, cached under ``$GUTENBERG_CACHE_ROOT``). The cleaner is
version 2 since 2026-12-20 (lfpw d-0027, d-0039; see ``chunking.CLEANER_VERSION``),
and the v2 cache lives in its own folders.

Changes adopted from lfpw (2026-12-20):

* ``data.books``: local text files, ``[{id, path, text_start?}]`` (lfpw d-0054).
  A relative path is relative to the project root. These bypass the cache.
* ``text_start``: the first words of the text proper; the cleaned book is cut
  there before chunking (lfpw d-0039). Set it per ``books`` entry, or for
  cache books in ``data.text_start: {<id>: "<first words>"}``.
* ``front_matter``: the path of a front_matter stage book table (lfpw d-0060,
  d-0061). Each book is cut at the table's ``text_start``; a book whose front
  matter failed is left out. The table's SHA-256 of the cleaned text must match
  this run's, and a book may not also set ``text_start``.
* No book summary enrichment (lfpw d-0008): the prompts have no book-context
  slot any more, so the stage no longer adds ``book_title``/``book_author``/
  ``book_summary``.

Books are always chunked here from the cleaned text (chunking is cheap), so
the chunks and ``fetch_books``'s cleaned texts are cut from the same string.
BookNLP reads those texts (run_booknlp.py), and party_candidates replays the
chunking over them to place each chunk.

Output: one row per chunk with ``gutenberg_id``, ``chunk_id``, ``article_text``,
``chunk_size``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd

from dagspaces.common.gutenberg.chunking import chunk_text, clean_gutenberg_boilerplate
from dagspaces.common.gutenberg.fetch import ensure_text
from dagspaces.common.gutenberg.paths import raw_dir
from dagspaces.common.stage_utils import project_root

__all__ = [
    "clean_gutenberg_boilerplate",
    "fetch_books",
    "iter_clean_books",
    "iter_cleaned_books",
    "run_fetch_gutenberg",
]


def _check_cached_url(cache_id: str, source_url: str) -> None:
    # Two configs could reuse one id for different URLs; refuse a cache entry
    # that came from somewhere else.
    meta_path = raw_dir() / f"{cache_id}.meta.json"
    cached_url = json.loads(meta_path.read_text(encoding="utf-8")).get("source_url")
    if cached_url != source_url:
        raise RuntimeError(
            f"[fetch_gutenberg] cached text {cache_id!r} came from {cached_url}, "
            f"not {source_url}; use a different id for this text_urls entry."
        )


def _cut_at_text_start(text_id: str, clean_text: str, text_start: str | None) -> str:
    """Drop the front matter before ``text_start`` (lfpw d-0039)."""
    if not text_start:
        return clean_text
    start = clean_text.find(str(text_start))
    if start == -1:
        raise ValueError(f"[fetch_gutenberg] text_start {text_start!r} not found in book {text_id!r}")
    print(f"[fetch_gutenberg] '{text_id}': dropped {start} chars before text_start {text_start!r}")
    return clean_text[start:]


def _cached_clean_text(text_id: str, source_url: str | None) -> str:
    """Cleaned text of a cache book.

    URL-sourced texts are cached under ``url_<id>`` so an id like Orwell's
    "1984" (Gutenberg Australia) never shares a cache entry with gutenberg.org
    ebook #1984. The output ``gutenberg_id`` is still ``text_id``.
    """
    cache_id = f"url_{text_id}" if source_url else text_id
    txt_path = ensure_text(cache_id, source_url=source_url)
    if source_url:
        _check_cached_url(cache_id, source_url)
    return Path(txt_path).read_text(encoding="utf-8")


def _local_clean_text(text_id: str, path_value: Any) -> str:
    path = Path(str(path_value))
    if not path.is_absolute():
        path = Path(project_root()) / path
    # newline="" keeps \r\n as an HTTP fetch would; the cleaner normalizes it.
    with open(path, encoding="utf-8", newline="") as f:
        raw_text = f.read()
    print(f"[fetch_gutenberg] Read '{text_id}' from {path} ({len(raw_text)} chars)")
    return clean_gutenberg_boilerplate(raw_text)


def iter_cleaned_books(data: Any) -> Iterator[tuple[str, str, str | None]]:
    """Yield each configured book's whole cleaned text, before any front-matter cut.

    Parameters
    ----------
    data : Any
        The data config: ``gutenberg_ids``, ``text_urls``, ``books`` and
        ``text_start`` as in ``run_fetch_gutenberg``.

    Yields
    ------
    tuple of (str, str, str or None)
        ``gutenberg_id``, the cleaned text, and the book's configured
        ``text_start`` (None when unset).

    Raises
    ------
    ValueError
        If a book id is configured more than once, or a text_urls entry is malformed.
    """
    gutenberg_ids = data.get("gutenberg_ids", []) or []
    text_urls = data.get("text_urls", []) or []
    books = data.get("books", []) or []
    text_starts = {str(k): str(v) for k, v in (data.get("text_start", {}) or {}).items()}

    seen: set[str] = set()

    def _new(text_id: str) -> str:
        if text_id in seen:
            raise ValueError(f"[fetch_gutenberg] book ids configured more than once: ['{text_id}']")
        seen.add(text_id)
        return text_id

    for g_id in gutenberg_ids:
        text_id = _new(str(g_id))
        print(f"[fetch_gutenberg] Gutenberg ID: {text_id}")
        yield text_id, _cached_clean_text(text_id, None), text_starts.get(text_id)

    for entry in text_urls:
        # Handle OmegaConf DictConfig objects (not plain dicts)
        if hasattr(entry, "get"):
            text_id = str(entry.get("id", "unknown"))
            url = str(entry.get("url", ""))
        elif isinstance(entry, str):
            # Simple string URL, use filename as ID
            url = entry
            text_id = url.rsplit("/", 1)[-1].split(".")[0]
        else:
            raise ValueError(f"[fetch_gutenberg] unrecognized text_urls entry: {entry!r}")
        if not url:
            raise ValueError(f"[fetch_gutenberg] text_urls entry {text_id!r} has no url")
        text_id = _new(text_id)
        print(f"[fetch_gutenberg] text '{text_id}' from URL: {url}")
        yield text_id, _cached_clean_text(text_id, url), text_starts.get(text_id)

    for book in books:
        text_id = _new(str(book.get("id")))
        start = book.get("text_start") or text_starts.get(text_id)
        yield text_id, _local_clean_text(text_id, book.get("path")), start


def _load_front_matter(path_value: Any) -> pd.DataFrame:
    path = Path(str(path_value))
    if not path.is_absolute():
        path = Path(project_root()) / path
    table = pd.read_parquet(path)
    table["gutenberg_id"] = table["gutenberg_id"].astype(str)
    table = table.set_index("gutenberg_id")
    print(f"[fetch_gutenberg] front-matter table {path}: {len(table)} books, "
          f"{int((table['status'] == 'failed').sum())} failed", flush=True)
    return table


def iter_clean_books(cfg: Any) -> Iterator[tuple[str, str]]:
    """Yield each configured book's cleaned text, cut where its text proper starts.

    Parameters
    ----------
    cfg : Any
        Config with ``data`` (as ``iter_cleaned_books``) and optional
        ``front_matter``, the path of a front_matter stage book table.

    Yields
    ------
    tuple of (str, str)
        ``gutenberg_id`` and the text that is chunked. Books whose front matter
        failed are skipped.

    Raises
    ------
    ValueError
        If a book's ``text_start`` does not occur in its cleaned text; or, with
        ``front_matter``, if a book has no row in the table, also sets
        ``text_start``, or its cleaned text's SHA-256 differs from the table's.
    """
    fm_path = cfg.get("front_matter") if hasattr(cfg, "get") else None
    front_matter = _load_front_matter(fm_path) if fm_path else None
    for text_id, clean_text, text_start in iter_cleaned_books(cfg.data):
        if front_matter is not None:
            # lfpw d-0060, d-0061: the front-matter stage's text_start, on the
            # same cleaned text it read; failed books are left out of the chunks.
            if text_id not in front_matter.index:
                raise ValueError(f"book {text_id!r} has no row in the front-matter table {fm_path}")
            if text_start:
                raise ValueError(f"book {text_id!r} sets text_start and the config names a front-matter table")
            fm = front_matter.loc[text_id]
            sha = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()
            if sha != fm["cleaned_sha256"]:
                raise ValueError(f"book {text_id!r}: cleaned text sha256 {sha} differs from the "
                                 f"front-matter table's {fm['cleaned_sha256']}")
            if fm["status"] != "ok":
                print(f"[fetch_gutenberg] BOOK LEFT OUT '{text_id}': front matter failed: {fm['fail_reason']}")
                continue
            start = int(fm["text_start"])
            print(f"[fetch_gutenberg] '{text_id}': dropped {start} chars of front matter (lfpw d-0060); "
                  f"text starts {clean_text[start:start + 60]!r}")
            clean_text = clean_text[start:]
        yield text_id, _cut_at_text_start(text_id, clean_text, text_start)


def fetch_books(cfg: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean, cut and chunk the configured books.

    Returns
    -------
    chunks : pd.DataFrame
        One row per chunk: ``gutenberg_id``, ``chunk_id``, ``article_text``,
        ``chunk_size``.
    texts : pd.DataFrame
        One row per book: ``gutenberg_id``, ``text`` (the string that was
        chunked), ``text_sha256``, ``chunk_size_param``, ``overlap_param``.
    """
    data = cfg.data
    chunk_size = int(data.get("chunk_size", 6000))
    overlap = int(data.get("overlap", 1000))
    frames: list[pd.DataFrame] = []
    texts: list[dict[str, Any]] = []
    for text_id, clean in iter_clean_books(cfg):
        chunks = chunk_text(clean, chunk_size=chunk_size, overlap=overlap)
        print(f"[fetch_gutenberg] '{text_id}': {len(chunks)} chunks")
        frames.append(pd.DataFrame({
            "gutenberg_id": text_id,
            "chunk_id": range(len(chunks)),
            "article_text": chunks,
            "chunk_size": [len(c) for c in chunks],
        }))
        texts.append({"gutenberg_id": text_id, "text": clean,
                      "text_sha256": hashlib.sha256(clean.encode("utf-8")).hexdigest(),
                      "chunk_size_param": chunk_size, "overlap_param": overlap})
    chunks_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return chunks_df, pd.DataFrame(texts)


def run_fetch_gutenberg(cfg: Any) -> pd.DataFrame:
    """Clean and chunk the configured books; return the chunk table.

    Data config formats (any combination):
      1. gutenberg_ids: [1342, 11, 84]        -- gutenberg.org by id, via the cache
      2. text_urls:                            -- any URL, via the cache
           - id: "1984"
             url: "https://gutenberg.net.au/ebooks01/0100021.txt"
      3. books:                                -- local files (lfpw d-0054)
           - id: "1342"
             path: data/raw/gutenberg/pg1342.txt
             text_start: "It is a truth universally acknowledged"
    Optional ``text_start: {<id>: "<first words>"}`` applies to any book, and a
    top-level ``front_matter`` table path cuts every book (see ``iter_clean_books``).
    """
    return fetch_books(cfg)[0]
