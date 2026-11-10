"""fetch_gutenberg stage: fetch, clean and chunk books via the shared Gutenberg cache.

Fetching, boilerplate stripping and chunking live in ``dagspaces.common.gutenberg``
(one implementation, cached under ``$GUTENBERG_CACHE_ROOT``). Until 2026-11-09
this stage carried its own copies of those helpers, re-downloaded every book on
every run, and skipped a book whose fetch failed; it now raises instead.
"""

import json
import os
from typing import Any

import pandas as pd

from dagspaces.common.gutenberg.fetch import ensure_chunks
from dagspaces.common.gutenberg.paths import raw_dir


def _book_chunks(text_id: str, chunk_size: int, overlap: int, source_url: str | None = None) -> pd.DataFrame:
    """Return the cached chunks for one book (fetching and chunking it on a miss).

    URL-sourced texts are cached under ``url_<id>`` so an id like Orwell's
    "1984" (Gutenberg Australia) never shares a cache entry with gutenberg.org
    ebook #1984. The output ``gutenberg_id`` column is still ``text_id``.
    """
    cache_id = f"url_{text_id}" if source_url else text_id
    path = ensure_chunks(cache_id, chunk_size=chunk_size, overlap=overlap, source_url=source_url)
    if source_url:
        # Two configs could reuse one id for different URLs; refuse a cache
        # entry that came from somewhere else.
        meta_path = raw_dir() / f"{cache_id}.meta.json"
        cached_url = json.loads(meta_path.read_text(encoding="utf-8")).get("source_url")
        if cached_url != source_url:
            raise RuntimeError(
                f"[fetch_gutenberg] cached text {cache_id!r} came from {cached_url}, "
                f"not {source_url}; use a different id for this text_urls entry."
            )
    df = pd.read_parquet(path)
    df["gutenberg_id"] = text_id
    return df


def run_fetch_gutenberg(cfg: Any) -> pd.DataFrame:
    """Main execution logic for fetch_gutenberg stage.

    Supports two data config formats:
      1. gutenberg_ids: [1342, 11, 84]  -- fetches from gutenberg.org by ID
      2. text_urls:                       -- fetches from arbitrary URLs
           - id: "1984"
             url: "https://gutenberg.net.au/ebooks01/0100021.txt"

    Both can be used together in the same config.
    """
    gutenberg_ids = cfg.data.get("gutenberg_ids", [])
    text_urls = cfg.data.get("text_urls", [])
    chunk_size = cfg.data.get("chunk_size", 6000)
    overlap = cfg.data.get("overlap", 1000)
    
    frames: list[pd.DataFrame] = []

    # Fetch by Gutenberg ID (standard gutenberg.org)
    for g_id in gutenberg_ids:
        print(f"[fetch_gutenberg] Gutenberg ID: {g_id}")
        frames.append(_book_chunks(str(g_id), chunk_size, overlap))

    # Fetch by direct URL (for texts not on main gutenberg.org)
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
            print(f"[fetch_gutenberg] Warning: Skipping unrecognized text_urls entry: {entry}")
            continue

        if not url:
            continue

        print(f"[fetch_gutenberg] text '{text_id}' from URL: {url}")
        frames.append(_book_chunks(text_id, chunk_size, overlap, source_url=url))

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    # Enrich with book metadata (title, author, summary) from static JSON
    summaries_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))),
        "data", "fiction_novel_summaries.json",
    )
    if os.path.isfile(summaries_path) and len(df) > 0:
        with open(summaries_path, encoding="utf-8") as f:
            summaries = json.load(f)
        df["book_title"] = df["gutenberg_id"].map(
            lambda gid: summaries.get(str(gid), {}).get("title", "")
        )
        df["book_author"] = df["gutenberg_id"].map(
            lambda gid: summaries.get(str(gid), {}).get("author", "")
        )
        df["book_summary"] = df["gutenberg_id"].map(
            lambda gid: summaries.get(str(gid), {}).get("summary", "")
        )
        n_matched = (df["book_title"] != "").sum()
        print(f"[fetch_gutenberg] Enriched {n_matched}/{len(df)} chunks with book metadata")

    return df



