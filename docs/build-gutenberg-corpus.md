# Build a Gutenberg corpus

The `dagspaces.common.gutenberg` module pulls books from Project Gutenberg
**once** into a durable on-disk cache, then materializes any subset (top-K by
popularity, top-K authors × N books each, or an explicit ID list) as a
`chunks.parquet` that a text dagspace can read.

<!-- TODO(split): the target layout moves this module to
dagspaces/sources/gutenberg/. Update the module paths on this page then. -->

## Cache layout

Rooted at `$GUTENBERG_CACHE_ROOT` (set it in `server.env`; unset, it is
`<project root>/data/gutenberg_cache`):

```
catalog/catalog_latest.parquet           # Gutendex snapshot, sorted by download_count
raw_clean<N>/{id}.txt                    # boilerplate-stripped full text
raw_clean<N>/{id}.meta.json              # source_url, sha256, fetched_at
chunks/clean<N>_cs{cs}_o{ov}/{id}.parquet  # per-book chunks (one parquet per book)
selections/{name}.yaml                   # saved selection specs
```

The cache holds cleaned text, so each cleaner version
(`dagspaces/common/gutenberg/chunking.py`, `CLEANER_VERSION`) has its own
folders: version 1 uses the plain names `raw/` and `chunks/cs…`, later versions
`raw_clean<N>/` and `chunks/clean<N>_cs…`. Per-book chunk parquets are keyed by
the chunking parameters, so a new `chunk_size` / `overlap` rebuilds the chunks
but reuses the cached text.

## Recipes

### One-time setup

```bash
# server.env
GUTENBERG_CACHE_ROOT=/path/to/datasets/gutenberg_cache

# Snapshot the Gutendex catalog (default: 160 pages, about 5000 most-popular EN books)
python -m dagspaces.common.gutenberg.cli refresh-catalog

# The catalog is reused for 30 days; --force or --max-age-days N rebuilds sooner.
```

### Top-K most-popular books

```bash
python -m dagspaces.common.gutenberg.cli select top-k \
  --k 50 --languages en \
  --out $GUTENBERG_CACHE_ROOT/selections/top50_en.yaml

python -m dagspaces.common.gutenberg.cli materialize \
  --selection $GUTENBERG_CACHE_ROOT/selections/top50_en.yaml \
  --chunk-size 6000 --overlap 1000 \
  --out $GUTENBERG_CACHE_ROOT/chunks_top50_en.parquet
```

### Fiction-only top-K

`--only-fiction` drops textbooks, reference works, history, philosophy and
government documents. Audiobook releases (`media_type=Sound` in Gutendex) are
always dropped: they are LibriVox recordings whose only HTML format is an
audio-track listing, not text.

```bash
python -m dagspaces.common.gutenberg.cli select top-k \
  --k 1000 --languages en --only-fiction \
  --out $GUTENBERG_CACHE_ROOT/selections/top1000_fiction_en.yaml
```

A book is fiction if any subject contains "fiction" (the LCSH "-- Fiction"
suffix, "Domestic fiction", ...) or any bookshelf matches a keyword (`novel`,
`fiction`, `romance`, `mystery`, `adventure`, `fantasy`, `horror`,
`science fiction`, `children's lit`, `gothic`, `detective`, `fairy tale`,
`short stories`, `best books ever`). Drama and poetry appear when their
subjects are tagged as fiction.

Fiction is about 22% of the Gutendex popular tail, so a top-K fiction set needs
a catalog about K/0.22 books wide: for K=1000, refresh with `--max-pages 200`
(about 6400 books).

### Top-K authors × N books each

A book by several selected authors adds its full `download_count` to each
author's score, then appears once in the book set.

```bash
python -m dagspaces.common.gutenberg.cli select top-authors \
  --k-authors 10 --n 5 --languages en \
  --out $GUTENBERG_CACHE_ROOT/selections/top10authors_5books.yaml

python -m dagspaces.common.gutenberg.cli materialize \
  --selection $GUTENBERG_CACHE_ROOT/selections/top10authors_5books.yaml \
  --chunk-size 6000 --overlap 1000 \
  --out $GUTENBERG_CACHE_ROOT/chunks_top10authors_5books.parquet
```

## The output table

`chunks.parquet` has the columns `gutenberg_id, chunk_id, article_text,
chunk_size, book_title, book_author, book_summary`. `chunk_id` restarts for
each book; join on `(gutenberg_id, chunk_id)`. `book_summary` is empty unless
you pass `materialize --summaries-json` (a JSON `{gid: {summary: str}}`).

Point a pipeline source at the table, for example through an environment
variable read by the pipeline (`path: ${oc.env:MY_CHUNKS_PATH}`).

## Library use

```python
from dagspaces.common.gutenberg.fetch import ensure_text
from dagspaces.common.gutenberg.chunking import chunk_text, clean_gutenberg_boilerplate
```

`ensure_text` fetches a book into the cache (or reads it from there);
`chunk_text` and `clean_gutenberg_boilerplate` are the cleaner and chunker the
CLI uses.

## Notes

- **Polite to gutenberg.org**: 1 s between fetches. A 50-book cold build takes
  about a minute; later runs read the cache (about a second).
- **In-copyright texts** are not on gutenberg.org. The `Selection.books` schema
  accepts a `source_url` per book, which the fetcher uses as is instead of
  probing gutenberg.org. (Not exposed in the CLI yet.)
- **Catalog scope**: Gutendex's `?sort=popular` returns books by descending
  `download_count`. Raise `--max-pages` to go deeper.
- **Author scoring** counts a book with three listed authors once for each. To
  group by first author only, change `select.top_k_authors_n_books`
  (`_author_names` returns the full list).
