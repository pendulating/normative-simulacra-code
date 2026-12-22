# Gutenberg corpora for structured_extraction

How to build a corpus (the cache, `refresh-catalog`, `select top-k`,
`select top-authors`, `materialize`, the fiction filter) is the framework page
[docs/build-gutenberg-corpus.md](https://github.com/pendulating/text-forward/blob/main/docs/build-gutenberg-corpus.md). This page
keeps how this project uses it.

The tool replaces the per-run HTTP fetch in
`research/dagspaces/structured_extraction/stages/fetch_gutenberg.py` for new
corpus work; the `fiction_fetch` pipeline still works for the curated book
lists. On this cluster `server.env` sets
`GUTENBERG_CACHE_ROOT=/share/ju/matt/zoo/datasets/gutenberg_cache`.

## Wire a corpus into structured_extraction

Point `FICTION_CHUNKS_PATH` at the materialized parquet, then run a prefetched
pipeline:

```bash
export FICTION_CHUNKS_PATH=$GUTENBERG_CACHE_ROOT/chunks_top50_en.parquet
python -m research.dagspaces.structured_extraction.cli pipeline=fiction_norms_prefetched
```

The output schema is a superset of the legacy `chunks.parquet`
(`gutenberg_id, chunk_id, article_text, chunk_size, book_title, book_author,
book_summary`), so `norm_reasoning`, `norm_extraction`, `ci_reasoning` and
`ci_extraction` read it unchanged. Since 2026-12-20 the stages ignore
`book_title` / `book_author` / `book_summary`: the prompts have no book-context
slot (lfpw d-0008). The cleaner is v2 since that date; its cache folders are
`raw_clean2/` and `chunks/clean2_cs…`, apart from the v1 cache of the COLM
corpus.

For the 100-novel scale-up, see [colm-100-novel-run.md](colm-100-novel-run.md).
