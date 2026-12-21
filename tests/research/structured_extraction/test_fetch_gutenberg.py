"""Cleaner v2 (lfpw d-0027, d-0039), its versioned cache, and the fetch stage's inputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from dagspaces.common.gutenberg import chunking, paths
from dagspaces.common.gutenberg.chunking import clean_gutenberg_boilerplate as clean
from research.dagspaces.structured_extraction.stages import fetch_gutenberg as fg

GB = ("*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n{body}\n"
      "*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\nlicense")


class TestCleanerV2:
    def test_nested_illustration_caption_removed_whole(self):
        body = "Before.\n\n[Illustration: She said [_Copyright 1894 by George Allen._]]\n\nAfter."
        assert clean(GB.format(body=body)) == "Before.\n\nAfter."

    def test_unclosed_caption_raises(self):
        with pytest.raises(ValueError, match="unclosed illustration caption"):
            clean(GB.format(body="Text [Illustration: never closed"))

    def test_layout_markers_and_underscores(self):
        body = "/* NIND CHAPTER I. */\n\nIt was _very_ cold. /* RIGHT The End */"
        assert clean(GB.format(body=body)) == "CHAPTER I.\n\nIt was very cold. The End"

    def test_chiswick_colophon(self):
        body = ("The end.\n\nCHISWICK PRESS:--CHARLES WHITTINGHAM AND CO.\n"
                "TOOKS COURT, CHANCERY LANE, LONDON.")
        assert clean(GB.format(body=body)) == "The end."

    def test_gutenberg_australia_header_and_footer(self):
        raw = ("Title\nlicense text\nTo contact Project Gutenberg of Australia go to "
               "gutenberg.net.au\n\nPART ONE\n\nIt was a bright cold day.\n\n"
               "Project Gutenberg Australia\n")
        assert clean(raw) == "PART ONE\n\nIt was a bright cold day."

    def test_cache_folders_are_versioned(self, monkeypatch, tmp_path):
        # Cleaned text is cached, so a cleaner change must not reuse v1 entries.
        monkeypatch.setattr(paths, "cache_root", lambda: tmp_path)
        assert chunking.CLEANER_VERSION == 2
        assert paths.raw_dir() == tmp_path / "raw_clean2"
        assert paths.chunks_dir(6000, 1000) == tmp_path / "chunks" / "clean2_cs6000_o1000"
        monkeypatch.setattr(chunking, "CLEANER_VERSION", 1)
        assert paths.raw_dir() == tmp_path / "raw"  # the COLM-era folders
        assert paths.chunks_dir(6000, 1000) == tmp_path / "chunks" / "cs6000_o1000"


def _write_book(tmp_path: Path, name: str, body: str) -> Path:
    p = tmp_path / name
    p.write_text(GB.format(body=body), encoding="utf-8")
    return p


class TestFetchStage:
    def test_local_books_with_text_start(self, tmp_path):
        p = _write_book(tmp_path, "b.txt", "CONTENTS\n\nChapter list.\n\nIt is a truth. More text.")
        cfg = OmegaConf.create({"data": {
            "books": [{"id": "1342", "path": str(p), "text_start": "It is a truth"}],
            "chunk_size": 6000, "overlap": 1000}})
        df = fg.run_fetch_gutenberg(cfg)
        assert list(df.columns) == ["gutenberg_id", "chunk_id", "article_text", "chunk_size"]
        assert df["article_text"].tolist() == ["It is a truth. More text."]
        assert "book_summary" not in df.columns  # lfpw d-0008

    def test_text_start_not_found_raises(self, tmp_path):
        p = _write_book(tmp_path, "b.txt", "Some text.")
        cfg = OmegaConf.create({"data": {
            "books": [{"id": "x", "path": str(p), "text_start": "Absent words"}]}})
        with pytest.raises(ValueError, match="text_start"):
            fg.run_fetch_gutenberg(cfg)

    def test_duplicate_ids_refused(self, tmp_path):
        p = _write_book(tmp_path, "b.txt", "Some text.")
        cfg = OmegaConf.create({"data": {
            "books": [{"id": "7", "path": str(p)}, {"id": "7", "path": str(p)}]}})
        with pytest.raises(ValueError, match="more than once"):
            fg.run_fetch_gutenberg(cfg)

    def test_cache_book_text_start_cuts_cached_text(self, monkeypatch, tmp_path):
        cached = tmp_path / "1342.txt"
        cached.write_text("Front matter.\n\nIt is a truth universally acknowledged.", encoding="utf-8")
        monkeypatch.setattr(fg, "ensure_text", lambda cache_id, source_url=None: cached)
        cfg = OmegaConf.create({"data": {"gutenberg_ids": [1342],
                                         "text_start": {"1342": "It is a truth"}}})
        df = fg.run_fetch_gutenberg(cfg)
        assert df["article_text"].tolist() == ["It is a truth universally acknowledged."]
        assert df["gutenberg_id"].tolist() == ["1342"]


def test_runner_replaces_default_data_config_and_writes_texts(monkeypatch, tmp_path):
    """The source yaml replaces cfg.data: a books-only yaml must not also fetch
    the default data config's gutenberg_ids. The texts output holds the exact
    string each book's chunks were cut from (BookNLP reads it)."""
    import yaml

    from research.dagspaces.structured_extraction.runners import fetch_gutenberg as runner_mod

    p = _write_book(tmp_path, "b.txt", "Only this book.")
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(yaml.safe_dump({"books": [{"id": "local", "path": str(p)}]}))
    monkeypatch.setattr(fg, "ensure_text", lambda *a, **k: pytest.fail("default gutenberg_ids fetched"))
    monkeypatch.setattr(runner_mod, "collect_outputs", lambda ctx, spec: {})

    class _Ctx:
        cfg = OmegaConf.create({"data": {"gutenberg_ids": [1342], "chunk_size": 2000}})
        inputs = {"config": str(data_yaml)}
        output_paths = {"dataset": str(tmp_path / "chunks.parquet"),
                        "texts": str(tmp_path / "texts.parquet")}

        class node:
            outputs: dict = {}

    result = runner_mod.FetchGutenbergRunner().run(_Ctx())
    assert result.metadata["gutenberg_ids"] == ["local"]
    chunks = pd.read_parquet(tmp_path / "chunks.parquet")
    texts = pd.read_parquet(tmp_path / "texts.parquet")
    assert chunks["article_text"].tolist() == ["Only this book."]
    assert texts["text"].tolist() == ["Only this book."]
    assert texts["chunk_size_param"].tolist() == [6000]  # the yaml's data, not the default's 2000


class TestFrontMatterTable:
    def _table(self, tmp_path, rows):
        path = tmp_path / "fm.parquet"
        pd.DataFrame(rows).to_parquet(path)
        return str(path)

    def test_cut_skip_and_sha_check(self, tmp_path):
        import hashlib

        a = _write_book(tmp_path, "a.txt", "CONTENTS\n\nI. One\n\nIt began here.")
        b = _write_book(tmp_path, "b.txt", "Text of b.")
        clean_a = clean(a.read_text())
        sha = lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest()  # noqa: E731
        fm = self._table(tmp_path, [
            {"gutenberg_id": "a", "cleaned_sha256": sha(clean_a), "status": "ok",
             "text_start": clean_a.index("It began"), "fail_reason": None},
            {"gutenberg_id": "b", "cleaned_sha256": sha(clean(b.read_text())), "status": "failed",
             "text_start": None, "fail_reason": "no 'no'"},
        ])
        cfg = OmegaConf.create({"front_matter": fm, "data": {"books": [
            {"id": "a", "path": str(a)}, {"id": "b", "path": str(b)}]}})
        df = fg.run_fetch_gutenberg(cfg)
        assert df["gutenberg_id"].tolist() == ["a"]  # b's front matter failed: left out
        assert df["article_text"].tolist() == ["It began here."]

    def test_stale_table_refused(self, tmp_path):
        a = _write_book(tmp_path, "a.txt", "Text.")
        fm = self._table(tmp_path, [{"gutenberg_id": "a", "cleaned_sha256": "0" * 64, "status": "ok",
                                     "text_start": 0, "fail_reason": None}])
        cfg = OmegaConf.create({"front_matter": fm, "data": {"books": [{"id": "a", "path": str(a)}]}})
        with pytest.raises(ValueError, match="sha256"):
            fg.run_fetch_gutenberg(cfg)

    def test_text_start_with_table_refused(self, tmp_path):
        import hashlib

        a = _write_book(tmp_path, "a.txt", "Text.")
        fm = self._table(tmp_path, [{"gutenberg_id": "a",
                                     "cleaned_sha256": hashlib.sha256(b"Text.").hexdigest(),
                                     "status": "ok", "text_start": 0, "fail_reason": None}])
        cfg = OmegaConf.create({"front_matter": fm, "data": {"books": [
            {"id": "a", "path": str(a), "text_start": "Text"}]}})
        with pytest.raises(ValueError, match="sets text_start"):
            fg.run_fetch_gutenberg(cfg)
