"""front_matter stage (lfpw d-0060): sections, the first-"no" cut, failures, and the fetch handoff."""

from __future__ import annotations

import pandas as pd
import pytest
from omegaconf import OmegaConf

from research.dagspaces.structured_extraction.stages import fetch_gutenberg as fg
from research.dagspaces.structured_extraction.stages import front_matter as fm
from tests.research.structured_extraction._engine import ScriptedEngine

GB = ("*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n{body}\n"
      "*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\n")
BODY = " ".join(["It was a dark and stormy night, and the rain fell in torrents."] * 40)
BOOK = f"THE TITLE\n\nby A. Writer\n\nCONTENTS\n\nChapter I. Night\nChapter II. Day\n\nCHAPTER I\n\n{BODY}"


def test_heading_rules():
    assert fm.is_heading_text("CONTENTS")
    assert fm.is_heading_text("Chapter 3")
    assert fm.is_heading_text("XIV")
    assert not fm.is_heading_text("It was night.")
    assert not fm.is_heading_text("")


def test_split_sections_at_isolated_headings():
    text = fg.clean_gutenberg_boilerplate(GB.format(body=BOOK))
    sections = fm.split_sections(text)
    assert [s["heading"] for s in sections] == ["THE TITLE", "CONTENTS", "CHAPTER I"]
    # "Chapter I. Night" has a non-blank line after it: not a heading.
    assert "Chapter I. Night" in text[sections[1]["start"]:sections[1]["end"]]
    assert sections[-1]["end"] == len(text)


def _write(tmp_path, name, body):
    p = tmp_path / name
    p.write_text(GB.format(body=body), encoding="utf-8")
    return p


def _cfg(*books):
    return OmegaConf.create({"data": {"books": [{"id": i, "path": str(p)} for i, p in books]},
                             "sampling_params": {"max_tokens": 8}, "model": {}, "runtime": {}})


def _answer_by_heading(yes_headings):
    def reply(user, _m):
        section = user.split("\n\n", 1)[1]
        return ("yes" if section.split("\n", 1)[0].strip() in yes_headings else "no", "stop")
    return reply


def test_cut_at_first_no_and_fetch_handoff(monkeypatch, tmp_path):
    book = _write(tmp_path, "a.txt", BOOK)
    engine = ScriptedEngine(_answer_by_heading({"THE TITLE", "CONTENTS"}))
    monkeypatch.setattr(fm, "run_vllm_inference", engine)
    sections, books = fm.run_front_matter(_cfg(("a", book)))

    assert all(m == 8 for _, m in engine.calls)
    assert sections["answer"].tolist() == ["yes", "yes", "no"]
    row = books.iloc[0]
    assert row["status"] == "ok" and row["n_sections_cut"] == 2
    text = fg.clean_gutenberg_boilerplate(book.read_text())
    assert text[int(row["text_start"]):].startswith("CHAPTER I")

    # The book table cuts the same book in fetch_gutenberg (lfpw d-0061).
    table = tmp_path / "books.parquet"
    books.to_parquet(table)
    cfg = OmegaConf.create({"front_matter": str(table),
                            "data": {"books": [{"id": "a", "path": str(book)}]}})
    chunks = fg.run_fetch_gutenberg(cfg)
    assert chunks["article_text"].iloc[0].startswith("CHAPTER I")


def test_book_fails_past_ten_percent(monkeypatch, tmp_path):
    book = _write(tmp_path, "a.txt", BOOK)
    monkeypatch.setattr(fm, "run_vllm_inference", ScriptedEngine(lambda u, m: ("yes", "stop")))
    _, books = fm.run_front_matter(_cfg(("a", book)))
    row = books.iloc[0]
    assert row["status"] == "failed" and pd.isna(row["text_start"])
    assert "no 'no'" in row["fail_reason"] or "over 10%" in row["fail_reason"]


def test_failed_section_fails_book(monkeypatch, tmp_path):
    # e.g. a section over the context window under on_context_overflow=fail_row.
    book = _write(tmp_path, "a.txt", BOOK)

    def reply(user, _m):
        if "CONTENTS" in user.split("\n\n", 1)[1][:20]:
            return {"__preprocess_error__": "Prompt plus max_tokens exceeds context"}
        return _answer_by_heading({"THE TITLE"})(user, _m)

    monkeypatch.setattr(fm, "run_vllm_inference", ScriptedEngine(reply))
    sections, books = fm.run_front_matter(_cfg(("a", book)))
    assert books.iloc[0]["status"] == "failed"
    assert "exceeds context" in books.iloc[0]["fail_reason"]
    assert sections["answer"].isna().sum() == 1


def test_answer_outside_yes_no_is_a_failure(monkeypatch, tmp_path):
    book = _write(tmp_path, "a.txt", BOOK)
    monkeypatch.setattr(fm, "run_vllm_inference", ScriptedEngine(lambda u, m: ("maybe", "stop")))
    sections, books = fm.run_front_matter(_cfg(("a", book)))
    assert sections["section_error"].str.startswith("answer not yes/no").all()
    assert books.iloc[0]["status"] == "failed"
