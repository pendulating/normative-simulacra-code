"""BookNLP stage bookkeeping with BookNLP itself faked (the real one needs its own env)."""

from __future__ import annotations

import hashlib
import json
import py_compile
from pathlib import Path

import pandas as pd
import pytest

from dagspaces.structured_extraction.stages import booknlp_characters as bk


class _FakeBookNLP:
    def process(self, text_path, out_dir, text_id):
        if "FAIL" in Path(text_path).read_text(encoding="utf-8"):
            raise RuntimeError("boom")
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{text_id}.tokens").write_text("h\na\nb\n", encoding="utf-8")
        (out / f"{text_id}.entities").write_text("h\ne\n", encoding="utf-8")
        (out / f"{text_id}.book").write_text(json.dumps({"characters": [{}, {}]}), encoding="utf-8")


def _texts(*pairs):
    return pd.DataFrame([{"gutenberg_id": i, "text": t,
                          "text_sha256": hashlib.sha256(t.encode("utf-8")).hexdigest()} for i, t in pairs])


def test_writes_texts_and_marks_failed_books(monkeypatch, tmp_path):
    monkeypatch.setattr(bk, "_load_booknlp", lambda *a: _FakeBookNLP())
    out = bk.run_booknlp_stage(_texts(("a", "Some text."), ("b", "FAIL here.")), "entity",
                               tmp_path / "run", tmp_path, tmp_path).set_index("gutenberg_id")
    assert (tmp_path / "run" / "texts" / "a.txt").read_text(encoding="utf-8") == "Some text."
    assert out.loc["a", "n_tokens"] == 2 and out.loc["a", "n_characters"] == 2
    assert pd.isna(out.loc["a", "booknlp_error"])
    assert out.loc["b", "booknlp_error"] == "RuntimeError: boom"


def test_text_not_matching_its_hash_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(bk, "_load_booknlp", lambda *a: _FakeBookNLP())
    texts = _texts(("a", "Some text."))
    texts.loc[0, "text"] = "Edited text."
    with pytest.raises(ValueError, match="text_sha256"):
        bk.run_booknlp_stage(texts, "entity", tmp_path / "run", tmp_path, tmp_path)


def test_runner_script_compiles():
    py_compile.compile(str(Path(bk.__file__).parents[1] / "run_booknlp.py"), doraise=True)
