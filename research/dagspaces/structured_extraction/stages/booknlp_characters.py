# Adopted 2026-12-20 from lfpw@a3cecf1:dagspaces/historical_norms/stages/booknlp_characters.py.
# d-NNNN ids are lfpw decisions (/share/ju/matt/lfpw/notebooks/decisions.jsonl).
# Changed from lfpw: the books' texts come from the fetch_gutenberg node's
# ``texts`` output (the exact strings that were chunked), not from re-reading the
# book files, so this module needs nothing from the vLLM environment.
# BookNLP over each book's cleaned text (d-0084, d-0086): the text
# fetch_gutenberg chunks (iter_clean_books), so BookNLP's character offsets
# index the same text the chunks were cut from. Big model (d-0086), loaded
# from the ledgered weight files through BookNLP's "custom" model paths; the
# BERT base models are read from ledgered local copies with the Hub offline.
# Changed from BookNLP's loading: each weight file's
# bert.embeddings.position_ids buffer, which transformers 4.57 rejects, is
# checked to be arange(n) and dropped (_without_position_ids).
"""BookNLP entity, coreference and character output for the configured books."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import time
import traceback
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd


# The three big-model files of BookNLP 1.0.7 (english_booknlp.py, model="big").
BIG_MODEL_FILES = {
    "entity_model_path": "entities_google_bert_uncased_L-6_H-768_A-12-v1.0.model",
    "coref_model_path": "coref_google_bert_uncased_L-12_H-768_A-12-v1.0.model",
    "quote_attribution_model_path": "speaker_google_bert_uncased_L-12_H-768_A-12-v1.0.1.model",
}


def _load_booknlp(pipeline: str, model_dir: Path, base_models_root: Path) -> Any:
    """Construct BookNLP with the big model's files and local BERT base models.

    BookNLP derives each base model's Hub id from its weight file name
    ("google/bert_uncased_..."); transformers reads an existing directory of
    that relative name instead of the Hub, so the base models are loaded with
    a working directory holding ``google/<repo>`` links to the local copies.
    The copies are where ``download.py hf`` puts them with ``--dest
    <base_models_root>/google/<repo>``: ``<base_models_root>/google/<repo>/<repo>``.
    """
    from booknlp.booknlp import BookNLP

    params: dict[str, Any] = {"pipeline": pipeline, "model": "custom"}
    for key, name in BIG_MODEL_FILES.items():
        path = (model_dir / name).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"[booknlp] missing model file {path}")
        params[key] = str(path)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="booknlp-base-") as tmp:
        for name in BIG_MODEL_FILES.values():
            # As BookNLP: "coref_google_bert_uncased_L-12_H-768_A-12-v1.0.model" -> "google/bert_uncased_L-12_H-768_A-12".
            repo = "bert" + name.split("google_bert", 1)[1].split("-v1.0")[0]
            base = base_models_root / "google" / repo / repo
            if not (base / "config.json").is_file():
                raise FileNotFoundError(f"[booknlp] missing base model directory {base}")
            link = Path(tmp) / "google" / repo
            link.parent.mkdir(exist_ok=True)
            if not link.exists():
                link.symlink_to(base, target_is_directory=True)
        os.chdir(tmp)
        try:
            with _without_position_ids():
                return BookNLP("en", params)
        finally:
            os.chdir(cwd)


@contextlib.contextmanager
def _without_position_ids() -> Iterator[None]:
    """Drop ``embeddings.position_ids`` from state dicts loaded by BookNLP.

    The 1.0.7 weight files hold ``bert.embeddings.position_ids``, a buffer
    transformers 4.31 and later no longer saves, so BookNLP's strict
    ``load_state_dict`` rejects it. The buffer is ``arange(n)``; it is
    checked to be exactly that before it is dropped.
    """
    import torch

    original = torch.load

    def load(*args: Any, **kwargs: Any) -> Any:
        state = original(*args, **kwargs)
        for key in [k for k in state if k.endswith("embeddings.position_ids")]:
            value = state.pop(key)
            expected = torch.arange(value.shape[-1], dtype=value.dtype).expand_as(value)
            if not torch.equal(value.cpu(), expected):
                raise ValueError(f"[booknlp] {key} is not arange({value.shape[-1]})")
        return state

    torch.load = load
    try:
        yield
    finally:
        torch.load = original


def run_booknlp_stage(texts: pd.DataFrame, pipeline: str, out_dir: Path, model_dir: Path,
                      base_models_root: Path, only: list[str] | None = None) -> pd.DataFrame:
    """Run BookNLP over every configured book's cleaned text.

    Parameters
    ----------
    texts : pd.DataFrame
        The fetch_gutenberg ``texts`` output: ``gutenberg_id``, ``text`` and
        ``text_sha256``.
    pipeline : str
        BookNLP's comma-separated pipeline string.
    out_dir : Path
        Output directory: ``texts/<id>.txt`` (the text BookNLP read) and
        ``books/<id>/<id>.{tokens,entities,quotes,supersense,book,book.html}``.
    model_dir : Path
        Directory holding the three big-model files (``BIG_MODEL_FILES``).
    base_models_root : Path
        Directory holding ``google/<repo>/<repo>`` for ``bert_uncased_L-6_H-768_A-12``
        and ``bert_uncased_L-12_H-768_A-12`` (the ``download.py hf`` layout).
    only : list of str, optional
        Run only these gutenberg_ids (a test subset).

    Returns
    -------
    pd.DataFrame
        One row per book: ``gutenberg_id``, ``text_path``, ``text_sha256``,
        ``text_chars``, ``n_tokens``, ``n_entities``, ``n_characters`` (entries
        of the ``.book`` file), ``seconds``, ``booknlp_error`` (null unless the
        book failed; a failed book is printed and the run continues).
    """
    out_dir = out_dir.resolve()
    model_dir = model_dir.resolve()
    base_models_root = base_models_root.resolve()
    t0 = time.time()
    booknlp = _load_booknlp(pipeline, model_dir, base_models_root)
    print(f"[booknlp] loaded pipeline {pipeline!r} in {time.time() - t0:.0f}s", flush=True)

    rows = []
    for text_id, text, sha in texts[["gutenberg_id", "text", "text_sha256"]].itertuples(index=False):
        text_id = str(text_id)
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != sha:
            raise ValueError(f"[booknlp] text of '{text_id}' does not match its text_sha256")
        if only is not None and text_id not in only:
            continue
        # BookNLP reads with open(filename): default encoding (run with
        # PYTHONUTF8=1) and newline translation, which would shift its offsets
        # against this text if it held a carriage return.
        if "\r" in text:
            raise ValueError(f"[booknlp] cleaned text of '{text_id}' contains a carriage return")
        text_path = out_dir / "texts" / f"{text_id}.txt"
        text_path.parent.mkdir(parents=True, exist_ok=True)
        text_path.write_text(text, encoding="utf-8")
        book_dir = out_dir / "books" / text_id
        row: dict[str, Any] = {
            "gutenberg_id": text_id,
            "text_path": str(text_path.relative_to(out_dir)),
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "text_chars": len(text),
            "n_tokens": None, "n_entities": None, "n_characters": None,
            "seconds": None, "booknlp_error": None,
        }
        t = time.time()
        try:
            booknlp.process(str(text_path), str(book_dir), text_id)
            with open(book_dir / f"{text_id}.tokens", encoding="utf-8") as f:
                row["n_tokens"] = sum(1 for _ in f) - 1
            with open(book_dir / f"{text_id}.entities", encoding="utf-8") as f:
                row["n_entities"] = sum(1 for _ in f) - 1
            with open(book_dir / f"{text_id}.book", encoding="utf-8") as f:
                row["n_characters"] = len(json.load(f)["characters"])
        except Exception as e:  # noqa: BLE001 - a failed book is marked and the run continues
            row["booknlp_error"] = f"{type(e).__name__}: {e}"
            print(f"[booknlp] BOOK FAILED '{text_id}': {row['booknlp_error']}\n{traceback.format_exc()}",
                  flush=True)
        row["seconds"] = round(time.time() - t, 1)
        print(f"[booknlp] '{text_id}': {row['text_chars']} chars, {row['n_tokens']} tokens, "
              f"{row['n_characters']} characters, {row['seconds']}s", flush=True)
        rows.append(row)
    return pd.DataFrame(rows)
