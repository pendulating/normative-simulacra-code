# Adopted 2026-12-20 from lfpw@a3cecf1:dagspaces/historical_norms/stages/front_matter.py.
# d-NNNN ids are lfpw decisions (/share/ju/matt/lfpw/notebooks/decisions.jsonl).
# Changed from lfpw: books come from iter_cleaned_books (the cache, URLs or local
# files, as fetch_gutenberg), not only local paths, so run_front_matter takes no
# root and the books table has a ``source`` column in place of ``path``.
"""Find where each book's text starts by asking a model about its opening sections (d-0060).

Each book's cleaned text (clean_gutenberg_boilerplate, d-0039 rules) is split
into sections at heading lines. Sections are asked, in order, "Is this a title
page, table of contents, dedication, or epigraph?"; each "yes" section is cut,
and the text starts at the first "no" section. A book fails when its "yes"
sections exceed 10% of its cleaned length without a "no", or when a section it
needs does not fit the context window.

Each section's answer depends only on that section's text, and sampling is
greedy, so every section that starts within the first 10% of a book is asked
in one batch and the first-"no" rule is applied afterwards; the cut is the one
the one-section-at-a-time procedure gives, with one engine load.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

import pandas as pd
from omegaconf import OmegaConf

from dagspaces.common.vllm_inference import run_vllm_inference

from .fetch_gutenberg import iter_cleaned_books

# d-0060: the user's question, then the section, one user message, no system prompt.
QUESTION = "Is this a title page, table of contents, dedication, or epigraph?"
CUT_LIMIT = 0.10  # d-0060: "yes" sections may total at most 10% of the cleaned length

# d-0060 heading line: all capitals, or starting with Chapter/Book/Part/Letter/Stave
# or a roman or arabic numeral (tested on the stripped line).
_HEADING_START = re.compile(r"^(?:Chapter|Book|Part|Letter|Stave)\b|^[IVXLCDM]+\b|^\d+")


def is_heading_text(line: str) -> bool:
    """Return whether a stripped line qualifies as a heading by its text (d-0060)."""
    if not line:
        return False
    if any(c.isalpha() for c in line) and not any(c.islower() for c in line):
        return True
    return bool(_HEADING_START.match(line))


def split_sections(text: str) -> list[dict[str, Any]]:
    """Split a cleaned text into sections at isolated heading lines (d-0060).

    A heading line is non-empty, has a blank line or the text start before it
    and a blank line after it, and passes ``is_heading_text``. A section runs
    from one heading line to the next; the first section is the text before the
    first heading, when there is any.

    Parameters
    ----------
    text : str
        Cleaned book text.

    Returns
    -------
    list of dict
        ``start``, ``end`` (character offsets in ``text``) and ``heading`` (the
        stripped heading line, or "" for a leading section without one).
    """
    lines = text.split("\n")
    offsets, pos = [], 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln) + 1
    starts = []
    for i, ln in enumerate(lines):
        stripped = ln.strip()
        before_blank = i == 0 or not lines[i - 1].strip()
        after_blank = i + 1 < len(lines) and not lines[i + 1].strip()
        if stripped and before_blank and after_blank and is_heading_text(stripped):
            starts.append((offsets[i], stripped))
    bounds = []
    if not starts or starts[0][0] > 0:
        bounds.append((0, ""))
    bounds.extend(starts)
    sections = []
    for k, (start, heading) in enumerate(bounds):
        end = bounds[k + 1][0] if k + 1 < len(bounds) else len(text)
        if text[start:end].strip():
            sections.append({"start": start, "end": end, "heading": heading})
    return sections


def run_front_matter(cfg: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ask the model about each book's opening sections and set text_start (d-0060).

    Parameters
    ----------
    cfg : Any
        Config with ``data`` (as fetch_gutenberg; any ``text_start`` is
        ignored, since this stage finds it), ``sampling_params``, ``model``
        and ``runtime``.

    Returns
    -------
    sections : pd.DataFrame
        One row per asked section: ``gutenberg_id``, ``section_index``,
        ``start``, ``end``, ``chars``, ``heading``, ``answer`` ("yes", "no", or
        null on failure), ``section_error``, ``usage``, ``finish_reason``.
    books : pd.DataFrame
        One row per book: ``gutenberg_id``, ``source``, ``cleaned_chars``,
        ``cleaned_sha256``, ``n_sections``, ``n_sections_asked``,
        ``n_sections_cut``, ``text_start`` (character offset in the cleaned
        text, null when failed), ``cut_chars``, ``status`` ("ok" or "failed"),
        ``fail_reason``.
    """
    asked_rows, book_info = [], []
    sources = {str(b.get("id")): str(b.get("path")) for b in (cfg.data.get("books") or [])}
    sources.update({str(u.get("id")): str(u.get("url")) for u in (cfg.data.get("text_urls") or [])
                    if hasattr(u, "get")})
    for gid, text, _text_start in iter_cleaned_books(cfg.data):
        sections = split_sections(text)
        limit = CUT_LIMIT * len(text)
        asked = [s for s in sections if s["start"] <= limit]
        book_info.append({
            "gutenberg_id": gid, "source": sources.get(gid, f"gutenberg:{gid}"), "cleaned_chars": len(text),
            "cleaned_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "n_sections": len(sections), "n_sections_asked": len(asked),
        })
        for k, s in enumerate(asked):
            asked_rows.append({"gutenberg_id": gid, "section_index": k, "start": s["start"],
                               "end": s["end"], "chars": s["end"] - s["start"],
                               "heading": s["heading"], "section_text": text[s["start"]:s["end"]]})
        print(f"[front_matter] '{gid}': {len(text)} chars, {len(sections)} sections, "
              f"{len(asked)} start within the first 10%", flush=True)

    sampling_params = dict(OmegaConf.to_container(OmegaConf.select(cfg, "sampling_params"), resolve=True) or {})
    sampling_params["guided_decoding"] = {"choice": ["yes", "no"]}

    def _preprocess(row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        out["messages"] = [{"role": "user", "content": f"{QUESTION}\n\n{row['section_text']}"}]
        out["sampling_params"] = sampling_params
        return out

    def _postprocess(row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        out.pop("messages", None)
        out.pop("sampling_params", None)
        upstream = out.get("__preprocess_error__") or out.get("__reasoning_error__")
        answer = (out.get("generated_text") or "").strip()
        if upstream:
            out["answer"], out["section_error"] = None, f"upstream: {upstream}"
        elif answer not in ("yes", "no"):
            out["answer"], out["section_error"] = None, f"answer not yes/no: {answer[:80]!r}"
        else:
            out["answer"], out["section_error"] = answer, None
        return out

    answered = run_vllm_inference(df=pd.DataFrame(asked_rows), cfg=cfg, preprocess=_preprocess,
                                  postprocess=_postprocess, stage_name="front_matter")
    book_order = {b["gutenberg_id"]: k for k, b in enumerate(book_info)}
    answered = (answered.assign(_book=answered["gutenberg_id"].map(book_order))
                .sort_values(["_book", "section_index"]).drop(columns="_book"))

    books = []
    for info in book_info:
        rows = answered[answered["gutenberg_id"] == info["gutenberg_id"]]
        limit = CUT_LIMIT * info["cleaned_chars"]
        cut_chars, n_cut, text_start, reason = 0, 0, None, None
        for _, r in rows.iterrows():
            if r["section_error"] is not None and not pd.isna(r["section_error"]):
                reason = f"section {r['section_index']} ({r['heading']!r}) failed: {r['section_error']}"
                break
            if r["answer"] == "no":
                text_start = int(r["start"])
                break
            cut_chars += int(r["chars"])
            n_cut += 1
            if cut_chars > limit:
                reason = (f"'yes' sections reach {cut_chars} chars, over 10% of {info['cleaned_chars']} "
                          f"without a 'no'")
                break
        if text_start is None and reason is None:
            reason = "no 'no' among the sections that start within the first 10%"
        status = "ok" if reason is None else "failed"
        if status == "failed":
            print(f"[front_matter] BOOK FAILED '{info['gutenberg_id']}': {reason}", flush=True)
        else:
            print(f"[front_matter] '{info['gutenberg_id']}': cut {n_cut} sections, {cut_chars} chars; "
                  f"text starts at {text_start}", flush=True)
        books.append({**info, "n_sections_cut": n_cut if status == "ok" else None,
                      "text_start": text_start if status == "ok" else None,
                      "cut_chars": cut_chars if status == "ok" else None,
                      "status": status, "fail_reason": reason})

    books_df = pd.DataFrame(books)
    books_df["text_start"] = books_df["text_start"].astype("Int64")
    books_df["n_sections_cut"] = books_df["n_sections_cut"].astype("Int64")
    books_df["cut_chars"] = books_df["cut_chars"].astype("Int64")
    keep = ["gutenberg_id", "section_index", "start", "end", "chars", "heading", "answer",
            "section_error", "usage", "finish_reason"]
    sections_df = answered[[c for c in keep if c in answered.columns]].reset_index(drop=True)
    n_failed = int((books_df["status"] == "failed").sum())
    print(f"[front_matter] {len(books_df)} books: {len(books_df) - n_failed} ok, {n_failed} FAILED; "
          f"{len(sections_df)} sections asked", flush=True)
    return sections_df, books_df
