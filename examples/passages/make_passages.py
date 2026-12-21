"""Make the example passage table from Project Gutenberg plain-text files.

Usage (from the repo root; RAW_DIR holds <id>.txt, e.g. the raw/ folder of the
Gutenberg cache, dagspaces/common/gutenberg):

    python examples/passages/make_passages.py RAW_DIR

It writes examples/passages/passages.parquet and passages.csv: one row per book
of BOOKS, the opening of the book from its first line below, about 600-900
characters, cut at a sentence end.
"""

from __future__ import annotations

import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

#: (Gutenberg ebook id, title, author, the first words of the passage)
BOOKS = [
    (1342, "Pride and Prejudice", "Jane Austen", "It is a truth universally acknowledged"),
    (2701, "Moby Dick; Or, The Whale", "Herman Melville", "Call me Ishmael."),
    (11, "Alice's Adventures in Wonderland", "Lewis Carroll", "Alice was beginning to get very tired"),
    (1661, "The Adventures of Sherlock Holmes", "Arthur Conan Doyle", "To Sherlock Holmes she is always"),
    (98, "A Tale of Two Cities", "Charles Dickens", "It was the best of times"),
    (1400, "Great Expectations", "Charles Dickens", "My father’s family name being Pirrip"),
    (1260, "Jane Eyre: An Autobiography", "Charlotte Brontë", "There was no possibility of taking a walk"),
    (120, "Treasure Island", "Robert Louis Stevenson", "Squire Trelawney, Dr. Livesey"),
    (84, "Frankenstein; Or, The Modern Prometheus", "Mary Wollstonecraft Shelley",
     "You will rejoice to hear that no disaster"),
    (103, "Around the World in Eighty Days", "Jules Verne", "Mr. Phileas Fogg lived, in 1872"),
]
MIN_CHARS, MAX_CHARS = 600, 900


def passage(text: str, start: str) -> str:
    """The text from ``start`` on: whole paragraphs, unwrapped, about MIN-MAX chars."""
    i = text.index(start)
    paragraphs = re.split(r"\n\s*\n", text[i:])
    out = ""
    for para in paragraphs:
        para = " ".join(para.split()).replace("_", "")
        out = f"{out}\n\n{para}" if out else para
        if len(out) >= MIN_CHARS:
            break
    if len(out) > MAX_CHARS:
        ends = [m.end() for m in re.finditer(r"[.!?][”’\"]?(?=\s)", out[:MAX_CHARS])]
        ends = [e for e in ends if e >= MIN_CHARS // 2]
        out = out[: ends[-1]] if ends else out[:MAX_CHARS]
    return out.strip()


def main(raw_dir: str) -> None:
    rows = []
    for book_id, title, author, start in BOOKS:
        with open(os.path.join(raw_dir, f"{book_id}.txt"), encoding="utf-8") as fh:
            text = fh.read()
        rows.append({
            "sample_id": f"pg{book_id}",
            "book_id": book_id,
            "title": title,
            "author": author,
            "source_url": f"https://www.gutenberg.org/ebooks/{book_id}",
            "text": passage(text, start),
        })
    df = pd.DataFrame(rows)
    df.to_parquet(os.path.join(HERE, "passages.parquet"), index=False)
    df.to_csv(os.path.join(HERE, "passages.csv"), index=False)
    print(df[["sample_id", "title"]].assign(chars=df["text"].str.len()).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
