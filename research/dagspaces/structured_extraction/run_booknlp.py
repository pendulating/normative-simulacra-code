# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "booknlp==1.0.7",
#     "torch==2.13.0",
#     "transformers==4.57.6",
#     "spacy==3.8.7",
#     "en-core-web-sm",
#     "pandas",
#     "pyarrow",
#     # booknlp imports pkg_resources.
#     "setuptools==80.9.0",
#     # spacy imports click, which typer (its CLI dependency) no longer requires.
#     "click==8.2.1",
# ]
# [tool.uv]
# # booknlp's setup.py requires tensorflow, which its code does not import.
# override-dependencies = ["tensorflow; sys_platform == 'never'"]
# [tool.uv.sources]
# en-core-web-sm = { url = "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl" }
# ///
# Adopted 2026-12-20 from lfpw@a3cecf1:dagspaces/historical_norms/run_booknlp.py
# (lfpw d-0084, d-0086). Changed: it reads the fetch_gutenberg node's ``texts``
# output instead of a data config, and the pipeline string is an argument.
r"""Run BookNLP (big model) over the cleaned texts a fetch_gutenberg run chunked.

BookNLP's dependencies (transformers 4.x, no tensorflow) conflict with the
vLLM environment (transformers 5.x), so this runner carries its own environment
as inline script metadata and is not a DAG stage. Run it between the fetch and
the party passes, from the project root, in UTF-8 mode:

    PYTHONUTF8=1 uv run --script research/dagspaces/structured_extraction/run_booknlp.py \
        --texts <fetch run>/outputs/fetch/texts.parquet \
        --out-dir <booknlp run dir> \
        --model-dir /scratch/$USER/zoo/models/booknlp \
        --base-models-root /scratch/$USER/zoo/models

``--model-dir`` holds the three big-model files (BIG_MODEL_FILES in
stages/booknlp_characters.py); ``--base-models-root`` holds
``google/<repo>/<repo>`` for bert_uncased_L-6_H-768_A-12 and
bert_uncased_L-12_H-768_A-12. The defaults read ``BOOKNLP_MODEL_DIR`` and
``BOOKNLP_BASE_MODELS_ROOT``.

Writes ``<out-dir>/booknlp-books.parquet`` (one row per book) beside the
per-book BookNLP files (``texts/<id>.txt``, ``books/<id>/``); pass ``<out-dir>``
to the party passes as BOOKNLP_DIR. Exits 1 if any book failed, after running
the rest.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # research/dagspaces/structured_extraction/run_booknlp.py
sys.path.insert(0, str(ROOT))


def main() -> int:
    """Parse arguments, run BookNLP over the texts, write the book table."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", required=True, type=Path, help="the fetch node's texts.parquet")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--model-dir", type=Path, default=os.environ.get("BOOKNLP_MODEL_DIR"))
    ap.add_argument("--base-models-root", type=Path, default=os.environ.get("BOOKNLP_BASE_MODELS_ROOT"))
    # BookNLP's full default pipeline (lfpw booknlp-top100.yaml).
    ap.add_argument("--pipeline", default="entity,quote,supersense,event,coref")
    ap.add_argument("--only", nargs="+", help="run only these gutenberg_ids (a test subset)")
    args = ap.parse_args()
    if sys.flags.utf8_mode != 1:
        print("[run_booknlp] run with PYTHONUTF8=1: BookNLP opens files with the default encoding",
              file=sys.stderr)
        return 2
    if args.model_dir is None or args.base_models_root is None:
        ap.error("--model-dir and --base-models-root (or BOOKNLP_MODEL_DIR, BOOKNLP_BASE_MODELS_ROOT) are required")

    import pandas as pd

    from research.dagspaces.structured_extraction.stages.booknlp_characters import run_booknlp_stage

    texts = pd.read_parquet(args.texts)
    print(f"[run_booknlp] {len(texts)} books from {args.texts}; pipeline {args.pipeline!r}", flush=True)
    books = run_booknlp_stage(texts, args.pipeline, out_dir=args.out_dir, model_dir=args.model_dir,
                              base_models_root=args.base_models_root, only=args.only)
    out = args.out_dir / "booknlp-books.parquet"
    books.to_parquet(out, index=False)
    n_failed = int(books["booknlp_error"].notna().sum())
    print(f"[run_booknlp] wrote {len(books)} books to {out}; {n_failed} FAILED", flush=True)
    return 1 if n_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
