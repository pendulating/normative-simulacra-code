"""Stage 2: build the L1-L3 ladder and locate every label in the source text.

Two outputs carry the whole labelling contract:

``ontology.parquet``
    one row per label — ``label_id``, ``level``, ``label_name``, ``parent_id``,
    ``n_mentions``. The parent links are what the stage-8 subsumption test
    scores against.

``label_spans.parquet``
    one row per (span, label) — ``chunk_key``, ``char_start``, ``char_end``,
    ``level``, ``label_id``, plus the locate method and coverage. Stage 7 joins
    this to ``token_index.parquet`` to reach the features.

    ⚠️ The join column is ``chunk_key``, never ``chunk_id``. See
    ``research/dagspaces/sae_ontology/keys.py`` — ``chunk_id`` restarts per book, and
    joining on it costs ~80% of the locate rate without raising anything.

A norm row yields two spans at the same offsets (its context and its norm type)
because one passage genuinely carries both levels. A flow row yields its context
and one L3 label per filled slot.

⚠️ There is no level above L1. The L0 "sphere" level was removed 2026-08-20 —
contextual integrity stops at the context, so L1 is the root and its
``parent_id`` is empty.

Every snippet that fails to locate is counted into ``ontology_stats.json``.
Nothing is dropped silently — see ``feedback_congruence``.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from typing import Any

import pandas as pd

from ..keys import chunk_key_series
from ..locator import LocateStats, locate_prepared, prepare_chunk
from ..ontology import (
    Ontology,
    atomise,
    build_context_vocabulary,
    flow_slot_labels,
    norm_type_label,
    OTHER,
)

__all__ = ["MIN_EXPECTED_ROWS", "run_ontology_build"]

# Preflight floors. `feedback_submitit_env_not_forwarded` records that a wrong
# corpus once slipped through silently and cost 8 GPU-hours. The top100
# extractions hold 53,494 norm rows and 90,091 flow rows; fiction-10 holds
# 10,034 and 16,200. These floors sit above fiction-10 on purpose, so pointing
# this stage at the small corpus fails loudly.
MIN_EXPECTED_ROWS = {"norms": 20_000, "flows": 30_000}


def _assert_corpus_size(name: str, df: pd.DataFrame, *, debug: bool) -> None:
    floor = MIN_EXPECTED_ROWS[name]
    if debug:
        print(f"[ontology_build] debug mode: skipping the {name} row floor", flush=True)
        return
    if len(df) < floor:
        raise ValueError(
            f"{name} corpus has {len(df)} rows, below the top100 floor of {floor}. "
            "This usually means the fiction-10 corpus was picked up instead of "
            "top100. Pass the path as a Hydra override rather than relying on "
            "an env var (feedback_submitit_env_not_forwarded), or set "
            "runtime.debug=true for a sampled run."
        )


#: Per corpus: the new-schema marker column, the error columns, and the index
#: column that is null on a carried row (no norms / no information exchange).
_NEW_SCHEMA = {
    "norms": ("norm_extraction_error",
              ("norm_extraction_error", "norm_reasoning_error", "__postprocess_error__"),
              "extracted_norm_index"),
    "flows": ("ci_extraction_error",
              ("ci_extraction_error", "ci_reasoning_error", "__postprocess_error__"),
              "ci_flow_index"),
}


def _usable_rows(name: str, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int] | None]:
    """Drop the rows of a new-schema extraction that are not extracted norms/flows.

    The lfpw-ported norm/flow extraction stages keep failed calls and flagged
    rows (an error column set) and one carried row per chunk with nothing to
    extract (null index column), all with null label columns. Counting them
    would let a failed run pass the row floor and inflate the ``empty`` locate
    count. Old-schema frames (no marker column) are returned unchanged with
    ``None`` counts.
    """
    marker, error_cols, index_col = _NEW_SCHEMA[name]
    if marker not in df.columns:
        return df, None
    error = pd.Series(False, index=df.index)
    for col in error_cols:
        if col in df.columns:
            error |= df[col].notna()
    carried = (df[index_col].isna() & ~error) if index_col in df.columns else error & False
    counts = {
        "rows_in": int(len(df)),
        "error_rows_dropped": int(error.sum()),
        "carried_rows_dropped": int(carried.sum()),
    }
    print(
        f"[ontology_build] {name}: new extraction schema, dropped "
        f"{counts['error_rows_dropped']} error/flagged rows and "
        f"{counts['carried_rows_dropped']} carried rows of {len(df)}",
        flush=True,
    )
    return df[~(error | carried)].reset_index(drop=True), counts


def _primary_atom(value: object, vocab: set[str]) -> str:
    """The one L1 atom that represents a context string.

    A string can hold several atoms. The first that is in the vocabulary wins,
    so ``family / social etiquette`` lands under ``family``. A string with no
    in-vocabulary atom lands in `OTHER`, and that share is reported.
    """
    for atom in atomise(value):
        if atom in vocab:
            return atom
    return OTHER


def run_ontology_build(
    norms: pd.DataFrame,
    flows: pd.DataFrame,
    cfg: Any,
    output_paths: dict[str, str],
) -> dict[str, Any]:
    """Build the ladder, locate the spans, and write the three outputs."""
    onto_cfg = cfg.ontology
    debug = bool(getattr(cfg.runtime, "debug", False))

    norms, norms_dropped = _usable_rows("norms", norms)
    flows, flows_dropped = _usable_rows("flows", flows)

    _assert_corpus_size("norms", norms, debug=debug)
    _assert_corpus_size("flows", flows, debug=debug)

    coverage_floor = float(onto_cfg.locator_coverage_floor)

    # ---- L1 vocabulary, from both context fields together -----------------
    vocab, atom_counts, achieved = build_context_vocabulary(
        list(norms.get("raz_context", pd.Series(dtype=object)))
        + list(flows.get("ci_context", pd.Series(dtype=object))),
        coverage=float(onto_cfg.context_coverage),
        max_size=int(onto_cfg.context_max_size),
    )
    vocab_set = set(vocab)
    print(
        f"[ontology_build] L1 vocabulary: {len(vocab)} atoms covering "
        f"{achieved:.1%} of {sum(atom_counts.values())} mentions",
        flush=True,
    )

    ontology = Ontology()
    parent_votes: dict[str, Counter] = {}
    spans: list[dict[str, Any]] = []
    stats = {
        "norms": LocateStats(),
        "flows": LocateStats(),
    }

    def _vote(child: str, parent: str) -> None:
        if child and parent:
            parent_votes.setdefault(child, Counter())[parent] += 1

    # ---- norms -------------------------------------------------------------
    _walk_rows(
        norms,
        text_col="article_text",
        snippet_col="norm_snippet",
        context_col="raz_context",
        source="norm",
        vocab=vocab_set,
        coverage_floor=coverage_floor,
        ontology=ontology,
        vote=_vote,
        spans=spans,
        stats=stats["norms"],
        extra_labels=lambda row: [norm_type_label(row)],
    )

    # ---- flows -------------------------------------------------------------
    _walk_rows(
        flows,
        text_col="article_text",
        snippet_col="ci_flow_snippet",
        context_col="ci_context",
        source="flow",
        vocab=vocab_set,
        coverage_floor=coverage_floor,
        ontology=ontology,
        vote=_vote,
        spans=spans,
        stats=stats["flows"],
        extra_labels=flow_slot_labels,
    )

    ontology.resolve_parents(parent_votes)

    # ---- write -------------------------------------------------------------
    onto_df = pd.DataFrame(ontology.to_rows())
    spans_df = pd.DataFrame(spans)
    onto_df.to_parquet(output_paths["ontology"], index=False)
    spans_df.to_parquet(output_paths["label_spans"], index=False)

    level_sizes = ontology.level_sizes()
    other_share = 0.0
    if len(spans_df):
        l1 = spans_df[spans_df["level"] == "L1"]
        if len(l1):
            other_share = float((l1["label_id"] == f"L1:{OTHER}").mean())

    # Mentions per label is the number that says whether a level is usable.
    # A level whose labels each appear about once cannot be matched to an SAE
    # feature: there is no repeated firing pattern to match against. Phase B
    # keys L2 by the exact norm tuple with no clustering, so L2 is expected to
    # sit near 1.0 here — that is precisely what the phase-D clustering must
    # fix, and it is reported rather than hidden.
    spans_per_level = (
        spans_df["level"].value_counts().to_dict() if len(spans_df) else {}
    )
    mentions_per_label = {
        level: (spans_per_level.get(level, 0) / size) if size else 0.0
        for level, size in level_sizes.items()
    }

    payload: dict[str, Any] = {
        "level_sizes": level_sizes,
        "spans_per_level": {k: int(v) for k, v in spans_per_level.items()},
        "mentions_per_label": mentions_per_label,
        "n_spans": int(len(spans_df)),
        "l1_vocabulary_size": len(vocab),
        "l1_vocabulary_coverage": achieved,
        "l1_other_share": other_share,
        "parent_modal_agreement": ontology.stats.get("parent_modal_agreement"),
        "locator": {name: s.as_dict() for name, s in stats.items()},
        "cluster_tail": bool(onto_cfg.cluster_tail),
    }
    # Only new-schema inputs drop rows; old-schema stats stay byte-identical.
    dropped = {k: v for k, v in (("norms", norms_dropped), ("flows", flows_dropped)) if v}
    if dropped:
        payload["rows_dropped_before_build"] = dropped
    with open(output_paths["stats"], "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    _report(payload)
    return payload


def _walk_rows(
    df: pd.DataFrame,
    *,
    text_col: str,
    snippet_col: str,
    context_col: str,
    source: str,
    vocab: set[str],
    coverage_floor: float,
    ontology: Ontology,
    vote: Any,
    spans: list[dict[str, Any]],
    stats: LocateStats,
    extra_labels: Any,
) -> None:
    """Locate every snippet in one corpus and emit its label spans.

    Rows are grouped by chunk so each chunk is folded once. Folding is the
    expensive half of a locate, and the top100 corpus averages several labelled
    rows per chunk.
    """
    missing = [c for c in (text_col, snippet_col) if c not in df.columns]
    if missing:
        raise KeyError(f"{source} corpus is missing columns: {missing}")

    # ⚠️ Group on the COMPOSITE key. `chunk_id` restarts per book, so grouping
    # on it alone would fold one book's text and then match every other book's
    # snippets against it. See keys.py for the measured cost.
    df = df.assign(chunk_key=chunk_key_series(df))
    n_groups = df["chunk_key"].nunique()
    print(
        f"[ontology_build] {source}: {len(df)} rows over {n_groups} chunks",
        flush=True,
    )

    for _, group in df.groupby("chunk_key", sort=False):
        chunk_text = str(group.iloc[0][text_col] or "")
        if not chunk_text:
            stats.empty += len(group)
            continue
        prepared = prepare_chunk(chunk_text)
        first = group.iloc[0]
        key = first["chunk_key"]
        chunk_id = first.get("chunk_id", "")
        gutenberg_id = first.get("gutenberg_id", "")
        book = first.get("book_title", "")

        for row in group.to_dict("records"):
            snippet = str(row.get(snippet_col) or "")
            if not snippet.strip():
                stats.empty += 1
                continue

            hit = locate_prepared(prepared, snippet, coverage_floor=coverage_floor)
            stats.record(hit)
            if hit is None:
                continue

            atom = _primary_atom(row.get(context_col), vocab)
            l1 = f"L1:{atom}"
            ontology.add(l1, "L1", atom)

            emit = [("L1", l1)]
            for label_id, name in extra_labels(row):
                if not label_id:
                    continue
                level = label_id.split(":", 1)[0]
                ontology.add(label_id, level, name, parent_id=l1)
                vote(label_id, l1)
                emit.append((level, label_id))

            for level, label_id in emit:
                spans.append(
                    {
                        "chunk_key": key,
                        "gutenberg_id": gutenberg_id,
                        "chunk_id": chunk_id,
                        "book_title": book,
                        "source": source,
                        "level": level,
                        "label_id": label_id,
                        "char_start": hit.start,
                        "char_end": hit.end,
                        "locate_method": hit.method,
                        "locate_coverage": hit.coverage,
                    }
                )


def _report(payload: dict[str, Any]) -> None:
    print(flush=True)
    print("=" * 60, flush=True)
    print("  ONTOLOGY BUILD", flush=True)
    print("=" * 60, flush=True)
    for level, size in sorted(payload["level_sizes"].items()):
        per_label = payload["mentions_per_label"].get(level, 0.0)
        warn = "  <-- too sparse to match features" if 0 < per_label < 2 else ""
        print(
            f"  {level}: {size} labels, {per_label:.1f} mentions/label{warn}",
            flush=True,
        )
    print(f"  spans:              {payload['n_spans']}", flush=True)
    print(
        f"  L1 vocabulary:      {payload['l1_vocabulary_size']} atoms "
        f"({payload['l1_vocabulary_coverage']:.1%} of mentions)",
        flush=True,
    )
    print(f"  L1 'other' share:   {payload['l1_other_share']:.1%}", flush=True)
    agreement = payload.get("parent_modal_agreement")
    if agreement is not None:
        print(f"  parent agreement:   {agreement:.1%}", flush=True)
    print("-" * 60, flush=True)
    for name, s in payload["locator"].items():
        print(
            f"  {name:6s} located {s['located']}/{s['total']} "
            f"({s['locate_rate']:.1%}) — exact {s['exact']}, "
            f"canonical {s['canonical']}, fuzzy {s['fuzzy']}, "
            f"MISSED {s['missed']}, empty {s['empty']}",
            flush=True,
        )
    print("=" * 60, flush=True)
    print(flush=True)
