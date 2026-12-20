"""Stage 2b: merge sparse label families so H1 becomes testable.

`ontology_build` keys a norm type by its exact (subject, act, condition, force)
tuple. On the full top100 corpus that gives 53,381 labels for 53,494 norms —
99.8% singletons. A label seen once cannot be matched to an SAE feature, so the
L2 level is unusable as built. This stage fixes that, and it is a **gate for
phase C**, not a refinement after it.

It reads `ontology_build`'s two outputs, merges the sparse families, and writes
the same two files back plus a traceable map. Downstream stages need no change.

What it deliberately leaves alone
---------------------------------
- **L1** is already dense (91 mentions per label).
- **L3:tp** is a fixed extraction vocabulary — 123 values at 732 mentions each.
  Clustering it would destroy resolution for no gain.

Only ``L2`` and ``L3:attr`` are sparse enough to touch, and the stage decides
that from measured density rather than from a hardcoded list.

Parents are re-derived after the merge, by modal vote over the spans. They are
never used to constrain the clustering — see ``clustering.py`` for why that
would make the stage-8 subsumption test circular.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd

from ..clustering import (
    build_cluster_map,
    cluster_quality,
    label_family,
    plan_family,
    spherical_kmeans,
)

__all__ = ["SPAN_KEY", "recompute_parents", "remap_spans", "run_ontology_cluster"]

# One passage yields an L1 and an L2 (or L3) span at identical offsets, because
# the same text carries both levels. That shared key is how a merged L2 label
# finds its context parent again.
SPAN_KEY = ["chunk_key", "char_start", "char_end", "source"]


def _embed(texts: list[str], instruction: str, cfg: Any) -> np.ndarray:
    """Encode label names with the project's embedding model.

    Qwen stays the embedding family even though the SAE subject is Gemma-4 —
    the embedder is infrastructure, not a subject
    (``project_gemma_stack_migration``). The instruction prefix follows the
    convention in ``scripts/embed_norms_and_flows.py`` (removed 2026-11-10, last present at commit 0a4724e).
    """
    try:
        from sentence_transformers import SentenceTransformer
    except OSError as exc:  # torchcodec dlopen, not a missing package
        raise RuntimeError(
            "sentence-transformers failed to import, almost certainly the "
            "torchcodec/FFmpeg dlopen. LD_LIBRARY_PATH must carry the bundled "
            "FFmpeg 7.1 libs BEFORE python starts, so it cannot be fixed from "
            "inside this process. Every SLURM launcher sources "
            "scripts/ops/activate_stage_venv.sh, which sets it. If you are running "
            "this stage by hand, export it first:\n"
            "  export LD_LIBRARY_PATH=/share/ju/matt/zoo/ffmpeg-libs/"
            "n7.1/lib:$LD_LIBRARY_PATH"
        ) from exc

    model = SentenceTransformer(str(cfg.cluster.embedder_path))
    return model.encode(
        [instruction + t for t in texts],
        batch_size=int(cfg.cluster.batch_size),
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )


def remap_spans(spans: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """Point every span at its merged label. Unmapped labels pass through."""
    if not mapping:
        return spans
    out = spans.copy()
    out["label_id"] = out["label_id"].map(lambda lid: mapping.get(lid, lid))
    return out


def recompute_parents(spans: pd.DataFrame) -> dict[str, str]:
    """Re-derive each label's parent from the spans, by modal vote.

    L2's and L3's parent is the L1 at the same span. A label that appears under
    several parents takes the most frequent one, because a tree needs exactly
    one. **L1 is the root and gets no parent** — the L0 sphere level above it
    was removed 2026-08-20.

    Returns ``label_id -> parent_id``.
    """
    parent_of_level = {"L2": "L1", "L3": "L1"}
    votes: dict[str, Counter] = defaultdict(Counter)

    for _, group in spans.groupby(SPAN_KEY, sort=False):
        by_level: dict[str, str] = {}
        for level, label_id in zip(group["level"], group["label_id"]):
            by_level.setdefault(level, label_id)
        for level, parent_level in parent_of_level.items():
            child = by_level.get(level)
            parent = by_level.get(parent_level)
            if child and parent:
                votes[child][parent] += 1

    return {
        label_id: counter.most_common(1)[0][0]
        for label_id, counter in votes.items()
        if counter
    }


def _rebuild_ontology(
    spans: pd.DataFrame,
    names: dict[str, str],
    previous: pd.DataFrame,
) -> tuple[pd.DataFrame, float]:
    """Rebuild the label table from the remapped spans.

    Mention counts come from the spans rather than from the old table, so a
    merged label's count is the sum of its members by construction.
    """
    old_names = dict(zip(previous["label_id"], previous["label_name"]))
    parents = recompute_parents(spans)

    counts = spans.groupby(["level", "label_id"]).size()
    rows: list[dict[str, Any]] = []
    for (level, label_id), n in counts.items():
        rows.append(
            {
                "label_id": label_id,
                "level": level,
                "label_name": names.get(label_id) or old_names.get(label_id, label_id),
                "parent_id": parents.get(label_id, ""),
                "n_mentions": int(n),
            }
        )
    rows.sort(key=lambda r: (str(r["level"]), -int(r["n_mentions"])))

    agreement = _parent_agreement(spans)
    return pd.DataFrame(rows), agreement


def _parent_agreement(spans: pd.DataFrame) -> float:
    """The share of child mentions that sit under the child's modal parent.

    This is the honest measure of how nested the ladder actually is. It is
    reported rather than enforced: clustering never constrains a child to its
    parent, so a low value is a real finding about the ontology, not a bug.
    """
    parent_of_level = {"L2": "L1", "L3": "L1"}
    votes: dict[str, Counter] = defaultdict(Counter)
    for _, group in spans.groupby(SPAN_KEY, sort=False):
        by_level: dict[str, str] = {}
        for level, label_id in zip(group["level"], group["label_id"]):
            by_level.setdefault(level, label_id)
        for level, parent_level in parent_of_level.items():
            child, parent = by_level.get(level), by_level.get(parent_level)
            if child and parent:
                votes[child][parent] += 1

    agree = sum(c.most_common(1)[0][1] for c in votes.values() if c)
    total = sum(sum(c.values()) for c in votes.values())
    return (agree / total) if total else 1.0


def run_ontology_cluster(
    ontology: pd.DataFrame,
    spans: pd.DataFrame,
    cfg: Any,
    output_paths: dict[str, str],
) -> dict[str, Any]:
    """Merge the sparse families and rewrite the ontology outputs."""
    ccfg = cfg.cluster
    target = float(ccfg.target_mentions_per_label)
    instructions = {str(k): str(v) for k, v in ccfg.instructions.items()}

    # Mentions come from the spans: that is what a feature can actually match.
    span_counts = Counter(spans["label_id"])
    families: dict[str, dict[str, int]] = defaultdict(dict)
    for label_id, n in span_counts.items():
        families[label_family(label_id)][label_id] = n

    plans = {
        family: plan_family(
            family,
            counts,
            target_mentions_per_label=target,
            min_labels=int(ccfg.min_labels),
        )
        for family, counts in sorted(families.items())
    }
    for plan in plans.values():
        print(
            f"[ontology_cluster] {plan.family:10s} {plan.n_labels:7d} labels, "
            f"{plan.mentions_per_label:8.2f} mentions/label -> {plan.action}"
            f" ({plan.reason})",
            flush=True,
        )

    if not bool(ccfg.enabled):
        print("[ontology_cluster] disabled; passing the ontology through", flush=True)

    mapping: dict[str, str] = {}
    names: dict[str, str] = {}
    quality: dict[str, dict[str, float]] = {}
    map_rows: list[dict[str, Any]] = []

    if bool(ccfg.enabled):
        old_names = dict(zip(ontology["label_id"], ontology["label_name"]))
        for family, plan in plans.items():
            if not plan.should_cluster:
                continue
            counts = families[family]
            label_ids = sorted(counts)
            texts = [old_names.get(lid, lid) for lid in label_ids]
            instruction = instructions.get(family, instructions.get("default", ""))

            print(
                f"[ontology_cluster] embedding {len(texts)} {family} labels",
                flush=True,
            )
            vectors = _embed(texts, instruction, cfg)
            assignments = spherical_kmeans(
                vectors, plan.k, seed=int(ccfg.seed), batch_size=int(ccfg.kmeans_batch)
            )

            family_map, family_names = build_cluster_map(
                family, label_ids, assignments, counts
            )
            # The representative is a label id; carry its display name across.
            for new_id, rep_label in family_names.items():
                names[new_id] = old_names.get(rep_label, rep_label)
            mapping.update(family_map)
            quality[family] = cluster_quality(vectors, assignments)
            for old_id, new_id in family_map.items():
                map_rows.append(
                    {
                        "family": family,
                        "old_label_id": old_id,
                        "new_label_id": new_id,
                        "old_label_name": old_names.get(old_id, ""),
                        "old_mentions": counts[old_id],
                    }
                )
            print(
                f"[ontology_cluster] {family}: {plan.n_labels} -> {plan.k} labels, "
                f"mean intra-cluster cosine "
                f"{quality[family]['mean_intra_cosine']:.3f}",
                flush=True,
            )

    new_spans = remap_spans(spans, mapping)
    new_ontology, agreement = _rebuild_ontology(new_spans, names, ontology)

    new_ontology.to_parquet(output_paths["ontology"], index=False)
    new_spans.to_parquet(output_paths["label_spans"], index=False)
    pd.DataFrame(
        map_rows
        or {
            "family": [],
            "old_label_id": [],
            "new_label_id": [],
            "old_label_name": [],
            "old_mentions": [],
        }
    ).to_parquet(output_paths["cluster_map"], index=False)

    after = (
        new_spans.groupby("level")["label_id"].agg(["nunique", "size"]).to_dict("index")
    )
    payload: dict[str, Any] = {
        "enabled": bool(ccfg.enabled),
        "target_mentions_per_label": target,
        "plans": {f: p.as_dict() for f, p in plans.items()},
        "quality": quality,
        "labels_merged": len(mapping),
        "parent_modal_agreement": agreement,
        "after": {
            level: {
                "labels": int(v["nunique"]),
                "mentions": int(v["size"]),
                "mentions_per_label": round(v["size"] / v["nunique"], 3),
            }
            for level, v in after.items()
        },
    }
    with open(output_paths["stats"], "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    _report(payload, target)
    return payload


def _report(payload: dict[str, Any], target: float) -> None:
    print(flush=True)
    print("=" * 66, flush=True)
    print("  ONTOLOGY CLUSTER", flush=True)
    print("=" * 66, flush=True)
    for level, v in sorted(payload["after"].items()):
        per = v["mentions_per_label"]
        gate = "OK " if per >= target else "LOW"
        print(
            f"  {gate} {level}: {v['labels']:7d} labels, {per:8.2f} mentions/label",
            flush=True,
        )
    print("-" * 66, flush=True)
    for family, q in payload["quality"].items():
        print(
            f"  {family:10s} intra-cluster cosine {q['mean_intra_cosine']:.3f}, "
            f"median size {q['median_cluster']:.1f}, max {q['max_cluster']}, "
            f"singletons {q['singleton_clusters']}",
            flush=True,
        )
    print(f"  labels merged:     {payload['labels_merged']}", flush=True)
    print(f"  parent agreement:  {payload['parent_modal_agreement']:.1%}", flush=True)
    print("=" * 66, flush=True)
    print(flush=True)
