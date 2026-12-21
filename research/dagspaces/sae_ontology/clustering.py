"""Merge label families that are too sparse to match an SAE feature.

Phase B measured the problem on the full top100 corpus:

    family    distinct labels   mentions/label   singletons
    L2             53,381            1.00           99.8%
    L3:attr        70,605            1.28           ~94%
    L3:tp             123          732.4             0%

A label that appears once has no repeated firing pattern, so the per-feature F1
in the design's section 6 cannot separate it from noise. **H1 is untestable at
L2 until norm types are merged.** That is why this step gates phase C.

``L3:tp`` is the counter-example that shapes the design. Transmission principle
comes from a fixed extraction vocabulary — 123 values, 732 mentions each — so it
is already dense and clustering it would only destroy resolution. Sparsity is a
property of a **label family**, not of a level. So every family is measured, and
only the sparse ones are touched.

Two choices worth knowing about
-------------------------------

**Clustering is global, never constrained inside the L1 parent.** Bucketing
norms by context first would make the ladder nested by construction, and the
stage-8 subsumption test would then be measuring its own assumption. Nesting has
to stay an observed property. Parents are re-derived afterwards by modal vote,
and the agreement rate is reported as the honest measure of how nested the
result actually is.

**Spherical k-means, not HDBSCAN.** ``scripts/recluster_norms_qwen3emb.py`` (removed
2026-11-10, last present at commit 3c6d3a7) used HDBSCAN, which is right for finding dense norm themes. It is wrong here for two
reasons: it leaves noise points unassigned, and every unassigned point stays a
singleton — the exact condition this step exists to remove — and it gives no way
to target a mentions-per-label figure. K-means on unit-normalised embeddings is
cosine clustering with a directly chosen ``k``.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

__all__ = [
    "ClusterPlan",
    "build_cluster_map",
    "cluster_quality",
    "label_family",
    "plan_family",
    "spherical_kmeans",
]


def label_family(label_id: str) -> str:
    """The family a label belongs to: everything before its final slug.

    ``L2:a_gentleman_disclose...``   -> ``L2``
    ``L3:attr:location_and_movements`` -> ``L3:attr``
    ``L3:tp:discretion``            -> ``L3:tp``

    Families are the unit of clustering because sparsity differs sharply
    between them — see this module's docstring.
    """
    parts = label_id.split(":")
    if len(parts) <= 1:
        return label_id
    return ":".join(parts[:-1])


@dataclass
class ClusterPlan:
    """What to do with one label family, and why."""

    family: str
    n_labels: int
    n_mentions: int
    mentions_per_label: float
    k: int | None
    action: str  # "cluster" | "skip_dense" | "skip_small" | "skip_no_gain"
    reason: str

    @property
    def should_cluster(self) -> bool:
        return self.action == "cluster"

    def as_dict(self) -> dict[str, object]:
        return {
            "family": self.family,
            "n_labels": self.n_labels,
            "n_mentions": self.n_mentions,
            "mentions_per_label": round(self.mentions_per_label, 3),
            "k": self.k,
            "action": self.action,
            "reason": self.reason,
        }


def plan_family(
    family: str,
    counts: Mapping[str, int],
    *,
    target_mentions_per_label: float,
    min_labels: int = 50,
) -> ClusterPlan:
    """Decide whether a family needs clustering, and to how many clusters.

    ``k = floor(n_mentions / target)``, so the result reaches **at least** the
    target density. ``ceil`` is the trap here and the first version used it: it
    guarantees ``n_mentions / k <= target``, which lands just *under* the gate.
    Measured on the phase-B smoke ontology — 3,996 L2 mentions at target 5 gave
    ``ceil`` k=800 and 4.995 mentions per label, and the stage's own gate
    printed ``LOW``. ``floor`` gives k=799 and 5.001.

    A family is left alone when it is already dense enough, or when it holds too
    few labels for clustering to be meaningful.

    There is deliberately no "k is not below the label count" guard. With
    ``floor`` it cannot happen: ``per_label < target`` implies
    ``n_mentions / target < n_labels``, so ``floor(n_mentions / target) <
    n_labels`` always. A branch that cannot fire is worse than no branch.
    """
    n_labels = len(counts)
    n_mentions = sum(counts.values())
    per_label = (n_mentions / n_labels) if n_labels else 0.0

    def _plan(k, action, reason):
        return ClusterPlan(
            family=family,
            n_labels=n_labels,
            n_mentions=n_mentions,
            mentions_per_label=per_label,
            k=k,
            action=action,
            reason=reason,
        )

    if n_labels < min_labels:
        return _plan(None, "skip_small", f"only {n_labels} labels (< {min_labels})")
    if per_label >= target_mentions_per_label:
        return _plan(
            None,
            "skip_dense",
            f"already {per_label:.1f} mentions/label (>= {target_mentions_per_label})",
        )

    k = max(1, math.floor(n_mentions / target_mentions_per_label))
    return _plan(
        k,
        "cluster",
        f"{per_label:.2f} -> {n_mentions / k:.2f} mentions/label",
    )


def spherical_kmeans(
    vectors: np.ndarray,
    k: int,
    *,
    seed: int = 42,
    batch_size: int = 4096,
    max_iter: int = 100,
) -> np.ndarray:
    """Cluster unit-normalised embeddings by cosine similarity.

    On unit vectors, euclidean distance is a monotone function of cosine
    distance, so k-means on normalised rows is spherical k-means. Vectors are
    re-normalised here rather than assumed, because a caller that forgets makes
    the result silently wrong rather than obviously wrong.

    Returns one cluster index per row.
    """
    from sklearn.cluster import MiniBatchKMeans

    if k <= 0:
        raise ValueError("k must be positive")
    if k > len(vectors):
        raise ValueError(f"k={k} exceeds the {len(vectors)} vectors to cluster")
    if k == 1:
        return np.zeros(len(vectors), dtype=np.int64)

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = vectors / norms

    model = MiniBatchKMeans(
        n_clusters=k,
        random_state=seed,
        batch_size=min(batch_size, len(unit)),
        max_iter=max_iter,
        n_init=3,
    )
    return model.fit_predict(unit).astype(np.int64)


def build_cluster_map(
    family: str,
    label_ids: Sequence[str],
    assignments: Sequence[int],
    counts: Mapping[str, int],
) -> tuple[dict[str, str], dict[str, str]]:
    """Turn cluster indices into an old-label -> new-label mapping.

    The new label takes its display name from its **most-mentioned member**, so
    a merged norm type reads as the commonest way the corpus phrased it rather
    than as an opaque cluster number. Ties break on the label id, so the result
    does not depend on row order.

    Returns ``(old_to_new, new_to_name)``.
    """
    members: dict[int, list[str]] = defaultdict(list)
    for label_id, cluster in zip(label_ids, assignments):
        members[int(cluster)].append(label_id)

    old_to_new: dict[str, str] = {}
    new_to_name: dict[str, str] = {}
    for cluster in sorted(members):
        group = members[cluster]
        new_id = f"{family}:c{cluster:06d}"
        representative = max(group, key=lambda lid: (counts.get(lid, 0), lid))
        new_to_name[new_id] = representative
        for label_id in group:
            old_to_new[label_id] = new_id
    return old_to_new, new_to_name


def cluster_quality(
    vectors: np.ndarray, assignments: Sequence[int]
) -> dict[str, float]:
    """Measure how tight the clusters are, so quality is reported not assumed.

    ``mean_intra_cosine`` is the average cosine between a member and its own
    cluster centroid. A value near 1.0 means the merged labels really were
    paraphrases of each other. A low value means k was pushed too far and
    unrelated norms got merged to hit the density target — which would corrupt
    the level and must be visible.
    """
    if len(vectors) == 0:
        return {"mean_intra_cosine": 0.0, "singleton_clusters": 0, "max_cluster": 0}

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = vectors / norms
    assignments = np.asarray(assignments)

    sims: list[float] = []
    sizes: Counter[int] = Counter(assignments.tolist())
    for cluster, size in sizes.items():
        rows = unit[assignments == cluster]
        centroid = rows.mean(axis=0)
        norm = np.linalg.norm(centroid)
        if norm == 0:
            continue
        centroid = centroid / norm
        sims.extend((rows @ centroid).tolist())

    size_values = sorted(sizes.values(), reverse=True)
    return {
        "mean_intra_cosine": float(np.mean(sims)) if sims else 0.0,
        "n_clusters": len(sizes),
        "singleton_clusters": sum(1 for s in size_values if s == 1),
        "max_cluster": size_values[0] if size_values else 0,
        "median_cluster": float(np.median(size_values)) if size_values else 0.0,
    }
