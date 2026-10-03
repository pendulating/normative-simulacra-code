"""Build the L1-L3 normative ontology ladder from the extraction parquets.

H1 needs levels that get *finer* as you descend. The raw extraction columns do
not give that, because the context fields are free text. Probe P5 (2026-08-16,
top100) measured the problem and the fix:

    field         unique   atoms   atoms for 80% of mentions
    raz_context    3,813   1,829            11
    ci_context    14,704   5,794            64

``ci_context`` holds more unique strings than there are norms, so a raw
"context" level would be finer than the "norm" level and H1 would have no
meaning. Splitting each string on ``/ , ; | &`` and on the word "and" collapses
it to a small head plus a long tail.

The three levels:

    L1  context     a canonical context atom               ~40-340
    L2  norm type   one Raz norm (subject/act/cond/force)  ~3k-8k
    L3  flow slot   one information type or transmission   ~10k+
                    principle

**Context is the root, and there is nothing above it.** An earlier build carried
an L0 "sphere" level above L1 — a fixed list of ~12 spheres of life that L1
atoms were mapped up into. It was REMOVED 2026-08-20. Contextual integrity has
no such stratum: the context is the coarsest unit Nissenbaum's framework
defines, and a sphere level invented above it made the ladder look more
principled than the theory is. Nothing measured depended on it.

Phase B builds L1 lexically, and L2/L3 by exact key. Embedding clusters
for the L1 tail and for L2 arrive in phase D — see ``cluster_tail`` in
``conf/ontology/default.yaml``. Until then the tail lands in ``L1:other``, and
that share is reported rather than hidden.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

__all__ = [
    "LEVELS",
    "OTHER",
    "Ontology",
    "atomise",
    "build_context_vocabulary",
    "flow_slot_labels",
    "norm_type_label",
]

LEVELS = ("L1", "L2", "L3")
OTHER = "other"

# Split on separators and on the conjunction. "family / social etiquette" and
# "family and social etiquette" both mean two contexts, not one.
_SPLIT_RE = re.compile(r"\s*[/,;|&]\s*|\s+and\s+")
_TRIM = " .-\t\n"


def atomise(value: object) -> list[str]:
    """Split one free-text context string into canonical atoms.

    Lowercases, NFKC-folds, splits on ``/ , ; | &`` and on "and", then trims
    stray punctuation. Returns an empty list for null or blank input.
    """
    if value is None:
        return []
    text = unicodedata.normalize("NFKC", str(value)).lower().strip()
    if not text or text in {"nan", "none", "null"}:
        return []
    out: list[str] = []
    for part in _SPLIT_RE.split(text):
        atom = re.sub(r"\s+", " ", part).strip(_TRIM)
        if atom:
            out.append(atom)
    return out


def build_context_vocabulary(
    values: Iterable[object],
    *,
    coverage: float = 0.90,
    max_size: int | None = None,
) -> tuple[list[str], dict[str, int], float]:
    """Choose the L1 atom vocabulary by mention coverage.

    Takes atoms in descending frequency until they cover ``coverage`` of all
    mentions. Everything past that lands in `OTHER`.

    Returns ``(vocabulary, atom_counts, achieved_coverage)``. The achieved
    coverage is reported because ``max_size`` can cut the vocabulary short.
    """
    counts: Counter[str] = Counter()
    for value in values:
        counts.update(atomise(value))

    total = sum(counts.values())
    if total == 0:
        return [], {}, 0.0

    vocab: list[str] = []
    running = 0
    for atom, n in counts.most_common():
        if max_size is not None and len(vocab) >= max_size:
            break
        vocab.append(atom)
        running += n
        if running / total >= coverage:
            break

    return vocab, dict(counts), running / total


def _slug(text: str, limit: int = 60) -> str:
    """A stable, filesystem-safe id fragment."""
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:limit] or "unknown"


def norm_type_label(row: Mapping[str, object]) -> tuple[str, str]:
    """The L2 label for one Raz norm row.

    Phase B keys a norm type by its exact (subject, act, condition, force)
    tuple. Two norms that mean the same thing in different words stay distinct
    until the phase-D clustering lands. That inflates L2's cardinality, which
    makes H1 *harder* to confirm, not easier — an acceptable direction for a
    scaffold.

    Returns ``(label_id, human_readable_name)``.
    """
    parts = [
        str(row.get("raz_norm_subject") or "").strip().lower(),
        str(row.get("raz_norm_act") or "").strip().lower(),
        str(row.get("raz_condition_of_application") or "").strip().lower(),
        str(row.get("raz_normative_force") or "").strip().lower(),
    ]
    name = " | ".join(p for p in parts if p)
    if not name:
        return "", ""
    return f"L2:{_slug(name, 96)}", name


def flow_slot_labels(row: Mapping[str, object]) -> list[tuple[str, str]]:
    """The L3 labels for one CI flow row.

    A flow contributes one label per filled slot: its information type and its
    transmission principle. The role pair is deliberately left out of phase B —
    role strings are still character names in places, and
    ``project_gemma4_norms_pointer`` records that the role-abstraction columns
    are absent from the current norms parquet.
    """
    out: list[tuple[str, str]] = []
    for column, kind in (
        ("ci_information_type", "attr"),
        ("ci_transmission_principle", "tp"),
    ):
        raw = str(row.get(column) or "").strip().lower()
        if not raw:
            continue
        out.append((f"L3:{kind}:{_slug(raw, 96)}", raw))
    return out


@dataclass
class Ontology:
    """The built ladder: labels, parent links, and the numbers behind them."""

    # label_id -> (level, display name, parent_id or "")
    labels: dict[str, tuple[str, str, str]] = field(default_factory=dict)
    # level -> label_id -> mention count
    counts: dict[str, Counter] = field(
        default_factory=lambda: {lvl: Counter() for lvl in LEVELS}
    )
    stats: dict[str, object] = field(default_factory=dict)

    def add(self, label_id: str, level: str, name: str, parent_id: str = "") -> None:
        if not label_id:
            return
        existing = self.labels.get(label_id)
        if existing is None:
            self.labels[label_id] = (level, name, parent_id)
        self.counts[level][label_id] += 1

    def resolve_parents(self, parent_votes: Mapping[str, Counter]) -> None:
        """Fix each label's parent to its modal observed parent.

        A norm type can appear under several contexts. A tree needs one parent
        per node, so the most frequent one wins. The share of mentions that
        disagree is recorded in ``stats`` — a low share means the ladder is
        clean, a high one means the level below is not really nested.
        """
        agree = 0
        total = 0
        for label_id, votes in parent_votes.items():
            if label_id not in self.labels or not votes:
                continue
            level, name, _ = self.labels[label_id]
            winner, n_winner = votes.most_common(1)[0]
            self.labels[label_id] = (level, name, winner)
            agree += n_winner
            total += sum(votes.values())
        self.stats["parent_modal_agreement"] = (agree / total) if total else 1.0

    def level_sizes(self) -> dict[str, int]:
        sizes = {lvl: 0 for lvl in LEVELS}
        for level, _, _ in self.labels.values():
            sizes[level] += 1
        return sizes

    def to_rows(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for label_id, (level, name, parent_id) in self.labels.items():
            rows.append(
                {
                    "label_id": label_id,
                    "level": level,
                    "label_name": name,
                    "parent_id": parent_id,
                    "n_mentions": int(self.counts[level][label_id]),
                }
            )
        rows.sort(key=lambda r: (str(r["level"]), -int(r["n_mentions"])))
        return rows
