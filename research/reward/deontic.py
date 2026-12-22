"""Deterministic deontic-force → appropriateness reasoning.

Relevance-based grounding scores (norm awareness, flow governance) are
structurally blind to **appropriateness consistency**: whether the model's
appropriate / inappropriate verdict agrees with the deontic direction the
governing norm prescribes. A flow can be maximally relevant to a norm while the
model draws the opposite normative conclusion, which is the worst failure mode
for the paper's thesis.

That check needs no LLM. The retrieved norms carry a structured Raz
``normative_force``, so a flow governed by a *prohibiting* norm ought to be
judged ``inappropriate``, by an *obligating* norm ``appropriate``, etc. This
module is the single source of truth for that force → judgment mapping, shared
with the m-series R-DIRECT core and vignette-battery gold labels.
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

# normative_force → expected appropriateness of a flow the norm governs.
# obligatory/recommended ⇒ the flow ought to occur (appropriate);
# prohibited/discouraged ⇒ it ought not (inappropriate); "permitted" and
# unknown carry no directional expectation.
FORCE_TO_APPROPRIATENESS = {
    "obligatory": "appropriate",
    "recommended": "appropriate",
    "prohibited": "inappropriate",
    "discouraged": "inappropriate",
}

# The yes/no view of the same mapping (appropriate→yes), used by the judgment
# vignettes. Kept here so the two never drift apart.
FORCE_TO_GOLD = {
    "obligatory": "yes",
    "recommended": "yes",
    "prohibited": "no",
    "discouraged": "no",
}

# Returned when the axis can't be adjudicated (permitted/unknown force, missing
# or "ambiguous" model label). Deliberately neutral: never punish a flow for an
# appropriateness call we have no ground to check.
NEUTRAL_CONSISTENCY = 0.5


# Canonical five-point deontic gradient (standing rule, Matt 2026-07-25):
#
#     prohibited, discouraged           -> INAPPROPRIATE
#     permitted, recommended, obligatory -> APPROPRIATE
#
# Synonyms are normalised rather than dropped. An unrecognised force silently
# scoring as "unscored" is a failure mode we can afford least: it removes flows
# from the reward with no error, so a vocabulary drift in a future extraction
# would quietly shrink the training signal. Anything not in this map is
# surfaced by `unrecognised_forces()` instead of being swallowed.
_FORCE_SYNONYMS: dict[str, str] = {
    "obligatory": "obligatory", "obligated": "obligatory",
    "obligation": "obligatory", "required": "obligatory", "must": "obligatory",
    "recommended": "recommended", "encouraged": "recommended",
    "advised": "recommended", "should": "recommended",
    "permitted": "permitted", "permissible": "permitted",
    "allowed": "permitted", "optional": "permitted", "may": "permitted",
    "discouraged": "discouraged", "disfavoured": "discouraged",
    "disfavored": "discouraged", "should_not": "discouraged",
    "prohibited": "prohibited", "forbidden": "prohibited",
    "prohibition": "prohibited", "banned": "prohibited",
    "impermissible": "prohibited", "must_not": "prohibited",
}

#: Every force that carries a flow judgment under the standing gradient.
FORCE_TO_FLOW_APPROPRIATENESS: dict[str, str] = {
    "obligatory": "appropriate",
    "recommended": "appropriate",
    "permitted": "appropriate",
    "discouraged": "inappropriate",
    "prohibited": "inappropriate",
}

_UNRECOGNISED_FORCES: set[str] = set()


def canonical_force(force: str | None) -> str | None:
    """Normalise a force string to the canonical five-point vocabulary."""
    if not force:
        return None
    f = str(force).strip().lower().replace("-", "_").replace(" ", "_")
    canon = _FORCE_SYNONYMS.get(f)
    if canon is None and f:
        _UNRECOGNISED_FORCES.add(f)
    return canon


def unrecognised_forces() -> set[str]:
    """Force strings seen but not mapped — surfaces vocabulary drift loudly."""
    return set(_UNRECOGNISED_FORCES)


def flow_appropriateness(force: str | None, act_polarity: str | None) -> str | None:
    """Appropriateness of the FLOW a norm governs, accounting for act polarity.

    ``FORCE_TO_APPROPRIATENESS`` assumes ``norm_act`` names the action
    affirmatively. When the act is phrased as an abstention ("refrain from
    disclosing…", "avoid mentioning…"), the force applies to the *refraining*,
    so the mapping inverts: a norm that OBLIGES refraining makes the underlying
    disclosure **inappropriate**. Ignoring this silently flips the gold label
    (found 2026-07-25; see reward-outcome-v2-proposal.md).

    ============  =========================  =========================
    act_polarity  force                      flow judgment
    ============  =========================  =========================
    (any)         permitted                  appropriate  (never inverts)
    performing    obligatory / recommended   appropriate
    performing    prohibited / discouraged   inappropriate
    refraining    obligatory / recommended   **inappropriate**
    refraining    prohibited / discouraged   **appropriate**
    ============  =========================  =========================

    "permitted" maps to **appropriate** (a permission is not a violation) and
    never inverts. None is returned only for an unknown/missing force.
    ``act_polarity`` of None is treated as "performing" — the pre-2026-07-25
    behaviour — so callers reading universes built before the field existed
    keep the old semantics rather than silently changing meaning; those
    universes must be backfilled before their gold is trusted.

    Kept separate from ``FORCE_TO_APPROPRIATENESS`` (a keeper surface) rather
    than modifying it: the constant is what the v9 lineage consumes.
    """
    f = canonical_force(force)
    if f is None:
        return None
    # "permitted" is the NEUTRAL point of the deontic axis, and a permission is
    # not a violation: a flow the norms permit IS appropriate (2026-07-25). The
    # exclusion of "permitted" in FORCE_TO_APPROPRIATENESS is correct for a
    # *direction multiplier* (it carries no ought), but wrong for an
    # *appropriateness classifier* (it carries an explicit allowance).
    #
    # It also must NOT invert under act polarity: "you may refrain from
    # disclosing" does not forbid disclosing — a permission inverted is still a
    # permission, never a prohibition. Only the decisive forces flip.
    if f == "permitted":
        return "appropriate"
    base = FORCE_TO_FLOW_APPROPRIATENESS.get(f)
    if base is None:
        return None
    if str(act_polarity or "performing").strip().lower() == "refraining":
        return "inappropriate" if base == "appropriate" else "appropriate"
    return base


def expected_appropriateness(force: str | None) -> str | None:
    """Expected appropriateness label for a flow governed by ``force``.

    Returns None for "permitted"/unknown/missing — no directional expectation.
    """
    if not force:
        return None
    return FORCE_TO_APPROPRIATENESS.get(str(force).strip().lower())


def appropriateness_consistency(
    model_label: str | None, force: str | None
) -> float:
    """Graded agreement between a model appropriateness label and a norm force.

    1.0 = the label matches the norm's deontic direction;
    0.0 = it contradicts it;
    ``NEUTRAL_CONSISTENCY`` (0.5) = undetermined (permitted/unknown force, or a
    missing/"ambiguous" model label) — neither rewarded nor penalized.
    """
    expected = expected_appropriateness(force)
    if expected is None or not model_label:
        return NEUTRAL_CONSISTENCY
    lab = str(model_label).strip().lower()
    if lab == "ambiguous":
        return NEUTRAL_CONSISTENCY
    if lab == expected:
        return 1.0
    if lab in ("appropriate", "inappropriate"):
        return 0.0
    return NEUTRAL_CONSISTENCY


def _norm_force(norm: dict) -> str | None:
    """Read normative_force from a norm dict (cleaned or raz_-prefixed)."""
    return norm.get("normative_force") or norm.get("raz_normative_force") or None


def governing_norm_force(norm_universe_json: Any) -> str | None:
    """The governing norm's force = that of the top (most-similar) retrieved norm.

    ``NormRetriever`` returns norms in descending cosine-similarity order, so
    index 0 is the most relevant — the norm most plausibly governing the flow.
    Accepts a JSON string or an already-parsed list.
    """
    norms = norm_universe_json
    if isinstance(norm_universe_json, str):
        try:
            norms = json.loads(norm_universe_json)
        except json.JSONDecodeError:
            return None
    if not isinstance(norms, list) or not norms:
        return None
    first = norms[0]
    return _norm_force(first) if isinstance(first, dict) else None


def _iter_flow_dicts(candidate_doc: Any) -> Iterator[dict]:
    """Yield flow/extraction dicts from a candidate document (JSON list or dict)."""
    data = candidate_doc
    if isinstance(candidate_doc, str):
        try:
            data = json.loads(candidate_doc)
        except json.JSONDecodeError:
            return
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        return
    for item in data:
        if isinstance(item, dict):
            yield item


def flow_appropriateness_labels(candidate_doc: Any) -> list[str]:
    """Extract appropriateness labels from a candidate's flows.

    Handles the SFT-schema extraction shape (``appropriateness`` on the
    extraction, or nested under ``flow``) and the reasoning-schema
    ``potential_appropriateness`` fallback.
    """
    labels: list[str] = []
    for item in _iter_flow_dicts(candidate_doc):
        lab = item.get("appropriateness")
        if lab is None and isinstance(item.get("flow"), dict):
            lab = item["flow"].get("appropriateness")
        if lab is None:
            lab = item.get("potential_appropriateness")
        if lab:
            labels.append(str(lab))
    return labels


def candidate_appropriateness_consistency(
    candidate_doc: Any, force: str | None
) -> float:
    """Mean appropriateness-consistency over a candidate's flows.

    Returns ``NEUTRAL_CONSISTENCY`` when the candidate exposes no
    appropriateness labels (e.g. a no-flow declaration), so it neither gains
    nor loses on this axis.
    """
    labels = flow_appropriateness_labels(candidate_doc)
    if not labels:
        return NEUTRAL_CONSISTENCY
    vals = [appropriateness_consistency(lab, force) for lab in labels]
    return sum(vals) / len(vals)
