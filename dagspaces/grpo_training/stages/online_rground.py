"""Flow-query and listwise-ranking helpers shared by the m-series auxiliaries.

The ``OnlineRGround`` reward that once lived here was removed with the v9
stack; :mod:`.aux_scorers` (R-GROUND / R-CONTRAST) imports the three helpers
below, and several analysis scripts import ``_flow_to_query`` / ``_flatten_flow``
for retrieval-query parity with training.
"""

from __future__ import annotations

from typing import Any


def _flow_to_query(flow: dict[str, Any]) -> str:
    """Build a retrieval query from a single flow's CI tuple fields.

    Field order is part of the retrieval contract: probes.flow_to_query and
    the analysis scripts mirror it.
    """
    parts = []
    for key in (
        "sender", "recipient", "information_type",
        "context", "transmission_principle", "subject",
    ):
        val = flow.get(key, "")
        if val:
            parts.append(str(val))
    invoked = flow.get("norms_invoked", [])
    if isinstance(invoked, list):
        parts.extend(str(n) for n in invoked)
    return " ".join(parts) if parts else "information flow"


def _flatten_flow(extraction: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested flow tuple into a single dict for query building."""
    flow_tuple = extraction.get("flow", {})
    if isinstance(flow_tuple, dict):
        return {**flow_tuple, **extraction}
    return extraction


def _rankings_to_scores(
    rankings: list[dict[str, Any]],
    n_candidates: int,
    rank_weight: float = 0.5,
) -> list[float]:
    """Convert a listwise judge ranking into per-candidate scores in [0, 1].

    score_i = rank_weight * (n - rank_i) / (n - 1) + (1 - rank_weight) * grounding_i

    The rank component guarantees within-group discrimination (the judge's
    absolute scores are heavily quantized and tie); the grounding component
    keeps reward magnitudes comparable across groups, which matters for
    logging and for scale_rewards="none". With a single candidate the rank
    component is undefined, so the grounding score is used alone.

    Args:
        rankings: Entries with candidate_index, rank, grounding_score.
        n_candidates: Number of candidates the ranking covers.
        rank_weight: Blend weight of the rank component.

    Returns:
        One score per candidate index; candidates missing from the ranking
        get 0.0 (judge_ranking_batch enforces full coverage upstream).
    """
    scores = [0.0] * n_candidates
    if n_candidates <= 0:
        return scores
    for entry in rankings:
        idx = entry.get("candidate_index", -1)
        if not 0 <= idx < n_candidates:
            continue
        grounding = max(0.0, min(1.0, float(entry.get("grounding_score", 0.0))))
        if n_candidates == 1:
            scores[idx] = grounding
            continue
        rank = max(1, min(n_candidates, int(entry.get("rank", n_candidates))))
        rank_component = (n_candidates - rank) / (n_candidates - 1)
        scores[idx] = rank_weight * rank_component + (1.0 - rank_weight) * grounding
    return scores
