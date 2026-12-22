"""Pydantic schemas for GRPO reward validation.

These schemas mirror the CI extraction schemas from structured_extraction/ci_schema.py
and are used by the reward functions to validate GRPO completions.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# CI information flow schemas (matches structured_extraction/ci_schema.py)
# ---------------------------------------------------------------------------

class CIReasoningEntry(BaseModel):
    original_text_snippet: str
    reasoning: str
    context_identified: str
    flow_direction: str
    potential_appropriateness: Literal["appropriate", "inappropriate", "ambiguous"]
    is_new_flow: bool


class CIReasoningList(BaseModel):
    flows: list[CIReasoningEntry] = Field(default_factory=list, max_length=10)
    has_information_exchange: bool


class InformationFlowTuple(BaseModel):
    subject: str | None = None
    sender: str
    recipient: str
    information_type: str
    transmission_principle: str


class ContextualIntegrityFlow(BaseModel):
    flow: InformationFlowTuple
    context: str
    appropriateness: Literal["appropriate", "inappropriate", "ambiguous"]
    norms_invoked: list[str] = Field(default_factory=list)
    norm_source: Literal["explicit", "implicit", "both"]
    is_new_flow: bool = False
    confidence_qual: Literal[
        "very_uncertain", "uncertain", "somewhat_certain", "certain", "very_certain"
    ]
    confidence_quant: int = Field(ge=0, le=10)


# ---------------------------------------------------------------------------
# Listwise ranking judge output schema (R-GROUND / R-CONTRAST)
# ---------------------------------------------------------------------------

class RankedCompletion(BaseModel):
    """One candidate's position in a within-group grounding ranking."""
    model_config = ConfigDict(extra="forbid")

    candidate_index: int = Field(
        ge=0,
        description="0-based index of the candidate, as numbered in the prompt",
    )
    rank: int = Field(
        ge=1,
        description="1 = best grounded in the provided norms; no ties allowed",
    )
    grounding_score: float = Field(
        ge=0.0, le=1.0,
        description="Absolute normative grounding of this candidate against "
                    "the provided norms (0=ungrounded, 1=fully grounded)",
    )


class CompletionRankingJudgment(BaseModel):
    """Listwise R_ground judge output: rank all candidate completions of the
    same passage by how well their extractions are grounded in the retrieved
    norms. Forces tie-breaking that per-candidate absolute scoring cannot —
    the May 2026 sweep showed 60% of G-completion groups received identical
    absolute R_ground (zero GRPO advantage).
    """
    model_config = ConfigDict(extra="forbid")

    # No explanation/justification field: it is never consumed, and under
    # guided decoding a required free-text field both dominates generation
    # latency and truncates the response at max_tokens (observed 2026-06-10:
    # ~100s/call and mid-array cutoffs at 1024 tokens). The ranking criteria
    # live in the prompt; emission order (rankings-first) means a trailing
    # explanation could not have served as reasoning anyway.
    rankings: list[RankedCompletion] = Field(
        description="Exactly one entry per candidate, each with a distinct rank",
    )
