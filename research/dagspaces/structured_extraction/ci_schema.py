# Adopted 2026-12-20 from lfpw@a3cecf1:dagspaces/historical_norms/ci_schema.py; it replaces
# the COLM 2026 version (tag colm-extraction-2026). "trawler" below is this repo;
# d-NNNN ids are lfpw's decisions (/share/ju/matt/lfpw/notebooks/decisions.jsonl).
# Ported from trawler@d8261d0:dagspaces/historical_norms/ci_schema.py: the
# reasoning-stage schemas (CIReasoningEntry, CIReasoningList) on 2026-10-08, the
# extraction-stage schemas (InformationFlowTuple, ContextualIntegrityFlow,
# CIExtractionResult) on 2026-10-09 (d-0044). Changes from trawler:
#   - is_new_flow renamed to novel_flow, with the user's description (d-0012,
#     d-0016); the field is required, with no default (d-0009, d-0019).
#   - CIReasoningList rejects has_information_exchange false with a non-empty
#     flows list (d-0013) and true with an empty one (d-0025), and
#     ci_reasoning_decoding_schema() builds the guided-decoding schema that makes
#     both combinations ungeneratable (d-0017).
#   - flows has no length limit (trawler: max_length=10) (d-0036).
#   - ContextualIntegrityFlow.is_new_flow renamed to novel_flow with the d-0016
#     description (d-0045); it keeps trawler's default of False, as subject and
#     norms_invoked keep theirs (d-0050).
"""Contextual Integrity (CI) reasoning- and extraction-stage schemas.

Pydantic models for the ci_reasoning and ci_extraction stage outputs, and the
JSON schema used for guided decoding in ci_reasoning.
"""

from __future__ import annotations

import copy
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

# User's wording, 2026-10-08 (d-0016).
NOVEL_FLOW_DESCRIPTION = (
    "is this informational flow rare, extraordinary, or a nascent event "
    "within the fictional society?"
)


class CIReasoningEntry(BaseModel):
    """Single reasoning entry for CI flow identification."""

    original_text_snippet: str = Field(
        ...,
        description="The exact quote from the text containing the information exchange",
    )
    reasoning: str = Field(
        ...,
        description="Detailed explanation of the context, actors, and information exchange pattern",
    )
    context_identified: str = Field(
        ...,
        description="The societal context or sphere of life (e.g., courtship, family, legal, commerce, social etiquette)",
    )
    flow_direction: str = Field(
        ...,
        description="Brief description of who transmits what information to whom",
    )
    potential_appropriateness: Literal["appropriate", "inappropriate", "ambiguous"] = Field(
        ...,
        description="Whether the information flow conforms to or violates the norms of its context",
    )
    novel_flow: bool = Field(..., description=NOVEL_FLOW_DESCRIPTION)


class CIReasoningList(BaseModel):
    """Top-level reasoning output for CI flow identification.

    The ``reasoning`` field is placed first so that guided decoding
    produces the overall assessment *before* the model commits to the
    flows list (chain-of-thought ordering).
    """

    reasoning: str = Field(
        ...,
        description=(
            "Overall reasoning about the passage. Explain what the text "
            "describes and whether it contains information exchanges between "
            "agents. If no information flows are found, explain why — e.g., "
            "the passage is purely descriptive, scene-setting, internal "
            "monologue, or action without information transfer."
        ),
    )
    flows: list[CIReasoningEntry] = Field(
        ...,
        description=(
            "Information flows identified in the text. "
            "Output an empty array [] if no information exchanges are found."
        ),
    )
    has_information_exchange: bool = Field(
        ...,
        description="Whether the text contains any exchange, disclosure, or withholding of information between agents",
    )

    @model_validator(mode="after")
    def _exchange_matches_flows(self) -> CIReasoningList:
        # d-0013: false requires an empty flows list. d-0025: true requires at
        # least one flow.
        if not self.has_information_exchange and self.flows:
            raise ValueError(
                f"has_information_exchange is false but flows has {len(self.flows)} entries (d-0013)"
            )
        if self.has_information_exchange and not self.flows:
            raise ValueError("has_information_exchange is true but flows is empty (d-0025)")
        return self


def ci_reasoning_decoding_schema() -> dict[str, Any]:
    """Return the guided-decoding JSON schema for the ci_reasoning stage.

    The schema is the union of two object schemas with the same properties
    and property order as ``CIReasoningList``: one with ``flows`` holding at
    least one item and ``has_information_exchange`` fixed to true, and one with
    ``flows`` limited to zero items and ``has_information_exchange`` fixed to
    false. ``flows`` precedes ``has_information_exchange``, so under constrained
    decoding the generated list decides the flag: false with flows (d-0013) and
    true without flows (d-0025) cannot be generated (d-0017).

    Returns
    -------
    dict
        JSON schema with top-level ``anyOf`` and the shared ``$defs``.
    """
    base = CIReasoningList.model_json_schema()
    defs = base.pop("$defs", {})

    def _branch(exchange: bool) -> dict[str, Any]:
        branch = copy.deepcopy(base)
        branch.pop("title", None)
        branch.pop("description", None)
        props = branch["properties"]
        props["has_information_exchange"]["const"] = exchange
        if exchange:
            props["flows"]["minItems"] = 1
        else:
            props["flows"]["maxItems"] = 0
        return branch

    return {"$defs": defs, "anyOf": [_branch(True), _branch(False)]}


class InformationFlowTuple(BaseModel):
    """Nissenbaum's 5-component CI information flow tuple."""

    subject: str | None = Field(
        None,
        description="The individual about whom information pertains (may be the same as sender)",
    )
    sender: str = Field(
        ...,
        description="The agent transmitting or disclosing the information",
    )
    recipient: str = Field(
        ...,
        description="The agent receiving the information",
    )
    information_type: str = Field(
        ...,
        description="The category or nature of the information exchanged (e.g., marital intentions, financial standing, personal reputation)",
    )
    transmission_principle: str = Field(
        ...,
        description="The norm or principle governing the flow (e.g., confidentiality, reciprocity, consent, entitlement, notice, need-to-know)",
    )


class ContextualIntegrityFlow(BaseModel):
    """Full CI extraction with contextual metadata."""

    flow: InformationFlowTuple
    context: str = Field(
        ...,
        description="The societal sphere or domain in which the exchange occurs (e.g., healthcare, courtship, legal, family, commerce)",
    )
    appropriateness: Literal["appropriate", "inappropriate", "ambiguous"] = Field(
        ...,
        description="Whether the flow is treated as appropriate or inappropriate within its context",
    )
    norms_invoked: list[str] = Field(
        default_factory=list,
        description="Explicit or implicit norms that govern the appropriateness of this flow",
    )
    norm_source: Literal["explicit", "implicit", "both"] = Field(
        ...,
        description="Whether the norms are stated explicitly in the text, implied, or both",
    )
    novel_flow: bool = Field(default=False, description=NOVEL_FLOW_DESCRIPTION)
    confidence_qual: Literal[
        "very_uncertain", "uncertain", "somewhat_certain", "certain", "very_certain"
    ] = Field(
        ...,
        description="Qualitative extraction confidence (5-point Likert)",
    )
    confidence_quant: int = Field(
        ...,
        ge=0,
        le=10,
        description="Numeric extraction confidence (0-10)",
    )


class CIExtractionResult(BaseModel):
    """Top-level extraction output for a single CI information flow.

    Each extraction call targets exactly one flow identified during the
    reasoning stage (rows are expanded 1:1 per flow before extraction),
    so the schema constrains output to a single flow.
    """

    flow: ContextualIntegrityFlow = Field(
        ...,
        description="The extracted contextual integrity information flow",
    )
