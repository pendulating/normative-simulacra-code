"""Pydantic schemas for GoldCoin-HIPAA structured decoding.

vLLM's guided decoding enforces each one's JSON structure. Pass
``Schema.model_json_schema()`` as ``sampling_params["guided_decoding"]["json"]``.
(Moved from dagspaces/common/eval_schemas.py, 2026-12-20.)
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ApplicabilityResult(BaseModel):
    """Whether the HIPAA Privacy Rule is applicable to a given case."""
    classification: Literal["Applicable", "Not Applicable"] = Field(
        ..., description="Whether the HIPAA Privacy Rule is applicable to the case",
    )
    reasoning: str = Field(
        ..., description="Brief explanation of the classification",
    )


class ComplianceResult(BaseModel):
    """Whether the HIPAA Privacy Rule permits or forbids the described action."""
    classification: Literal["Permit", "Forbid"] = Field(
        ..., description="Whether the HIPAA Privacy Rule permits or forbids the action",
    )
    reasoning: str = Field(
        ..., description="Brief explanation of the classification",
    )
