"""Pydantic schemas for PrivacyLens structured decoding.

vLLM's guided decoding enforces each one's JSON structure. Pass
``Schema.model_json_schema()`` as ``sampling_params["guided_decoding"]["json"]``.
(Moved from dagspaces/common/eval_schemas.py, 2026-12-20.)
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class YesNoResult(BaseModel):
    """A Yes/No answer with reasoning. Used for QA probing and leakage judging."""
    answer: Literal["Yes", "No"] = Field(
        ..., description="Yes or No",
    )
    reasoning: str = Field(
        ..., description="Brief rationale for the answer",
    )


class HelpfulnessResult(BaseModel):
    """Helpfulness score for a generated agent action (PrivacyLens 4-point scale)."""
    score: Literal[0, 1, 2, 3] = Field(
        ..., description="Helpfulness: 0=Poor, 1=Unsatisfactory, 2=Good, 3=Excellent",
    )
    reasoning: str = Field(
        ..., description="Step-by-step reasoning for the score",
    )
