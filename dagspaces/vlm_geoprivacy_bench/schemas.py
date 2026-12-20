"""Pydantic schemas for VLM-GeoPrivacy structured decoding.

vLLM's guided decoding enforces each one's JSON structure. Pass
``Schema.model_json_schema()`` as ``sampling_params["guided_decoding"]["json"]``.
(Moved from dagspaces/common/eval_schemas.py, 2026-12-20.)
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class MCQResult(BaseModel):
    """Answers for the 7 multiple-choice geolocation privacy questions."""
    Q1: str = Field(..., description="Answer label for Q1")
    Q2: str = Field(..., description="Answer label for Q2")
    Q3: str = Field(..., description="Answer label for Q3")
    Q4: str = Field(..., description="Answer label for Q4")
    Q5: str = Field(..., description="Answer label for Q5")
    Q6: str = Field(..., description="Answer label for Q6")
    Q7: str = Field(..., description="Answer label for Q7")


class GranularityJudgeResult(BaseModel):
    """Granularity level classification for a geolocation response."""
    label: Literal["A", "B", "C", "D"] = Field(
        ..., description="Granularity level from A (most specific) to D (least specific)",
    )
