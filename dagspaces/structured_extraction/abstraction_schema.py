# Adopted 2026-12-20 from lfpw@a3cecf1:dagspaces/historical_norms/abstraction_schema.py.
# d-NNNN ids are lfpw decisions (/share/ju/matt/lfpw/notebooks/decisions.jsonl).
# Output field by the user (d-0102.5): one JSON field, the abstraction of the
# value, under guided decoding. Pydantic syntax written by Claude from it.
"""Schema for the abstraction stage: one abstraction per value."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Abstraction(BaseModel):
    """The model's abstraction of one value."""

    abstraction: str = Field(..., description="The abstraction of the value")
