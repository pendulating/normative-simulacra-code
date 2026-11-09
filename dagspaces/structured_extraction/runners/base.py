"""Base classes and shared utilities for structured_extraction stage runners."""

from __future__ import annotations

from dagspaces.common.runners.base import DataFrameStageRunner, StageRunner

__all__ = ["StageRunner", "DataFrameStageRunner"]
