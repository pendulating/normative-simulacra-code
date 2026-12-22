"""Base classes and shared utilities for structured_extraction stage runners."""

from __future__ import annotations

from dagspaces.common.runners.base import DataFrameStageRunner as _DataFrameStageRunner
from dagspaces.common.runners.base import StageRunner

__all__ = ["StageRunner", "DataFrameStageRunner", "TEXT_COLUMNS"]

#: Every structured_extraction input is a table of text chunks.
TEXT_COLUMNS = ("article_text", "chunk_text")


class DataFrameStageRunner(_DataFrameStageRunner):
    """The common DataFrame runner, requiring a chunk-text column on the input."""

    required_input_columns = TEXT_COLUMNS
