"""structured_extraction's runners require a chunk-text column on their input.

The framework loader requires none (tests/common/test_stage_input.py); this
dagspace's runner base sets required_input_columns.
"""

from __future__ import annotations

import pandas as pd
import pytest
from omegaconf import OmegaConf

from dagspaces.common.orchestrator import prepare_stage_input
from dagspaces.common.runners.base import DataFrameStageRunner as CommonRunner
from research.dagspaces.structured_extraction.runners.base import DataFrameStageRunner, TEXT_COLUMNS

CFG = OmegaConf.create({"runtime": {"debug": False, "sample_n": None}})


def test_base_refuses_a_table_without_chunk_text(tmp_path):
    path = tmp_path / "in.parquet"
    pd.DataFrame({"question": ["q"]}).to_parquet(path)
    with pytest.raises(RuntimeError, match="article_text"):
        prepare_stage_input(CFG, str(path), "s", DataFrameStageRunner.required_input_columns)


def test_every_dataframe_runner_requires_chunk_text():
    from research.dagspaces.structured_extraction.runners import get_stage_registry

    assert TEXT_COLUMNS == ("article_text", "chunk_text")
    for name, runner in get_stage_registry().items():
        if isinstance(runner, CommonRunner):
            assert runner.required_input_columns == TEXT_COLUMNS, name
