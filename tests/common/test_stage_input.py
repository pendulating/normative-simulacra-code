"""prepare_stage_input: the required-column check is the runner's, not the framework's."""

from __future__ import annotations

import pandas as pd
import pytest
from omegaconf import OmegaConf

from dagspaces.common.orchestrator import prepare_stage_input
from dagspaces.common.runners.base import DataFrameStageRunner as CommonRunner

CFG = OmegaConf.create({"runtime": {"debug": False, "sample_n": None}})


def _parquet(tmp_path, **cols):
    path = tmp_path / "in.parquet"
    pd.DataFrame(cols).to_parquet(path)
    return str(path)


def test_required_any_refuses_a_table_without_them(tmp_path):
    path = _parquet(tmp_path, question=["q"])
    with pytest.raises(RuntimeError, match="article_text"):
        prepare_stage_input(CFG, path, "s", ("article_text", "chunk_text"))
    df, _, _ = prepare_stage_input(CFG, _parquet(tmp_path, chunk_text=["t"]), "s",
                                   ("article_text", "chunk_text"))
    assert len(df) == 1


def test_framework_loads_any_table(tmp_path):
    df, _, _ = prepare_stage_input(CFG, _parquet(tmp_path, question=["q"]), "s")
    assert list(df.columns) == ["question"]
    assert CommonRunner.required_input_columns == ()
