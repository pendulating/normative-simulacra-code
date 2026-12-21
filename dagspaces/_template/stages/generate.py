"""The generate stage: ask a language model one question about each text.

Input rows: `sample_id`, the text column (`data.text_column`, default `text`),
and any other columns that the prompt uses.
Output rows: the plain input columns, `answer` and `generated_text`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import pandas as pd
from jinja2 import Template
from omegaconf import DictConfig, OmegaConf

Row = dict[str, Any]


def make_preprocess(cfg: DictConfig) -> Callable[[Row], Row]:
    """Return a function that gives each row its chat messages and sampling params."""
    user_template = Template(str(cfg.prompt.user_template))
    system = str(OmegaConf.select(cfg, "prompt.system", default="") or "")
    text_column = str(OmegaConf.select(cfg, "data.text_column", default="text") or "text")
    sampling = cast(dict[str, Any], OmegaConf.to_container(cfg.sampling_params, resolve=True))

    def preprocess(row: Row) -> Row:
        row = dict(row)
        # The prompt reads the text as {{ text }}, whatever the column is called.
        user = user_template.render(**{**row, "text": str(row.get(text_column) or "")})
        messages: list[Row] = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": user})
        row["messages"] = messages
        row["sampling_params"] = dict(sampling)
        return row

    return preprocess


def postprocess(row: Row) -> Row:
    """Keep the plain input columns and add the answer."""
    out = {
        k: v
        for k, v in row.items()
        if k not in ("messages", "sampling_params")
        and isinstance(v, (str, int, float, bool, type(None)))
    }
    out["answer"] = str(row.get("generated_text") or "").strip()
    return out


def run_generate_stage(df: pd.DataFrame, cfg: DictConfig) -> pd.DataFrame:
    """Run the model on each row of `df`."""
    from dagspaces.common.vllm_inference import run_vllm_inference

    return run_vllm_inference(
        df, cfg, preprocess=make_preprocess(cfg), postprocess=postprocess, stage_name="generate"
    )
