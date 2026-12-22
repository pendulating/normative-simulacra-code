"""Fetch Gutenberg stage runner."""

from __future__ import annotations

import os
from typing import Any

# Import from common, NOT from ..orchestrator. These helpers moved to
# dagspaces.common.orchestrator and the local re-export was dropped, so
# `from ..orchestrator import collect_outputs` raised ImportError. Because
# orchestrator.py builds _STAGE_REGISTRY at module scope, that broke
# `import research.dagspaces.structured_extraction.cli` outright — i.e. the whole dagspace,
# not just this stage. Every sibling runner here migrated to
# DataFrameStageRunner; this one was left behind. Matches the grpo_training
# runners' convention.
from dagspaces.common.orchestrator import (
    StageExecutionContext,
    StageResult,
    collect_outputs,
    save_stage_outputs,
)
from .base import StageRunner


def with_data_config(context: StageExecutionContext) -> Any:
    """Return the node's cfg with ``data`` replaced by the ``config`` input yaml, if any.

    The source yaml REPLACES cfg.data. A merge kept the default data config's
    keys, so a books-only yaml also fetched the default's gutenberg_ids.
    """
    from omegaconf import OmegaConf

    cfg = context.cfg
    config_path = context.inputs.get("config")
    if config_path and os.path.exists(config_path):
        import yaml

        with open(config_path, 'r') as f:
            data_config = yaml.safe_load(f)
        cfg = OmegaConf.merge(cfg, {})
        OmegaConf.set_struct(cfg, False)
        cfg.data = OmegaConf.create(data_config)
    return cfg


class FetchGutenbergRunner(StageRunner):
    """Runner for the fetch_gutenberg stage.

    Outputs: ``dataset`` (the chunk table) and, when the node declares it,
    ``texts`` (one row per book: the cleaned text that was chunked; BookNLP
    reads it, see run_booknlp.py).
    """

    stage_name = "fetch_gutenberg"

    def run(self, context: StageExecutionContext) -> StageResult:
        """Execute the fetch_gutenberg stage."""
        from ..stages.fetch_gutenberg import fetch_books

        cfg = with_data_config(context)
        df, texts = fetch_books(cfg)

        paths = dict(context.output_paths)
        texts_path = paths.pop("texts", None)
        save_stage_outputs(df, paths)
        if texts_path:
            save_stage_outputs(texts, {"texts": texts_path})

        metadata: dict[str, Any] = {
            "rows": len(df),
            "gutenberg_ids": sorted(df["gutenberg_id"].astype(str).unique().tolist()) if len(df) else [],
        }

        outputs = collect_outputs(
            context,
            {name: spec.optional for name, spec in context.node.outputs.items()},
        )
        return StageResult(outputs=outputs, metadata=metadata)
