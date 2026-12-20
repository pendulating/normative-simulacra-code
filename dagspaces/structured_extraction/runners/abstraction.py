"""Runners for the abstraction stage (lfpw d-0102): the value tables, and one level."""

from __future__ import annotations

import os

import pandas as pd
from omegaconf import OmegaConf

from dagspaces.common.orchestrator import (
    StageExecutionContext,
    StageResult,
    collect_outputs,
    prepare_stage_input,
    save_stage_outputs,
)

from .base import TEXT_COLUMNS, StageRunner


class AbstractionValuesRunner(StageRunner):
    """No model. Input ``dataset``: the party_linking output. Outputs ``dataset``
    (the unique strings, level 1's input), ``value_map`` and ``party_characters``.
    ``abstraction.books`` (optional) keeps only those books' flows (lfpw d-0110)."""

    stage_name = "abstraction_values"

    def run(self, context: StageExecutionContext) -> StageResult:
        from ..stages.abstraction import build_value_tables

        cfg = context.cfg
        df, _, _ = prepare_stage_input(cfg, context.inputs["dataset"], self.stage_name, TEXT_COLUMNS)
        books = OmegaConf.select(cfg, "abstraction.books")
        if books:
            books = [str(b) for b in books]
            df = df[df["gutenberg_id"].astype(str).isin(books)]
            print(f"[abstraction_values] BOOK SUBSET: {len(df)} rows of books {' '.join(books)}", flush=True)
        value_map, party_characters, strings = build_value_tables(df)
        paths = dict(context.output_paths)
        extra = {"value_map": value_map, "party_characters": party_characters}
        for name, table in extra.items():
            if name in paths:
                save_stage_outputs(table, {name: paths.pop(name)})
        save_stage_outputs(strings, paths)
        outputs = collect_outputs(
            context, {name: spec.optional for name, spec in context.node.outputs.items()})
        return StageResult(outputs=outputs, metadata={"rows": len(strings)})


class AbstractionLevelRunner(StageRunner):
    """One level of abstraction.

    Input ``dataset``: at level 1 the abstraction_values strings, at level k the
    level k-1 output. Inputs named ``memo``, ``memo_2``, ... (in that order) are
    earlier level tables of the same prompt and K whose abstractions are reused
    (lfpw d-0107.1). Config ``abstraction``: ``level`` (required), ``replicates``
    (K, default 1, lfpw d-0109), ``replicate_seed`` (777), ``batch_invariant``
    (sets VLLM_BATCH_INVARIANT=1 before the engine starts, lfpw d-0107.5).
    """

    stage_name = "abstraction_level"

    def run(self, context: StageExecutionContext) -> StageResult:
        from ..stages.abstraction import level_values, run_abstraction_stage

        cfg = context.cfg
        level = OmegaConf.select(cfg, "abstraction.level")
        if level is None:
            raise ValueError("[abstraction_level] set abstraction.level on the node")
        level = int(level)
        if OmegaConf.select(cfg, "abstraction.batch_invariant"):
            os.environ["VLLM_BATCH_INVARIANT"] = "1"
            print("[abstraction_level] VLLM_BATCH_INVARIANT=1", flush=True)
        # Read directly: prepare_stage_input requires an article_text column,
        # which value tables do not have.
        values = pd.read_parquet(context.inputs["dataset"])
        if level > 1:
            values = level_values(values)
            print(f"[abstraction_level] level {level}: {len(values)} unique abstractions of level "
                  f"{level - 1}", flush=True)
        memo_keys = sorted((k for k in context.inputs if k == "memo" or k.startswith("memo_")),
                           key=lambda k: 1 if k == "memo" else int(k.split("_", 1)[1]))
        result = run_abstraction_stage(
            values.reset_index(drop=True), cfg, level, [context.inputs[k] for k in memo_keys],
            replicates=int(OmegaConf.select(cfg, "abstraction.replicates") or 1),
            replicate_seed=int(OmegaConf.select(cfg, "abstraction.replicate_seed") or 777))
        save_stage_outputs(result, context.output_paths)
        outputs = collect_outputs(
            context, {name: spec.optional for name, spec in context.node.outputs.items()})
        return StageResult(outputs=outputs, metadata={"rows": len(result)})
