"""Runners for the two party passes over the CI flows (lfpw d-0087, d-0088)."""

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from dagspaces.common.orchestrator import (
    StageExecutionContext,
    StageResult,
    collect_outputs,
    prepare_stage_input,
    save_stage_outputs,
)
from .base import DataFrameStageRunner

from .base import TEXT_COLUMNS, StageRunner


class PartyMultipartyRunner(DataFrameStageRunner):
    """Pass 1: is each party string of each flow multiparty? Input: ci_extraction output."""

    stage_name = "party_multiparty"

    def transform(self, df, cfg):
        from ..stages.party_passes import run_party_multiparty_stage

        return run_party_multiparty_stage(df, cfg)


class PartyLinkingRunner(StageRunner):
    """Pass 2: link each party string to BookNLP character IDs.

    Inputs: ``dataset`` (the pass-1 output) and ``booknlp_dir`` (a run_booknlp.py
    output directory over the texts the chunks were cut from). Config:
    ``party_linking.chunk_size`` and ``party_linking.overlap``, the chunking of
    the fetch run (every chunk is replayed and checked against article_text).
    """

    stage_name = "party_linking"

    def run(self, context: StageExecutionContext) -> StageResult:
        from ..stages.party_passes import run_party_linking_stage

        cfg = context.cfg
        dataset_path = context.inputs.get("dataset")
        booknlp_dir = context.inputs.get("booknlp_dir")
        if not dataset_path or not booknlp_dir:
            raise ValueError(f"Node '{context.node.key}' needs 'dataset' and 'booknlp_dir' inputs")
        chunk_size = OmegaConf.select(cfg, "party_linking.chunk_size")
        overlap = OmegaConf.select(cfg, "party_linking.overlap")
        if chunk_size is None or overlap is None:
            raise ValueError("[party_linking] set party_linking.chunk_size and party_linking.overlap "
                             "to the fetch run's chunking")
        df, _, _ = prepare_stage_input(cfg, dataset_path, self.stage_name, TEXT_COLUMNS)
        out = run_party_linking_stage(df, cfg, Path(booknlp_dir), int(chunk_size), int(overlap))
        save_stage_outputs(out, context.output_paths)
        outputs = collect_outputs(
            context, {name: spec.optional for name, spec in context.node.outputs.items()})
        return StageResult(outputs=outputs, metadata={"rows": len(out)})
