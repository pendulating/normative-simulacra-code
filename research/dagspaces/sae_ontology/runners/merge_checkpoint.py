"""Runner for stage 1: produce one dense HF model directory."""

from __future__ import annotations

from dagspaces.common.runners.base import StageRunner


class MergeCheckpointRunner(StageRunner):
    stage_name = "merge_checkpoint"

    def run(self, context):
        from dagspaces.common.orchestrator import StageResult

        from ..stages.merge_checkpoint import run_merge_checkpoint

        output_path = context.output_paths["model_dir"]
        metadata = run_merge_checkpoint(context.cfg, output_path)
        return StageResult(outputs={"model_dir": output_path}, metadata=metadata)
