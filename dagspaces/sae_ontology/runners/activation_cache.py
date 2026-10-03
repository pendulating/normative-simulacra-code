"""Runner for stage 3: cache residual activations in SAELens's format."""

from __future__ import annotations

from dagspaces.common.runners.base import StageRunner


class ActivationCacheRunner(StageRunner):
    stage_name = "activation_cache"

    def run(self, context):
        import pandas as pd

        from dagspaces.common.orchestrator import StageResult, collect_outputs

        from ..stages.activation_cache import run_activation_cache

        for key in ("model_dir", "chunks"):
            if not context.inputs.get(key):
                raise ValueError(f"Node '{context.node.key}' requires '{key}' input")

        chunks = pd.read_parquet(context.inputs["chunks"])

        sample_n = getattr(context.cfg.runtime, "sample_n", None)
        if getattr(context.cfg.runtime, "debug", False) and sample_n:
            chunks = chunks.head(int(sample_n))

        metadata = run_activation_cache(
            chunks,
            context.cfg,
            context.inputs["model_dir"],
            dict(context.output_paths),
        )
        metadata["rows"] = metadata.get("rows", 0)
        outputs = collect_outputs(
            context,
            {name: spec.optional for name, spec in context.node.outputs.items()},
        )
        return StageResult(outputs=outputs, metadata=metadata)
