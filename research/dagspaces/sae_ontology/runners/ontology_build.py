"""Runner for stage 2: build the L1-L3 ladder and locate its spans."""

from __future__ import annotations

from dagspaces.common.runners.base import StageRunner


class OntologyBuildRunner(StageRunner):
    stage_name = "ontology_build"

    def run(self, context):
        import pandas as pd

        from dagspaces.common.orchestrator import StageResult, collect_outputs

        from ..stages.ontology_build import run_ontology_build

        for key in ("norms", "flows"):
            if not context.inputs.get(key):
                raise ValueError(f"Node '{context.node.key}' requires '{key}' input")

        norms = pd.read_parquet(context.inputs["norms"])
        flows = pd.read_parquet(context.inputs["flows"])

        sample_n = getattr(context.cfg.runtime, "sample_n", None)
        if getattr(context.cfg.runtime, "debug", False) and sample_n:
            norms = norms.head(int(sample_n))
            flows = flows.head(int(sample_n))

        metadata = run_ontology_build(
            norms, flows, context.cfg, dict(context.output_paths)
        )
        metadata["rows"] = metadata.get("n_spans", 0)
        outputs = collect_outputs(
            context,
            {name: spec.optional for name, spec in context.node.outputs.items()},
        )
        return StageResult(outputs=outputs, metadata=metadata)
