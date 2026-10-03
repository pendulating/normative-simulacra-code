"""Runner for stage 2b: merge sparse label families."""

from __future__ import annotations

from dagspaces.common.runners.base import StageRunner


class OntologyClusterRunner(StageRunner):
    stage_name = "ontology_cluster"

    def run(self, context):
        import pandas as pd

        from dagspaces.common.orchestrator import StageResult, collect_outputs

        from ..stages.ontology_cluster import run_ontology_cluster

        for key in ("ontology", "label_spans"):
            if not context.inputs.get(key):
                raise ValueError(f"Node '{context.node.key}' requires '{key}' input")

        ontology = pd.read_parquet(context.inputs["ontology"])
        spans = pd.read_parquet(context.inputs["label_spans"])

        metadata = run_ontology_cluster(
            ontology, spans, context.cfg, dict(context.output_paths)
        )
        metadata["rows"] = int(len(spans))
        outputs = collect_outputs(
            context,
            {name: spec.optional for name, spec in context.node.outputs.items()},
        )
        return StageResult(outputs=outputs, metadata=metadata)
