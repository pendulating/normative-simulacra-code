"""front_matter stage runner (lfpw d-0060): where each book's text proper starts."""

from __future__ import annotations

from dagspaces.common.orchestrator import (
    StageExecutionContext,
    StageResult,
    collect_outputs,
    save_stage_outputs,
)

from .base import StageRunner
from .fetch_gutenberg import with_data_config


class FrontMatterRunner(StageRunner):
    """Outputs ``dataset`` (one row per book, with ``text_start`` and ``status``;
    fetch_gutenberg reads it as ``front_matter``) and ``sections`` (one row per
    section asked)."""

    stage_name = "front_matter"

    def run(self, context: StageExecutionContext) -> StageResult:
        from ..stages.front_matter import run_front_matter

        cfg = with_data_config(context)
        sections, books = run_front_matter(cfg)
        paths = dict(context.output_paths)
        sections_path = paths.pop("sections", None)
        save_stage_outputs(books, paths)
        if sections_path:
            save_stage_outputs(sections, {"sections": sections_path})
        outputs = collect_outputs(
            context, {name: spec.optional for name, spec in context.node.outputs.items()})
        return StageResult(outputs=outputs, metadata={
            "rows": len(books),
            "books_failed": int((books["status"] == "failed").sum()) if len(books) else 0,
        })
