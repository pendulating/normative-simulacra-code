"""Base classes for Trawler stage runners.

Stage runners are the interface between the orchestrator and stage implementations.
Each dagspace defines concrete runners that inherit from StageRunner.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from typing import Protocol

    class StageExecutionContext(Protocol):
        """Protocol for stage execution context (defined by each dagspace's orchestrator)."""

        cfg: Any
        node: Any
        inputs: dict[str, str]
        output_paths: dict[str, str]
        output_dir: str
        output_root: str

    class StageResult(Protocol):
        """Protocol for stage results (defined by each dagspace's orchestrator)."""

        outputs: dict[str, str]
        metadata: dict[str, Any]


class StageRunner:
    """Base class for all stage runners.

    Subclasses must:
    1. Set the `stage_name` class attribute
    2. Implement the `run` method

    Example:
        class MyStageRunner(StageRunner):
            stage_name = "mystage"

            def run(self, context):
                # Process data and return results
                ...
    """

    stage_name: str

    def run(self, context: StageExecutionContext) -> StageResult:
        """Execute the stage with the given context.

        Args:
            context: Execution context with config, inputs, outputs, etc.

        Returns:
            StageResult with output paths and metadata
        """
        raise NotImplementedError(
            f"StageRunner subclass {self.__class__.__name__} must implement run()"
        )


class DataFrameStageRunner(StageRunner):
    """Generic runner for DataFrame-in → DataFrame-out stages.

    Implements the standard boilerplate that was copy-pasted across
    ~30 runners (Finding 3, wiki/jul19_refactoring.md):

    1. Read input dataset via ``prepare_stage_input``
    2. Call ``self.transform(df, cfg)``
    3. Save outputs via ``save_stage_outputs``
    4. Collect output paths via ``collect_outputs``
    5. Return ``StageResult`` with row-count metadata

    Subclasses only need to set ``stage_name`` and implement
    ``transform()``.  Stages with bespoke I/O (multiple outputs,
    metrics JSON, non-DataFrame results) should keep the explicit
    ``StageRunner`` form — do not force-fit them here.

    Example::

        class NormReasoningRunner(DataFrameStageRunner):
            stage_name = "norm_reasoning"

            def transform(self, df, cfg):
                from ..stages.norm_reasoning import run_norm_reasoning_stage
                return run_norm_reasoning_stage(df, cfg)

    Or, without a subclass, as image-forward writes it (``make_dagspace``)::

        DataFrameStageRunner("generate", run_generate_stage)
    """

    stage_name: str = ""
    input_key: str = "dataset"
    #: The input must have at least one of these columns; empty means no check.
    required_input_columns: tuple[str, ...] = ()

    def __init__(
        self,
        stage_name: str | None = None,
        stage_fn: Any = None,
        *,
        input_key: str | None = None,
    ) -> None:
        """Optional: name the stage and its ``(df, cfg) -> df`` function here
        instead of in a subclass. Unset arguments keep the class attributes."""
        if stage_name is not None:
            self.stage_name = stage_name
        if input_key is not None:
            self.input_key = input_key
        self._stage_fn = stage_fn

    def transform(self, df: Any, cfg: Any) -> Any:
        """The actual stage logic.  Override in subclasses."""
        stage_fn = getattr(self, "_stage_fn", None)
        if stage_fn is not None:
            return stage_fn(df, cfg)
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement transform()"
        )

    def run(self, context: StageExecutionContext) -> StageResult:
        from dagspaces.common.orchestrator import (
            StageResult as _StageResult,
        )
        from dagspaces.common.orchestrator import (
            collect_outputs,
            save_stage_outputs,
            prepare_stage_input,
        )

        dataset_path = context.inputs.get(self.input_key)
        if not dataset_path:
            raise ValueError(
                f"Node '{context.node.key}' requires '{self.input_key}' input"
            )

        cfg = context.cfg
        df, _, _ = prepare_stage_input(
            cfg, dataset_path, self.stage_name, self.required_input_columns
        )
        input_rows = len(df) if df is not None and hasattr(df, "__len__") else 0
        print(f"[{self.stage_name}] Input: {input_rows} rows")

        out = self.transform(df, cfg)

        output_rows = len(out) if out is not None and hasattr(out, "__len__") else 0
        print(f"[{self.stage_name}] Output: {output_rows} rows")
        save_stage_outputs(out, context.output_paths)  # type: ignore[arg-type]

        metadata: dict[str, Any] = {
            "rows": output_rows,
            "input_rows": input_rows,
            "streaming": False,
        }
        outputs = collect_outputs(
            context,  # type: ignore[arg-type]
            {name: spec.optional for name, spec in context.node.outputs.items()},
        )
        return _StageResult(outputs=outputs, metadata=metadata)
