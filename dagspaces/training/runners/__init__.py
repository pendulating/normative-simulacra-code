"""Stage runner registry and exports for the training dagspace.

The generic trainers only; a project pipeline adds its own stages (data prep,
reward inputs) through ``pipeline.stage_runners`` (``orchestrator.stage_registry``).
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base import StageRunner

__all__ = [
    "StageRunner",
    "get_stage_registry",
]

_STAGE_REGISTRY: dict[str, "StageRunner"] | None = None


def get_stage_registry() -> dict[str, "StageRunner"]:
    """Get the stage registry mapping stage names to runner instances."""
    global _STAGE_REGISTRY
    if _STAGE_REGISTRY is None:
        from .grpo_training import GRPOTrainingRunner
        from .sft_training import SFTTrainingRunner

        _STAGE_REGISTRY = {
            "sft_training": SFTTrainingRunner(),
            "grpo_training": GRPOTrainingRunner(),
        }
    return _STAGE_REGISTRY.copy()
