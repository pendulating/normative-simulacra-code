"""Stage runner registry and exports for structured_extraction."""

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
        from .base import StageRunner
        from .ci_extraction import CIExtractionRunner
        from .ci_reasoning import CIReasoningRunner
        from .fetch_gutenberg import FetchGutenbergRunner
        from .norm_extraction import NormExtractionRunner
        from .norm_reasoning import NormReasoningRunner
        from .front_matter import FrontMatterRunner
        from .party_passes import PartyLinkingRunner, PartyMultipartyRunner
        from .abstraction import AbstractionLevelRunner, AbstractionValuesRunner

        _STAGE_REGISTRY = {
            "fetch_gutenberg": FetchGutenbergRunner(),
            "norm_reasoning": NormReasoningRunner(),
            "norm_extraction": NormExtractionRunner(),
            "ci_reasoning": CIReasoningRunner(),
            "ci_extraction": CIExtractionRunner(),
            # Adopted from lfpw 2026-12-20 (BookNLP runs outside the DAG: run_booknlp.py).
            "front_matter": FrontMatterRunner(),
            "party_multiparty": PartyMultipartyRunner(),
            "party_linking": PartyLinkingRunner(),
            "abstraction_values": AbstractionValuesRunner(),
            "abstraction_level": AbstractionLevelRunner(),
        }
    return _STAGE_REGISTRY.copy()
