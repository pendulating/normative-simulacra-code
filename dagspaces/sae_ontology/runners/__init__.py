"""Stage registry for the sae_ontology dagspace.

Runner classes are imported lazily, so adding a stage costs nothing at module
load time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dagspaces.common.runners.base import StageRunner

_STAGE_REGISTRY: dict[str, "StageRunner"] | None = None


def get_stage_registry() -> dict[str, "StageRunner"]:
    """Get the stage registry mapping stage names to runner instances."""
    global _STAGE_REGISTRY
    if _STAGE_REGISTRY is None:
        from .activation_cache import ActivationCacheRunner
        from .merge_checkpoint import MergeCheckpointRunner
        from .ontology_build import OntologyBuildRunner
        from .ontology_cluster import OntologyClusterRunner

        _STAGE_REGISTRY = {
            "merge_checkpoint": MergeCheckpointRunner(),
            "ontology_build": OntologyBuildRunner(),
            "ontology_cluster": OntologyClusterRunner(),
            "activation_cache": ActivationCacheRunner(),
        }
    return _STAGE_REGISTRY.copy()
