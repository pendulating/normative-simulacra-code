"""Trawler common module - shared infrastructure for all dagspaces.

This module contains shared code used across all dagspaces:
- config_schema: Pipeline graph configuration dataclasses
- runners/base: Base StageRunner class
"""

from .config_schema import (
    ArtifactSpec,
    OutputSpec,
    PipelineGraphSpec,
    PipelineNodeSpec,
    SourceSpec,
    iter_topologically,
    load_pipeline_graph,
    resolve_output_root,
)
from .stage_utils import register_project_root_resolver

# Every config writes paths as ${project_root:}/..., and some of them (the
# SLURM launchers) are resolved in the launch driver before any dagspace code
# runs, so the resolver must exist as soon as the package is imported.
register_project_root_resolver()

__all__ = [
    "ArtifactSpec",
    "SourceSpec", 
    "OutputSpec",
    "PipelineNodeSpec",
    "PipelineGraphSpec",
    "load_pipeline_graph",
    "resolve_output_root",
    "iter_topologically",
]
