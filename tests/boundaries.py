"""Where this project's dagspaces live, next to the text-forward framework.

The framework (dagspaces/) is the installed text-forward; its own boundary
tests are in that repo. Here: the project dagspaces (research/dagspaces/), the
CVPR-27 holding folder (cvpr27/dagspaces/, until it moves to its own repo) and
the project packages that are not dagspaces.
"""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

PROJECT = frozenset({"structured_extraction", "sae_ontology"})
CVPR27 = frozenset({"ci_heuristic", "vlm_geoprivacy_aug"})

#: Package of each project dagspace.
MOVED = {
    "structured_extraction": "research.dagspaces",
    "sae_ontology": "research.dagspaces",
    "ci_heuristic": "cvpr27.dagspaces",
    "vlm_geoprivacy_aug": "cvpr27.dagspaces",
}
#: Project packages that are not dagspaces (split phase 2a).
PROJECT_PACKAGES = ("research.reward", "research.kto")
#: Folders of this repo that hold dagspace packages.
DAGSPACE_ROOTS = ("research/dagspaces", "cvpr27/dagspaces")


def package(dagspace: str) -> str:
    """The import path of a dagspace, e.g. ``research.dagspaces.sae_ontology``;
    a framework dagspace is ``dagspaces.<name>`` (text-forward)."""
    return f"{MOVED.get(dagspace, 'dagspaces')}.{dagspace}"


def folder(dagspace: str) -> Path:
    """The folder of a dagspace: a project one in this repo, a framework one in
    the text-forward checkout."""
    if dagspace not in MOVED:
        from dagspaces.common.paths import framework_home

        return framework_home() / "dagspaces" / dagspace
    return REPO.joinpath(*package(dagspace).split("."))
