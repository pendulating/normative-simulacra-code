"""Which repo each dagspace goes to in the text-forward split.

wiki/text-forward-split-plan.md, "Target layout". Framework tests (tests/common,
tests/integration, tests/eval_all, tests/training and the benchmark folders) use
only FRAMEWORK dagspaces; tests/test_boundaries.py enforces it. Phase 2f moved the
project dagspaces to research/dagspaces/ and the CVPR-27 ones to cvpr27/dagspaces/
(MOVED, package(), folder()). Phase 2a made grpo_training the framework dagspace
`training` (generic SFT/GRPO/KTO trainers, GRPO plugins) and moved the m-series
reward and the KTO arms to the project packages research/reward and research/kto
(PROJECT_PACKAGES), which are not dagspaces.
"""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

FRAMEWORK = frozenset({
    "common", "eval_all", "training", "_template",
    "goldcoin_hipaa", "privacylens", "confaide", "cirl",
    "vlm_geoprivacy_bench", "mmlu", "simpleqa_verified",
})
PROJECT = frozenset({"structured_extraction", "sae_ontology"})
CVPR27 = frozenset({"ci_heuristic", "vlm_geoprivacy_aug"})

#: Package of the dagspaces that phase 2f moved out of dagspaces/.
MOVED = {
    "structured_extraction": "research.dagspaces",
    "sae_ontology": "research.dagspaces",
    "ci_heuristic": "cvpr27.dagspaces",
    "vlm_geoprivacy_aug": "cvpr27.dagspaces",
}
#: Project packages that are not dagspaces (split phase 2a).
PROJECT_PACKAGES = ("research.reward", "research.kto")
#: Folders that hold dagspace packages.
DAGSPACE_ROOTS = ("dagspaces", "research/dagspaces", "cvpr27/dagspaces")


def package(dagspace: str) -> str:
    """The import path of a dagspace, e.g. ``research.dagspaces.sae_ontology``."""
    return f"{MOVED.get(dagspace, 'dagspaces')}.{dagspace}"


def folder(dagspace: str) -> Path:
    """The folder of a dagspace."""
    return REPO.joinpath(*package(dagspace).split("."))


#: Test folders that belong to the framework.
FRAMEWORK_TEST_DIRS = frozenset({"common", "integration"} | (FRAMEWORK - {"common"}))
