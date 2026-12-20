"""Which repo each dagspace goes to in the text-forward split.

wiki/text-forward-split-plan.md, "Target layout". Framework tests (tests/common,
tests/integration, tests/eval_all and the benchmark folders) use only FRAMEWORK
dagspaces; tests/test_boundaries.py enforces it. grpo_training counts as project
until phase 2a takes its generic trainer out of it.
"""

from __future__ import annotations

FRAMEWORK = frozenset({
    "common", "eval_all",
    "goldcoin_hipaa", "privacylens", "confaide", "cirl",
    "vlm_geoprivacy_bench", "mmlu", "simpleqa_verified",
})
PROJECT = frozenset({"structured_extraction", "sae_ontology", "grpo_training"})
CVPR27 = frozenset({"ci_heuristic", "vlm_geoprivacy_aug"})

#: Test folders that belong to the framework.
FRAMEWORK_TEST_DIRS = frozenset({"common", "integration"} | (FRAMEWORK - {"common"}))
