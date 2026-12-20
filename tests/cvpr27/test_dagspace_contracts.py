"""Contracts of the CVPR-2027 dagspaces (ci_heuristic, vlm_geoprivacy_aug).

Moved from tests/common (2026-12-20, split phase 2e) with the same values.
"""

from __future__ import annotations

import pytest

from tests._contracts import (
    HAND_ROLLED_THINKING_CHECK,
    check_cli,
    check_orchestrator_hooks,
    check_registry,
    check_wandb_shim,
)

DAGSPACES = ["ci_heuristic", "vlm_geoprivacy_aug"]
SHIMS = {
    "ci_heuristic": ("ci-heuristic", "ci_heuristic", "", {"traverse", "tp_probe"}),
    "vlm_geoprivacy_aug": ("vlm-geoprivacy-bench", "VLM-GeoPrivacyBench", "",
                           {"vlm_mcq_inference", "vlm_freeform_inference", "granularity_judge"}),
}
HOOKS = {  # output_subdir, job_prefix, wandb_dagspace
    "ci_heuristic": ("ci_heuristic", "CIH", "ci_heuristic"),
    "vlm_geoprivacy_aug": ("vlm_geoprivacy_aug", "VLM", "vlm_geoprivacy_aug"),
}
REGISTRY_SIZE = {"ci_heuristic": 4, "vlm_geoprivacy_aug": 9}


@pytest.mark.parametrize("dagspace", DAGSPACES)
def test_entry_point(dagspace):
    check_cli(dagspace)


@pytest.mark.parametrize("dagspace", DAGSPACES)
def test_wandb_shim(dagspace):
    check_wandb_shim(dagspace, *SHIMS[dagspace])


@pytest.mark.parametrize("dagspace", DAGSPACES)
def test_orchestrator_hooks(dagspace):
    check_orchestrator_hooks(dagspace, *HOOKS[dagspace])


@pytest.mark.parametrize("dagspace", DAGSPACES)
def test_stage_registry(dagspace):
    check_registry(dagspace, REGISTRY_SIZE[dagspace])


def test_two_vlm_dagspaces_share_a_project_but_not_a_tag():
    """The augmented arm and the base benchmark belong in one dashboard,
    separable by the dagspace tag."""
    from cvpr27.dagspaces.vlm_geoprivacy_aug.wandb_logger import WandbConfig as Aug
    from dagspaces.vlm_geoprivacy_bench.wandb_logger import WandbConfig as Bench

    aug, bench = Aug.trawler_shim_defaults, Bench.trawler_shim_defaults
    assert aug["default_project"] == bench["default_project"]
    assert aug["dagspace_name"] != bench["dagspace_name"]


def test_aug_parse_runners_extend_bench_but_rename_the_health_report():
    from cvpr27.dagspaces.vlm_geoprivacy_aug.runners.eval_stages import ParseMCQRunner as AugParse
    from dagspaces.vlm_geoprivacy_bench.runners.eval_stages import ParseMCQRunner as BenchParse

    assert issubclass(AugParse, BenchParse)
    assert AugParse.health_dagspace == "vlm_geoprivacy_aug"
    assert BenchParse.health_dagspace == "vlm_geoprivacy"


def test_ci_heuristic_runners_use_the_shared_bases():
    """ci_heuristic reports per-step parse health, so it is not an EvalParseRunner."""
    from cvpr27.dagspaces.ci_heuristic.runners.eval_stages import (
        LoadCasesRunner,
        ScoreTraversalRunner,
        TPProbeRunner,
        TraverseRunner,
    )
    from dagspaces.common.runners.eval_base import (
        EvalLoadRunner,
        EvalMetricsRunner,
        EvalParseRunner,
        EvalStageRunner,
    )

    assert issubclass(LoadCasesRunner, EvalLoadRunner)
    assert issubclass(TraverseRunner, EvalStageRunner)
    assert issubclass(TPProbeRunner, EvalStageRunner)
    assert not issubclass(TraverseRunner, EvalParseRunner)
    # Two node inputs, and one call returns both the metrics and the frame.
    assert not issubclass(ScoreTraversalRunner, EvalMetricsRunner)


def test_aug_vlm_inference_does_not_hand_roll_the_thinking_check():
    """tests/common/test_reasoning_budget_callers.py, for this dagspace's copy."""
    src = open("cvpr27/dagspaces/vlm_geoprivacy_aug/vlm_inference.py").read()
    assert not HAND_ROLLED_THINKING_CHECK.search(src), (
        "vlm_geoprivacy_aug/vlm_inference.py reads enable_thinking inline; use "
        "strips_think_blocks() or model_needs_reasoning_budget()"
    )
