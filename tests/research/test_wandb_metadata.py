"""This project's W&B metadata (research/wandb_metadata.py).

The pins here moved from text-forward's tests/common/test_wandb_shim.py and
build_run_config / build_wandb_tags on 2026-12-21, when the project keys left
the framework for the [tool.text-forward] wandb-metadata hook.
"""

from __future__ import annotations

import json

import pytest
from omegaconf import OmegaConf

from dagspaces.common import project_hooks
from dagspaces.common.config_schema import PipelineNodeSpec
from dagspaces.common.orchestrator import build_run_config
from dagspaces.common.wandb_logger import build_wandb_tags
from research import wandb_metadata
from tests.boundaries import REPO


@pytest.fixture(autouse=True)
def _this_project(monkeypatch):
    monkeypatch.setenv("TEXT_FORWARD_PROJECT_ROOT", str(REPO))
    project_hooks._module_for.cache_clear()
    yield
    project_hooks._module_for.cache_clear()


def test_the_pyproject_names_this_module():
    assert project_hooks.wandb_metadata_module() is wandb_metadata


def test_training_columns_are_pinned():
    """sft_data_prep logs its full table; a whole norm universe per row (a
    ragged nested column) stays out of W&B tables, where it would raise."""
    from dagspaces.training.wandb_logger import WandbConfig

    wc = WandbConfig.from_hydra_config(OmegaConf.create({}))
    assert "sft_data_prep" in wc.full_column_stages
    assert "sft_data_prep/" in wc.full_column_key_prefixes
    assert {"messages", "norm_universe_json"} <= wc.extra_internal_columns


def test_sft_toggles_default_on():
    cfg = OmegaConf.create({"training": {"sft": {"loss_type": "dft", "flow_context": False}}})
    rc = build_run_config(cfg, PipelineNodeSpec(key="n", stage="sft"), {}, {}, dagspace_name="training")
    assert rc["sft"] == {
        "loss_type": "dft",
        "flow_context": False,
        "flow_appropriateness": True,
        "flow_norms_meta": True,
        "flow_confidence": True,
        "include_negative_examples": True,
    }


def test_grpo_reward_keys():
    cfg = OmegaConf.create({"training": {"grpo": {"num_generations": 8, "contrastive_ratio": 0.25}}})
    rc = build_run_config(cfg, PipelineNodeSpec(key="n", stage="grpo"), {}, {}, dagspace_name="training")
    assert rc["grpo"]["contrastive_ratio"] == 0.25
    assert rc["grpo"]["reward_weights"] == []
    assert rc["grpo"]["num_generations"] == 8


@pytest.mark.parametrize(("path", "tag"), [
    ("/x/grpo_only_online_external/outputs/grpo/checkpoint/checkpoint-450", "grpo:grounded"),
    ("/x/grpo_grounded/ckpt", "grpo:grounded"),
    ("/x/grpo_programmatic/ckpt", "grpo:programmatic"),
])
def test_grpo_lineage_tags(path, tag):
    cfg = OmegaConf.create({"model": {"lora_path": path}})
    assert tag in build_wandb_tags(cfg, dagspace_name="goldcoin_hipaa")


def test_contrastive_tags_from_an_evaluated_checkpoint(tmp_path):
    (tmp_path / "training_metadata.json").write_text(
        json.dumps({"contrastive_ratio": 0.5, "contrastive_lambda": 0.5})
    )
    cfg = OmegaConf.create({"model": {"lora_path": str(tmp_path)}})
    tags = build_wandb_tags(cfg, dagspace_name="goldcoin_hipaa")
    assert {"cratio:0.5", "clambda:0.5", "finetuned"} <= set(tags)


def test_a_bad_sidecar_costs_no_tags(tmp_path, capsys):
    (tmp_path / "training_metadata.json").write_text("{not json")
    cfg = OmegaConf.create({"model": {"lora_path": str(tmp_path), "model_family": "qwen3.5"}})
    tags = build_wandb_tags(cfg, dagspace_name="goldcoin_hipaa")
    assert "family:qwen3.5" in tags
    assert "could not read" in capsys.readouterr().out
