"""Contracts of the project dagspaces (structured_extraction, grpo_training, sae_ontology).

Moved from tests/common (2026-12-20, split phase 2e) with the same values;
sae_ontology's entry point is checked here for the first time.
"""

from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from tests._contracts import check_cli, check_wandb_shim
from tests.boundaries import package

# dagspace -> (project, experiment name, env var prefix, full-column stages, extra internal columns)
SHIMS = {
    "grpo_training": ("grpo-ci-training", "grpo_training", "GRPO_TRAINING",
                      {"sft_data_prep"}, {"messages", "norm_universe_json"}),
    "structured_extraction": ("structured-extraction", "structured_extraction", "STRUCTURED_EXTRACTION",
                              {"norm_reasoning", "norm_extraction", "ci_reasoning", "ci_extraction",
                               "fetch_gutenberg"},
                              {"reasoning_data", "ci_flows_raw"}),
    # Deliberately no full-column stages: the only large output is the
    # activation cache, billions of floats; no table is worth logging.
    "sae_ontology": ("sae-ontology", "SAE-Ontology", "", set(), None),
}


@pytest.mark.parametrize("dagspace", ["grpo_training", "sae_ontology", "structured_extraction"])
def test_entry_point(dagspace):
    check_cli(dagspace)


@pytest.mark.parametrize("dagspace", sorted(SHIMS))
def test_wandb_shim(dagspace):
    check_wandb_shim(dagspace, *SHIMS[dagspace])


@pytest.mark.parametrize("dagspace", ["grpo_training", "structured_extraction"])
def test_shim_names_its_dagspace_from_hydra_config(dagspace):
    """tests/common/test_wandb_metadata.py::TestDagspaceShims."""
    import importlib

    cfg = OmegaConf.create({
        "model": {"model_source": "/zoo/models/Qwen3-8B", "model_family": "qwen3",
                  "engine_kwargs": {"max_model_len": 8192, "tensor_parallel_size": 1}},
        "runtime": {"debug": False, "sample_n": None},
        "wandb": {"enabled": True, "project": "test-project"},
        "experiment": {"name": "test_exp"},
    })
    wc = importlib.import_module(f"{package(dagspace)}.wandb_logger").WandbConfig
    assert wc.from_hydra_config(cfg).dagspace_name == dagspace
