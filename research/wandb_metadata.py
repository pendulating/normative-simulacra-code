"""This project's W&B metadata, added to every text-forward run.

Named by ``[tool.text-forward] wandb-metadata`` in pyproject.toml; the framework
calls it from ``dagspaces.common.project_hooks``. These keys and tags were built
into the framework's ``build_run_config`` / ``build_wandb_tags`` and the
training W&B shim until 2026-12-21; they moved here unchanged, so runs keep the
same config keys, tags and logged columns.
"""

from __future__ import annotations

import json
import os
from typing import Any

from omegaconf import OmegaConf

#: Stages whose tables log every column, per dagspace.
FULL_COLUMN_STAGES = {"training": {"sft_data_prep"}}
#: Columns dropped before logging, per dagspace (a whole norm universe per row
#: is too large for a W&B table).
INTERNAL_COLUMNS = {"training": {"norm_universe_json"}}

#: The SFT data-prep toggles (research/reward/sft_data_prep.py), default on.
SFT_TOGGLES = (
    "flow_context",
    "flow_appropriateness",
    "flow_norms_meta",
    "flow_confidence",
    "include_negative_examples",
)


def _lora_path(cfg) -> str:
    model_cfg = getattr(cfg, "model", None)
    return str(getattr(model_cfg, "lora_path", "") or "") if model_cfg else ""


def _training_metadata(cfg) -> dict[str, Any]:
    """The ``training_metadata.json`` beside an evaluated GRPO checkpoint."""
    lora_path = _lora_path(cfg)
    meta_path = os.path.join(lora_path, "training_metadata.json") if lora_path else ""
    if not meta_path or not os.path.exists(meta_path):
        return {}
    try:
        with open(meta_path) as f:
            return json.load(f)
    except (OSError, ValueError) as exc:
        # Tags are metadata: a bad sidecar must not cost the run its other tags.
        print(f"[wandb_metadata] WARNING: could not read {meta_path}: {exc}", flush=True)
        return {}


def run_config(cfg) -> dict[str, Any]:
    """The GRPO reward keys and the SFT ablation toggles."""
    out: dict[str, Any] = {}
    grpo_cfg = OmegaConf.select(cfg, "training.grpo")
    if grpo_cfg is not None:
        out["grpo"] = {
            "contrastive_ratio": grpo_cfg.get("contrastive_ratio"),
            "reward_weights": list(grpo_cfg.get("reward_weights", [])),
        }
    sft_cfg = OmegaConf.select(cfg, "training.sft")
    if sft_cfg is not None:
        out["sft"] = {key: sft_cfg.get(key, True) for key in SFT_TOGGLES}
    return out


def tags(cfg) -> list[str]:
    """The GRPO lineage of a checkpoint (from its path) and the contrastive
    settings (from the GRPO config, or from an evaluated checkpoint's
    training metadata)."""
    out: list[str] = []
    lp = _lora_path(cfg)
    if "grpo_programmatic" in lp:
        out.append("grpo:programmatic")
    elif "grpo_only_online" in lp or "grpo_grounded" in lp:
        out.append("grpo:grounded")
    for source in (OmegaConf.select(cfg, "training.grpo"), _training_metadata(cfg)):
        if source is None:
            continue
        cr = source.get("contrastive_ratio")
        if cr is not None:
            out.append(f"cratio:{cr}")
        cl = source.get("contrastive_lambda")
        if cl is not None:
            out.append(f"clambda:{cl}")
    return out
