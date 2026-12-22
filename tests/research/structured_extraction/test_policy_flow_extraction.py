"""Guards for the distilled-grounding flow re-extraction.

Plan: wiki/2026-08-05_distilled_grounding_plan.md

The experiment re-ran the fiction flow pipeline with the fine-tuned policies in
place of the Gemma-4-31B teacher. Its pipelines (COLM_flows_fiction_policy, a
prompt-identical clone of COLM_flows_fiction_prefetched_gemma4) and the COLM
prompts and stages it depended on live at tag colm-extraction-2026 since the lfpw
extraction stages replaced them (2026-12-20); the teacher-identity tests went
with them, as they can only hold at that tag.

Kept here:
  1. LoRA resolution: each tuned arm composes with a non-empty `lora_path`, and
     the base arm with none, under the current flow pipeline. A silently-empty
     `lora_path` turns tuned arms into copies of the base model.
  2. The contamination bookkeeping (the 503-chunk doubly-held-out set), which is
     about the training records, not the pipeline. It skips when they are not on
     disk.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

import research.dagspaces.structured_extraction

CONF_DIR = Path(research.dagspaces.structured_extraction.__file__).parent / "conf"

PIPELINE = "fiction_flows_prefetched"

ROOT = Path(__file__).resolve().parents[3]
M2_TRACES = ROOT / (
    "multirun/2026-07-28_grpo_m2_full/21-31-11/cell=full/"
    "grpo_only_online_external/outputs/grpo/checkpoint/reward_traces.jsonl"
)
K1_META = ROOT / "outputs/2026-07-31_k1_full/kto_metadata.json"

#: Measured 2026-08-05 from the two training records above. These are the
#: numbers the plan's contamination table is built on; if the artifacts change,
#: the plan's holdout claims change with them.
EXPECTED = {
    "kto_heldout": 599,
    "grpo_extract_chunks": 492,
    "grpo_books": {"1023", "11", "1342", "135"},
    "double_heldout": 503,
}


@pytest.mark.parametrize(
    "arm",
    ["qwen3.5-9b/sft-canonical", "qwen3.5-9b/m2-full-ckpt450",
     "qwen3.5-9b/k3-verdict"],
)
def test_tuned_arms_resolve_a_lora_path(arm):
    """Each tuned arm composes with a non-empty lora_path under the flow pipeline."""
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=[f"pipeline={PIPELINE}", f"model={arm}"],
        )
    lora = str(cfg.model.get("lora_path") or "")
    assert lora, f"{arm} composed with an empty lora_path under {PIPELINE}"


def test_base_arm_has_no_lora_path():
    """The control arm must be adapter-free, or it is not a control."""
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=[f"pipeline={PIPELINE}", "model=qwen3.5-9b/instruct"],
        )
    assert not str(cfg.model.get("lora_path") or "")


@pytest.mark.data
@pytest.mark.skipif(
    not (M2_TRACES.exists() and K1_META.exists()),
    reason="training records not on disk",
)
def test_contamination_bookkeeping_is_reproducible():
    """The plan's holdout table must be derivable, not remembered.

    chunk_id is per-book, so every key here is (source_id, chunk_id) — keying
    on chunk_id alone silently merges chunks across novels and was the first
    thing that went wrong when this was measured by hand.
    """
    grpo = set()
    with M2_TRACES.open() as fh:
        for line in fh:
            rec = json.loads(line)
            if rec.get("task_type") == "extract":
                grpo.add(f"{rec.get('source_id')}|{rec.get('chunk_id')}")

    held = set(json.loads(K1_META.read_text())["heldout_keys"])

    assert len(held) == EXPECTED["kto_heldout"]
    assert len(grpo) == EXPECTED["grpo_extract_chunks"]
    assert {k.split("|", 1)[0] for k in grpo} == EXPECTED["grpo_books"], (
        "GRPO's extract prompts span a different set of novels than the plan "
        "records; the book-level holdout claim needs re-deriving."
    )
    assert len(held - grpo) == EXPECTED["double_heldout"]
