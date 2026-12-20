"""Stage 1: give the downstream stages one dense HF model directory.

Three of the four arms need nothing done. `gemma-4-12b/instruct`,
`gemma-4-31b/instruct` and `qwen3.5-9b/instruct` are dense checkpoints already,
so this stage links them into place.

The A2 arm is the exception. `gemma-4-12b/sft-canonical-ckpt{171,342,513}` set
``model_source`` to the stock 12B and ``lora_path`` to the adapter, so the two
must be merged before an SAE can read a residual stream from them.

⚠️ Never point this at the bare ``gemma-4-12b/sft-canonical.yaml``. That config
comes from the 2026-07-15 run, which predates the 2026-07-18 template fix, so it
carries the Gemma-3-template defect recorded in
``project_gemma4_sft_template_bug``. This stage refuses it by name.
"""

from __future__ import annotations

import os
from typing import Any

__all__ = ["INVALID_LORA_MARKERS", "run_merge_checkpoint"]

# Adapter directories from SFT runs that predate the 2026-07-18 Gemma-4 template
# fix. Those adapters trained against the Gemma-3 template, whose control tokens
# are absent from the Gemma-4 vocabulary, so every activation read from them
# would be off-distribution.
INVALID_LORA_MARKERS = ("2026-07-15_sft_canonical_gemma4",)


def _assert_adapter_is_valid(lora_path: str) -> None:
    for marker in INVALID_LORA_MARKERS:
        if marker in lora_path:
            raise ValueError(
                f"Refusing LoRA adapter '{lora_path}': it comes from the "
                f"pre-2026-07-18 run '{marker}', which trained against the "
                "Gemma-3 template (see project_gemma4_sft_template_bug). Use a "
                "sft-canonical-ckpt{171,342,513} config instead."
            )


def run_merge_checkpoint(cfg: Any, output_path: str) -> dict[str, Any]:
    """Produce a dense model directory at ``output_path``.

    Returns metadata describing what happened, so the manifest records whether
    a merge ran or the source was linked through.
    """
    model_cfg = cfg.model
    model_source = str(model_cfg.model_source)
    lora_path = model_cfg.get("lora_path") if hasattr(model_cfg, "get") else None
    lora_path = str(lora_path) if lora_path else ""

    if not os.path.isdir(model_source):
        raise FileNotFoundError(f"model_source is not a directory: {model_source}")

    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    if not lora_path:
        # Dense already. A symlink keeps the DAG's output contract without
        # copying tens of gigabytes.
        if os.path.islink(output_path) or os.path.exists(output_path):
            if os.path.islink(output_path):
                os.unlink(output_path)
            else:
                raise FileExistsError(
                    f"Refusing to replace a real path at {output_path}"
                )
        os.symlink(model_source, output_path)
        print(
            f"[merge_checkpoint] dense checkpoint, linked {output_path} "
            f"-> {model_source}",
            flush=True,
        )
        return {
            "merged": False,
            "model_source": model_source,
            "lora_path": "",
            "model_dir": output_path,
        }

    _assert_adapter_is_valid(lora_path)
    if not os.path.isdir(lora_path):
        raise FileNotFoundError(f"lora_path is not a directory: {lora_path}")

    print(
        f"[merge_checkpoint] merging {lora_path} into {model_source}", flush=True
    )
    _merge(model_source, lora_path, output_path)
    return {
        "merged": True,
        "model_source": model_source,
        "lora_path": lora_path,
        "model_dir": output_path,
    }


def _merge(model_source: str, lora_path: str, output_path: str) -> None:
    """Merge a LoRA adapter into its backbone and save the result.

    Kept as a separate function so the surrounding policy — the invalid-adapter
    refusal and the dense-checkpoint link — stays testable without torch.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        model_source,
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, lora_path)
    merged = model.merge_and_unload()

    os.makedirs(output_path, exist_ok=True)
    merged.save_pretrained(output_path, safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained(model_source, trust_remote_code=True)
    tokenizer.save_pretrained(output_path)
    print(f"[merge_checkpoint] wrote merged model to {output_path}", flush=True)
