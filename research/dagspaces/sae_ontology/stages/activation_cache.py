"""Stage 3: cache residual-stream activations in SAELens's own format.

Why we cache rather than let SAELens drive the model
----------------------------------------------------
``sae_lens/load_model.py`` accepts only ``HookedTransformer``, ``HookedMamba``
or ``AutoModelForCausalLM``. TransformerLens has no Gemma-4 architecture, so the
first is closed. The third works, but it re-runs the model for every SAE fit —
the width ladder is five fits per arm — and it cannot give us the
token-to-character table that the labels need. So we run the forward pass once
and hand SAELens a cache.

The format is read straight from ``sae_lens/cache_activations_runner.py``: a
HuggingFace ``datasets`` Arrow directory whose columns are the hook name, of
shape ``(context_size, d_in)``, plus ``token_ids`` of shape ``(context_size,)``.
Training reads it with ``use_cached_activations=True`` and
``cached_activations_path``.

The hook path
-------------
``AutoModelForCausalLM`` returns the multimodal wrapper for both Gemma-4
classes, so the decoder blocks live at ``model.language_model.layers.<i>``. That
was confirmed on 2026-08-16 by reading the 12B safetensors header: 677 tensors,
664 of them under ``model.language_model.layers``, ``d_model`` 3840.

A vision tower and an audio projection come along with the wrapper. They cost
memory and nothing else — a text-only forward never reaches them.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import pandas as pd

from ..keys import chunk_key_series

__all__ = [
    "MIN_EXPECTED_CHUNKS",
    "TEXT_TOWER_PATH",
    "TokenWindow",
    "plan_windows",
    "run_activation_cache",
    "truncate_to_hooked_layer",
]

# Confirmed by probe P1 on 2026-08-16. `AutoModelForCausalLM` returns
# `Gemma4UnifiedForConditionalGeneration`, whose children are ``model`` and
# ``lm_head``; ``model``'s children are ``language_model``, ``embed_vision`` and
# ``embed_audio``. So the text tower is ``model.language_model`` relative to the
# wrapper, and the decoder blocks hang off it as ``layers``.
TEXT_TOWER_PATH = "model.language_model"

# Preflight floor, same reasoning as in ontology_build: top100 holds 15,875
# chunks and fiction-10 holds ~1,600. A run that lands below this floor almost
# certainly picked up the wrong corpus.
MIN_EXPECTED_CHUNKS = 10_000


@dataclass
class TokenWindow:
    """One fixed-length row of the cache, and where its tokens came from."""

    chunk_key: str
    input_ids: list[int]
    offsets: list[tuple[int, int]]


def plan_windows(
    tokenizer: Any,
    texts: Sequence[str],
    chunk_keys: Sequence[str],
    *,
    context_size: int,
    drop_partial: bool = True,
    max_tokens: int | None = None,
) -> tuple[list[TokenWindow], dict[str, int]]:
    """Cut the corpus into fixed-length windows, keeping character offsets.

    Every SAELens cache row is exactly ``context_size`` tokens, so each chunk
    becomes several whole windows plus a remainder. The remainder is dropped by
    default rather than padded: padding would put meaningless positions into the
    SAE's training distribution, and those positions would then compete for
    features.

    The character offsets come from the fast tokenizer's ``offset_mapping``.
    They are what lets stage 7 join a firing feature back to a labelled span.

    ``chunk_keys`` must be the COMPOSITE ``(gutenberg_id, chunk_id)`` key, not
    the bare ``chunk_id`` — see ``research/dagspaces/sae_ontology/keys.py``.

    Returns ``(windows, counters)``. The counters record what was dropped.
    """
    if context_size <= 0:
        raise ValueError("context_size must be positive")

    windows: list[TokenWindow] = []
    counters = {
        "chunks": 0,
        "tokens_seen": 0,
        "tokens_kept": 0,
        "tokens_dropped_partial": 0,
        "chunks_too_short": 0,
    }

    for text, key in zip(texts, chunk_keys):
        text = str(text or "")
        if not text:
            counters["chunks_too_short"] += 1
            continue
        counters["chunks"] += 1

        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        ids = list(encoded["input_ids"])
        offsets = [tuple(o) for o in encoded["offset_mapping"]]
        counters["tokens_seen"] += len(ids)

        n_full = len(ids) // context_size
        if n_full == 0:
            counters["chunks_too_short"] += 1
            counters["tokens_dropped_partial"] += len(ids)
            continue

        for w in range(n_full):
            lo = w * context_size
            hi = lo + context_size
            windows.append(
                TokenWindow(
                    chunk_key=str(key),
                    input_ids=ids[lo:hi],
                    offsets=offsets[lo:hi],
                )
            )
            counters["tokens_kept"] += context_size

        remainder = len(ids) - n_full * context_size
        if remainder:
            if drop_partial:
                counters["tokens_dropped_partial"] += remainder
            else:
                raise NotImplementedError(
                    "drop_partial_windows=false is not implemented: padding would "
                    "put meaningless positions into the SAE training distribution"
                )

        if max_tokens is not None and counters["tokens_kept"] >= max_tokens:
            break

    return windows, counters


def truncate_to_hooked_layer(model: Any, max_layer: int) -> tuple[Any, int]:
    """Drop every decoder block past ``max_layer`` and return the text tower.

    Nothing above the deepest hooked block can change what we cache, so those
    weights only cost memory and time. At layer 25 of 48 this removes ~48% of
    the decoder, and returning the text tower also skips the 1.0B-parameter LM
    head — Gemma-4's vocabulary is 262,144 wide, so running the head would cost
    more than several decoder blocks for output we discard.

    Together those are what let the 12B cache on a 24 GB card rather than
    needing a 48 GB one.

    Returns ``(text_tower, n_layers_kept)``. Call the returned module, not the
    wrapper: it is where the embedding scaling Gemma applies lives.
    """
    tower = model.get_submodule(TEXT_TOWER_PATH)
    n_before = len(tower.layers)
    if max_layer >= n_before:
        raise ValueError(
            f"hook layer {max_layer} does not exist: the tower has {n_before} blocks"
        )
    tower.layers = tower.layers[: max_layer + 1]
    print(
        f"[activation_cache] truncated {n_before} -> {len(tower.layers)} blocks "
        f"(deepest hook is {max_layer}); LM head skipped",
        flush=True,
    )
    return tower, len(tower.layers)


def _token_index_rows(windows: Iterable[TokenWindow]) -> list[dict[str, Any]]:
    """Flatten windows into the (row, pos) -> character-span join table.

    ``row`` is the index into the final concatenated cache, so stage 7 can go
    from a feature firing at (row, pos) straight to a chunk and a character
    span, and from there to a label.

    Positions whose offset span is empty are skipped. A fast tokenizer emits
    ``(0, 0)`` for tokens with no source text, and those can never carry a
    label.
    """
    rows: list[dict[str, Any]] = []
    for row_idx, window in enumerate(windows):
        for pos, (start, end) in enumerate(window.offsets):
            if end <= start:
                continue
            rows.append(
                {
                    "row": row_idx,
                    "pos": pos,
                    "chunk_key": window.chunk_key,
                    "char_start": int(start),
                    "char_end": int(end),
                }
            )
    return rows


def run_activation_cache(
    chunks: pd.DataFrame,
    cfg: Any,
    model_dir: str,
    output_paths: dict[str, str],
) -> dict[str, Any]:
    """Run the model over the corpus and write the cache plus the token index."""
    import torch
    from datasets import Array2D, Dataset, Features, Sequence as HFSequence, Value
    from datasets import concatenate_datasets, load_from_disk
    from transformers import AutoModelForCausalLM, AutoTokenizer

    act_cfg = cfg.activations
    debug = bool(getattr(cfg.runtime, "debug", False))
    context_size = int(act_cfg.context_size)
    layers = [int(x) for x in act_cfg.layers]
    template = str(cfg.model_defaults.hook_module_template)

    if not debug and len(chunks) < MIN_EXPECTED_CHUNKS:
        raise ValueError(
            f"chunk corpus has {len(chunks)} rows, below the top100 floor of "
            f"{MIN_EXPECTED_CHUNKS}. Check the corpus path — see "
            "feedback_submitit_env_not_forwarded."
        )

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError(
            "A fast tokenizer is required: the character offsets it returns are "
            "the only link from a cached activation back to a labelled span."
        )

    windows, counters = plan_windows(
        tokenizer,
        list(chunks["article_text"]),
        # ⚠️ The COMPOSITE key. `chunk_id` restarts per book, so a token_index
        # keyed on it would join a labelled span to another book's tokens.
        list(chunk_key_series(chunks)),
        context_size=context_size,
        drop_partial=bool(act_cfg.drop_partial_windows),
        max_tokens=int(act_cfg.max_tokens) if act_cfg.max_tokens else None,
    )
    if not windows:
        raise RuntimeError("plan_windows produced no windows — check context_size")
    print(
        f"[activation_cache] {len(windows)} windows x {context_size} tokens "
        f"= {len(windows) * context_size} tokens",
        flush=True,
    )

    truncate = bool(act_cfg.get("truncate_to_hooked_layer", True))
    placement = str(act_cfg.get("placement", "truncate_then_place"))

    # `device_map="auto"` places blocks while loading, so it sizes the model at
    # its FULL layer count and offloads the overflow to CPU — even though the
    # blocks above the hook are about to be thrown away. On the 12B at layer 25
    # that overflow happened to be entirely above the hook, and the two paths
    # measured equal (4093 vs 4246 tokens/s). `truncate_then_place` is the
    # default because it *guarantees* every block below the hook is GPU-resident,
    # which `auto` does not promise for a deeper hook. See conf/config.yaml.
    load_device_map = None if (truncate and placement == "truncate_then_place") else "auto"

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        device_map=load_device_map,
        trust_remote_code=True,
    )
    model.eval()

    # Hook names stay full-wrapper paths, so the cache column names do not
    # change when truncation is on or off.
    hook_names = {layer: template.format(layer=layer) for layer in layers}
    forward_module = model
    if truncate:
        forward_module, _ = truncate_to_hooked_layer(model, max(layers))

    if load_device_map is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        forward_module.to(device)
        print(f"[activation_cache] placed the truncated tower on {device}", flush=True)
    captured: dict[int, Any] = {}

    def _make_hook(layer: int):
        def _hook(_module, _args, output):
            # A decoder block returns either the hidden states or a tuple whose
            # first element is them.
            captured[layer] = output[0] if isinstance(output, tuple) else output

        return _hook

    handles = []
    for layer, name in hook_names.items():
        handles.append(model.get_submodule(name).register_forward_hook(_make_hook(layer)))

    d_in = int(model.config.text_config.hidden_size)
    dtype_name = str(act_cfg.dtype)
    features = Features(
        {
            **{
                hook_names[layer]: Array2D(
                    shape=(context_size, d_in), dtype=dtype_name
                )
                for layer in layers
            },
            "token_ids": HFSequence(Value("int32"), length=context_size),
        }
    )

    cache_path = output_paths["cache"]
    tmp_path = f"{cache_path}.shards"
    shutil.rmtree(tmp_path, ignore_errors=True)
    os.makedirs(tmp_path, exist_ok=True)

    batch_size = int(act_cfg.batch_size)
    shard_rows = int(act_cfg.shard_rows)
    buffer: dict[str, list[Any]] = {k: [] for k in features}
    shard_paths: list[str] = []

    def _flush() -> None:
        if not buffer["token_ids"]:
            return
        shard = Dataset.from_dict(dict(buffer), features=features)
        path = os.path.join(tmp_path, f"shard_{len(shard_paths):05d}")
        shard.save_to_disk(path)
        shard_paths.append(path)
        for key in buffer:
            buffer[key].clear()
        print(f"[activation_cache] wrote {path}", flush=True)

    forward_seconds = 0.0
    try:
        with torch.inference_mode():
            forward_start = time.time()
            for lo in range(0, len(windows), batch_size):
                batch = windows[lo : lo + batch_size]
                input_ids = torch.tensor(
                    [w.input_ids for w in batch], dtype=torch.long
                ).to(forward_module.device)
                captured.clear()
                # use_cache=False: nothing here generates, and a KV cache sized
                # for the full layer count would be allocated for blocks that
                # truncation has already removed.
                forward_module(input_ids=input_ids, use_cache=False)

                for layer in layers:
                    acts = captured[layer].to(torch.float16).cpu().numpy()
                    buffer[hook_names[layer]].extend(list(acts))
                buffer["token_ids"].extend([w.input_ids for w in batch])

                if len(buffer["token_ids"]) >= shard_rows:
                    _flush()
            forward_seconds = time.time() - forward_start
        _flush()
    finally:
        for handle in handles:
            handle.remove()

    shutil.rmtree(cache_path, ignore_errors=True)
    if len(shard_paths) == 1:
        shutil.move(shard_paths[0], cache_path)
    else:
        merged = concatenate_datasets([load_from_disk(p) for p in shard_paths])
        merged.save_to_disk(cache_path)
    shutil.rmtree(tmp_path, ignore_errors=True)

    index_df = pd.DataFrame(_token_index_rows(windows))
    index_df.to_parquet(output_paths["token_index"], index=False)

    payload: dict[str, Any] = {
        "model_dir": model_dir,
        "hook_names": list(hook_names.values()),
        "d_in": d_in,
        "context_size": context_size,
        "rows": len(windows),
        "tokens": len(windows) * context_size,
        "token_index_rows": int(len(index_df)),
        "dtype": dtype_name,
        "placement": placement if truncate else "auto",
        "truncated": truncate,
        "forward_seconds": round(forward_seconds, 1),
        "forward_tokens_per_second": round(
            (len(windows) * context_size) / forward_seconds, 1
        )
        if forward_seconds > 0
        else 0.0,
        "planner": counters,
    }
    with open(output_paths["stats"], "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print(
        f"[activation_cache] cache={cache_path} rows={len(windows)} "
        f"d_in={d_in} hooks={list(hook_names.values())}",
        flush=True,
    )
    print(
        f"[activation_cache] forward {forward_seconds:.1f}s = "
        f"{payload['forward_tokens_per_second']:.0f} tokens/s "
        f"(placement={payload['placement']}, truncated={truncate})",
        flush=True,
    )
    return payload
