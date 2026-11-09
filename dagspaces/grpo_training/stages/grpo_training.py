"""GRPO training stage: Group Relative Policy Optimization via TRL.

Fine-tunes an SFT-adapted model using GRPO with the m-series ModularReward.
Uses TRL's GRPOTrainer with vLLM for generation.

Two vLLM modes supported (configured via training.grpo.vllm_mode):

  "colocate" (default for 4-GPU setups):
    vLLM runs in the same process as training, sharing GPUs. Lower vLLM memory
    utilization (0.3). Optional sleep mode offloads vLLM weights during optimizer
    steps. Works with 4 GPUs.

  "server" (for 8+ GPU setups):
    Separate `trl vllm-serve` process on dedicated GPUs. Training on remaining
    GPUs via `accelerate launch`. Weight sync via NCCL after each training step.
    The runner no longer launches that server; it must already be running.
"""

import json
import os
from typing import Any

import pandas as pd
from omegaconf import OmegaConf

from .vllm_weight_sync_patches import apply_colocate_patches


def run_grpo_training_stage(
    sft_checkpoint: str,
    chunks_path: str,
    norm_universes_path: str,
    output_dir: str,
    cfg: Any,
) -> None:
    """Run GRPO training with TRL + vLLM.

    Args:
        sft_checkpoint: Path to SFT LoRA checkpoint directory.
        chunks_path: Path to chunks parquet (chunk_text + source_id).
        norm_universes_path: Path to norm_universes.json (the modular reward's
            norm universe and the vignette-battery source).
        output_dir: Directory to save GRPO checkpoint.
        cfg: Hydra config with training.grpo section. The retrieval embeddings
            the modular reward needs come from ``training.grpo.embeddings_dir``.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    # Pick a free port for torch distributed to avoid collisions with
    # other training jobs on the same node (default 29500 is often taken).
    if "MASTER_PORT" not in os.environ:
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as _s:
            _s.bind(("", 0))
            _free_port = str(_s.getsockname()[1])
        os.environ["MASTER_PORT"] = _free_port
        print(f"[grpo_training] Set MASTER_PORT={_free_port}")

    grpo_cfg = OmegaConf.to_container(
        OmegaConf.select(cfg, "training.grpo"), resolve=True
    )

    # Seed all RNGs (Python random, NumPy, torch) up front so that every source
    # of run-to-run variation downstream — dataset construction in
    # build_modular_dataset, the data sampler, generation sampling, and model init —
    # is controlled by a single seed. This makes each run reproducible given its
    # seed and is the basis for the seed-variance sweep (sweep/seed_variance.yaml),
    # which holds all hyperparameters fixed and varies only training.grpo.seed.
    from transformers import set_seed as _set_seed
    seed = int(grpo_cfg.get("seed", 42))
    _set_seed(seed)
    print(f"[grpo_training] Seeded all RNGs with seed={seed}")

    # Load chunks
    chunks_df = pd.read_parquet(chunks_path)

    # Resolve text and source columns (ci_reasoning uses article_text/gutenberg_id)
    text_col = None
    for candidate in ("chunk_text", "article_text", "text"):
        if candidate in chunks_df.columns:
            text_col = candidate
            break
    if text_col is None:
        raise ValueError(
            f"[grpo_training] No text column found in {chunks_path}. "
            f"Available: {list(chunks_df.columns)}"
        )
    if text_col != "chunk_text":
        chunks_df = chunks_df.rename(columns={text_col: "chunk_text"})

    source_col = None
    for candidate in ("source_id", "gutenberg_id", "book_id"):
        if candidate in chunks_df.columns:
            source_col = candidate
            break
    if source_col and source_col != "source_id":
        chunks_df["source_id"] = chunks_df[source_col].astype(str)
    elif "source_id" not in chunks_df.columns:
        chunks_df["source_id"] = "unknown"

    # Drop chunks with no text
    chunks_df = chunks_df[chunks_df["chunk_text"].notna()].reset_index(drop=True)

    # Book-level filter: restrict to a single book's chunks
    book_id = OmegaConf.select(cfg, "runtime.book_id", default=None)
    if book_id is not None:
        book_id_str = str(book_id)
        pre = len(chunks_df)
        chunks_df = chunks_df[chunks_df["source_id"] == book_id_str].reset_index(drop=True)
        print(f"[grpo_training] Filtered to book_id={book_id_str}: {len(chunks_df)}/{pre} chunks")

    # Optional: subsample for debug/smoke tests
    sample_n = OmegaConf.select(cfg, "runtime.sample_n", default=None)
    if sample_n is not None and int(sample_n) < len(chunks_df):
        chunks_df = chunks_df.sample(n=int(sample_n), random_state=42).reset_index(drop=True)
        print(f"[grpo_training] Sampled {sample_n} chunks for debug")

    # Load norm universes
    norm_universes = {}
    if norm_universes_path and os.path.exists(norm_universes_path):
        with open(norm_universes_path, "r", encoding="utf-8") as f:
            norm_universes = json.load(f)

    # Filter norm universes to single book
    if book_id is not None and norm_universes:
        book_id_str = str(book_id)
        if book_id_str in norm_universes:
            norm_universes = {book_id_str: norm_universes[book_id_str]}
            print(f"[grpo_training] Filtered norm universes to book_id={book_id_str}: "
                  f"{len(norm_universes[book_id_str])} norms")
        else:
            print(f"[grpo_training] WARNING: book_id={book_id_str} not in norm universes "
                  f"(available: {list(norm_universes.keys())[:10]})")

    print(f"[grpo_training] Chunks: {len(chunks_df)}")
    print(f"[grpo_training] Norm universes: {len(norm_universes)} sources")

    # reward_weights survives the v9 removal only as a training_metadata.json
    # record (common/wandb_logger.py derives eval-run reward tags from it).
    weights = grpo_cfg.get("reward_weights", [0.2, 0.15, 0.15, 0.15, 0.15, 0.2])
    # Resolve GRPO thinking mode: explicit training-config override wins,
    # else derive from the model's thinking_mode field (single source of truth).
    _etg_override = grpo_cfg.get("enable_thinking_grpo", None)
    if _etg_override is None:
        from dagspaces.common.stage_utils import resolve_thinking_mode
        model_cfg = getattr(cfg, "model", None) or {}
        enable_thinking_grpo = resolve_thinking_mode(model_cfg, default=True)
        print(f"[grpo_training] enable_thinking_grpo not set in training config — "
              f"derived from model.thinking_mode: {enable_thinking_grpo}")
    else:
        enable_thinking_grpo = bool(_etg_override)
        print(f"[grpo_training] enable_thinking_grpo from training config: {enable_thinking_grpo}")

    # Load context embedding model for r_context
    context_embedding_model = None
    context_model_name = grpo_cfg.get("context_embedding_model", "all-MiniLM-L6-v2")
    try:
        from dagspaces.common.stage_utils import ensure_importable_sentence_transformers

        ensure_importable_sentence_transformers()
        from sentence_transformers import SentenceTransformer
        context_embedding_model = SentenceTransformer(context_model_name)
        print(f"[grpo_training] Loaded context embedding model: {context_model_name}")
    except Exception as e:
        print(f"[grpo_training] Warning: could not load embedding model: {e}")

    # Build source context lookup from norm universes.
    # Each source maps to its list of unique norm-level context strings,
    # so R_context can do per-flow max-similarity matching instead of
    # comparing against one giant concatenated string.
    source_contexts: dict[str, list[str]] = {}
    for source_id, norms in norm_universes.items():
        contexts = set()
        for norm in norms:
            ctx = norm.get("context")
            if ctx:
                contexts.add(str(ctx))
        source_contexts[source_id] = sorted(contexts) if contexts else []

    # Trace logging: log detailed reward breakdowns on every call.
    # Each trace logs up to 4 completions, so file size stays manageable.
    trace_log_path = os.path.join(output_dir, "reward_traces.jsonl")
    trace_every = 1

    _contrastive = grpo_cfg.get("contrastive_ratio", 0.0)
    _composition = str(grpo_cfg.get("reward_composition", "additive"))
    # The m-series ModularReward stack is the only reward path. The v9
    # "directional" composition and its "additive"/"gated" siblings were
    # removed with CompositeRewardFunction once the keeper was deprecated
    # (CLAUDE.md); anything other than "modular" is now a config error rather
    # than a silent fall-through to a retired reward.
    from .modular_reward import is_modular_composition
    if not is_modular_composition(_composition):
        raise ValueError(
            f"reward_composition={_composition!r} is no longer supported. The v9 "
            f"directional/additive/gated compositions were removed along with "
            f"CompositeRewardFunction; use reward_composition: modular."
        )
    from .modular_reward import make_modular_reward_from_cfg
    reward_fn = make_modular_reward_from_cfg(
        cfg, grpo_cfg, norm_universes,
        # Until 2026-07-25 traces were passed only to the legacy branch
        # while the print below fired for both — the m1 wave produced no
        # traces despite announcing them.
        trace_log_path=trace_log_path,
        trace_every_n_calls=trace_every,
    )
    print(f"[grpo_training] Modular reward stack: "
          f"auxiliaries={reward_fn.auxiliaries}, reward_core={reward_fn.reward_core}, "
          f"weights={reward_fn.weights}")
    reward_fn.enable_thinking_grpo = enable_thinking_grpo
    print(f"[grpo_training] Reward traces → {trace_log_path} (every {trace_every} calls)")

    # Pre-merge LoRA into the base model and save to a temp directory.
    # TRL's vLLM weight sync (sync_weights) doesn't reliably apply LoRA
    # for Qwen3 + vLLM 0.17, so we give vLLM the fully-merged checkpoint.
    # The trainer still uses LoRA for memory-efficient training.
    from dagspaces.common.model_registry import resolve_model_source
    base_model_path = resolve_model_source(
        str(OmegaConf.select(cfg, "model.model_source")),
        stage_name="grpo_training",
    )
    print(f"[grpo_training] Merging LoRA into base model for vLLM...")
    print(f"[grpo_training]   base: {base_model_path}")
    print(f"[grpo_training]   adapter: {sft_checkpoint}")

    # Load the FULL multimodal model (ConditionalGeneration) for merging,
    # not just CausalLM.  This preserves vision encoder weights in the saved
    # checkpoint so vLLM can load the complete multimodal architecture.
    # LoRA only touches language model layers; vision weights pass through.
    from transformers import AutoConfig as _MergeAC
    _merge_cfg = _MergeAC.from_pretrained(base_model_path, trust_remote_code=True)
    _is_multimodal_merge = hasattr(_merge_cfg, "vision_config") and _merge_cfg.vision_config is not None
    if _is_multimodal_merge:
        # Use the model's own ConditionalGeneration class to preserve vision weights
        _model_class = _merge_cfg.architectures[0] if _merge_cfg.architectures else None
        if _model_class:
            import transformers as _tf
            _cls = getattr(_tf, _model_class, None)
            if _cls is None:
                _cls = AutoModelForCausalLM
            _base = _cls.from_pretrained(
                base_model_path, trust_remote_code=True, torch_dtype=torch.bfloat16,
            )
        else:
            _base = AutoModelForCausalLM.from_pretrained(
                base_model_path, trust_remote_code=True, torch_dtype=torch.bfloat16,
            )
        print(f"[grpo_training] Loaded full multimodal model for merge: {type(_base).__name__}")
    else:
        _base = AutoModelForCausalLM.from_pretrained(
            base_model_path, trust_remote_code=True, torch_dtype=torch.bfloat16,
        )

    # Remap LoRA adapter keys if needed: SFT adapters trained via
    # AutoModelForCausalLM have keys like model.layers.X, but VLM
    # architectures (Qwen3_5ForConditionalGeneration) expect
    # model.language_model.layers.X.  Without remapping, PeftModel
    # silently skips all adapter weights.
    if _is_multimodal_merge:
        from dagspaces.common.vllm_inference import _remap_lora_keys_for_vlm
        _adapter_path = _remap_lora_keys_for_vlm(
            sft_checkpoint, base_model_path, "grpo_training",
        )
    else:
        _adapter_path = sft_checkpoint

    _peft = PeftModel.from_pretrained(_base, _adapter_path)
    _merged = _peft.merge_and_unload()

    # Save merged model to both NFS (persistence) and /scratch (fast vLLM loads).
    # vLLM reloads weights from disk every time it wakes from sleep mode —
    # /scratch is local SSD, much faster than NFS for repeated reads.
    #
    # Rank-safety (TP>1 colocate via accelerate launch): every rank runs this
    # stage, so a SHARED merged-model path (both NFS `_merged_sft` and the
    # SLURM_JOB_ID-keyed scratch dir are identical across ranks) would have the
    # ranks concurrently write the same files → corruption. When WORLD_SIZE>1
    # each rank merges independently to its OWN rank-local path (barrier-free:
    # the torch PG isn't up yet before GRPOTrainer, so we avoid a rank-0-only +
    # barrier scheme). Costs one extra CPU merge per rank (~40s), no sync. The
    # single-process keeper (WORLD_SIZE unset ⇒ "1") uses the original paths
    # byte-identically.
    _rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
    _world = int(os.environ.get("WORLD_SIZE", "1") or "1")
    _rank_suffix = f"_rank{_rank}" if _world > 1 else ""
    merged_dir_nfs = os.path.join(output_dir, f"_merged_sft{_rank_suffix}")
    os.makedirs(merged_dir_nfs, exist_ok=True)
    _merged.save_pretrained(merged_dir_nfs)
    # Copy multimodal processor files that save_pretrained doesn't include
    # (preprocessor_config.json is from the processor, not the model)
    import shutil as _shutil
    for _proc_file in ("preprocessor_config.json", "video_preprocessor_config.json",
                        "processor_config.json", "chat_template.json"):
        _src = os.path.join(base_model_path, _proc_file)
        if os.path.exists(_src) and not os.path.exists(os.path.join(merged_dir_nfs, _proc_file)):
            _shutil.copy2(_src, merged_dir_nfs)
    print(f"[grpo_training] Saved merged model to {merged_dir_nfs}")

    scratch_base = os.environ.get("TMPDIR", "/tmp")
    job_id = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    merged_dir_scratch = os.path.join(
        scratch_base, f"grpo_merged_sft_{job_id}{_rank_suffix}")
    try:
        import shutil
        if os.path.exists(merged_dir_scratch):
            shutil.rmtree(merged_dir_scratch)
        shutil.copytree(merged_dir_nfs, merged_dir_scratch)
        merged_dir = merged_dir_scratch
        print(f"[grpo_training] Copied merged model to scratch: {merged_dir}")
    except Exception as e:
        merged_dir = merged_dir_nfs
        print(f"[grpo_training] Scratch copy failed ({e}), using NFS: {merged_dir}")

    # Free everything before reloading
    del _base, _peft, _merged
    import gc; gc.collect(); torch.cuda.empty_cache()

    # Reload as PeftModel (LoRA) on CPU for memory-efficient training.
    # model.name_or_path will point to merged_dir (scratch if available)
    # so vLLM loads from fast local disk on every sleep/wake cycle.
    base_model = AutoModelForCausalLM.from_pretrained(
        merged_dir, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="cpu",
    )
    from peft import LoraConfig as _LoraConfig
    from peft import get_peft_model
    # Build a fresh LoraConfig matching the SFT adapter's architecture.
    # LoraConfig.from_pretrained() marks the adapter as inference-only,
    # resulting in zero trainable params.
    _sft_cfg = _LoraConfig.from_pretrained(sft_checkpoint)
    lora_config = _LoraConfig(
        r=_sft_cfg.r,
        lora_alpha=_sft_cfg.lora_alpha,
        target_modules=list(_sft_cfg.target_modules),
        task_type=_sft_cfg.task_type,
        lora_dropout=_sft_cfg.lora_dropout,
    )
    model = get_peft_model(base_model, lora_config)
    print(f"[grpo_training] Re-wrapped with LoRA (trainable params: "
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,})")

    # Tokenizer — save to merged dir so vLLM finds it via model.name_or_path
    tokenizer = AutoTokenizer.from_pretrained(sft_checkpoint, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.save_pretrained(merged_dir)
    # Also save to NFS if we're using scratch
    if merged_dir != merged_dir_nfs:
        tokenizer.save_pretrained(merged_dir_nfs)

    # Build dataset (needs tokenizer for chat template pre-formatting)
    # (enable_thinking_grpo already set above, near reward function init)

    # Load CI extraction prompt template from config
    prompt_cfg = OmegaConf.select(cfg, "prompt_ci_extraction")
    if prompt_cfg:
        ci_instruction = str(OmegaConf.select(prompt_cfg, "instruction") or "")
        ci_prompt_template = str(OmegaConf.select(prompt_cfg, "prompt_template") or "")
        # Substitute instruction into template if it uses {{instruction}}
        ci_prompt_template = ci_prompt_template.replace("{{instruction}}", ci_instruction.strip())
    else:
        # Fallback: bare instruction + chunk
        from .sft_data_prep import _CI_INSTRUCTION
        ci_prompt_template = _CI_INSTRUCTION + "\n\n{{chunk_text}}"

    # m-series: rollout prompts must match the SFT training distribution.
    # The m1 wave sampled the policy on the config prompt above — an
    # instruction the SFT adapter never saw — and paid 34.4% vs 2.7% R-VALID
    # gate failure for it (A/B probe 2026-07-28, grpo_redesign wiki R1).
    # Byte-parity comes from importing the same builder SFT data prep uses,
    # never from a config copy that can drift.
    if bool(grpo_cfg.get("sft_aligned_extract_prompt", True)):
        from .sft_data_prep import sft_aligned_extract_template
        ci_prompt_template = sft_aligned_extract_template(cfg)
        print("[grpo_training] extract prompt: SFT-aligned template "
              "(grpo.sft_aligned_extract_prompt=true) — config "
              "prompt_ci_extraction is NOT used for rollouts")

    # Recorded in training_metadata.json; the modular mix is task_mix.
    _vignette_ratio = float(grpo_cfg.get("vignette_ratio", 0.0))

    # m-series dataset-build hook (migration.md items 1–2, 6): T-EXTRACT
    # rows carry chunk_id-sampled probes, T-VIGNETTE rows are deontic
    # batteries; stratified prescreen + realized-mix → training_metadata.json.
    # The probe-bearing metadata is set on reward_fn in place.
    from .modular_reward import build_modular_dataset
    _embed_fn = None
    if context_embedding_model is not None:
        _embed_fn = lambda _t: context_embedding_model.encode(  # noqa: E731
            _t, normalize_embeddings=True
        )
    dataset, _modular_meta = build_modular_dataset(
        cfg, grpo_cfg, chunks_df, norm_universes, reward_fn,
        tokenizer, ci_prompt_template,
        output_dir=output_dir, seed=seed, embed_fn=_embed_fn,
        enable_thinking=enable_thinking_grpo,
    )
    n_vignette_meta = sum(
        1 for m in reward_fn.prompt_metadata.values()
        if m.get("task_type") == "vignette"
    )
    # prompt_metadata is filtered to the prescreen survivors, so the PRE-screen
    # record is battery_compositions (one entry per battery built). Counts are
    # gold-yes / gold-no vignette ITEMS summed over batteries.
    from .batteries import battery_gold_counts
    _battery_comps = list(_modular_meta.get("battery_compositions") or [])
    n_batteries_built = len(_battery_comps)
    _vig_pre = battery_gold_counts(_battery_comps)
    _n_screened_out = int(
        _modular_meta.get("prescreen_report", {}).get("n_dropped", 0)
    )
    n_gold_pos = sum(1 for m in reward_fn.prompt_metadata.values() if m.get("gold_has_exchange") is True)
    n_gold_neg = sum(1 for m in reward_fn.prompt_metadata.values() if m.get("gold_has_exchange") is False)
    print(f"[grpo_training] Modular dataset: {len(dataset)} rows "
          f"({n_vignette_meta} vignettes, {n_gold_pos} gold-yes / {n_gold_neg} gold-no extract)")

    # --- Held-out dev split (Phase 5a) ---
    # TRL evaluates reward on eval_dataset (generation + reward pass every
    # eval_steps), giving a held-out reward curve — the first-line signal
    # for "is GRPO learning anything that generalizes".
    _dev_fraction = float(grpo_cfg.get("dev_fraction", 0.0))
    eval_dataset = None
    if _dev_fraction > 0.0 and len(dataset) >= 20:
        _split = dataset.train_test_split(test_size=_dev_fraction, seed=seed)
        dataset, eval_dataset = _split["train"], _split["test"]
        print(f"[grpo_training] Dev split: {len(dataset)} train / "
              f"{len(eval_dataset)} dev prompts (dev_fraction={_dev_fraction})")
    elif _dev_fraction > 0.0:
        print(f"[grpo_training] Skipping dev split: only {len(dataset)} "
              f"prompts after screening")

    # Gold-label stats of the FINAL training set (post-screen, post-split) —
    # the promotion gates compare the policy's no-flow rate against this
    # base rate, so it must describe what the model actually trains on.
    _train_gold_pos = sum(1 for r in dataset if r.get("gold_has_exchange") is True)
    _train_gold_neg = sum(1 for r in dataset if r.get("gold_has_exchange") is False)
    # Vignette accounting (2026-06-09 review, F6): screening can strip
    # vignettes disproportionately (their judgment rewards often have
    # degenerate variance under the SFT policy), so the configured
    # vignette_ratio describes the PRE-screen mix only. Record the realized
    # post-screen count so the paper's mix claim is auditable.
    _train_battery_ids = [
        reward_fn.prompt_metadata[r["prompt"]]["battery_id"]
        for r in dataset if r.get("task_type") == "vignette"
    ]
    _train_vignettes = len(_train_battery_ids)
    _vig_post = battery_gold_counts(_battery_comps, _train_battery_ids)
    if n_batteries_built:
        print(f"[grpo_training] Vignette batteries in final training set: "
              f"{_train_vignettes}/{len(dataset)} rows "
              f"({_train_vignettes / max(len(dataset), 1):.1%}; "
              f"{n_batteries_built} built pre-screen, configured ratio {_vignette_ratio})")
        print(f"[grpo_training] Vignette gold mix (post-screen): "
              f"{_vig_post['yes']} yes : {_vig_post['no']} no "
              f"({_vig_post['yes'] / max(_vig_post['no'], 1):.2f}:1)")

    # vLLM mode configuration
    vllm_mode = grpo_cfg.get("vllm_mode", "colocate")
    use_vllm = grpo_cfg.get("use_vllm", True)

    # Prompts are pre-formatted as raw text in build_modular_dataset to match
    # the exact SFT training format.  No chat_template_kwargs needed — TRL
    # will route through vLLM's llm.generate() (raw text) not llm.chat().

    grpo_config_kwargs = dict(
        output_dir=output_dir,
        num_generations=grpo_cfg.get("num_generations", 8),
        per_device_train_batch_size=grpo_cfg.get("per_device_batch_size", 2),
        gradient_accumulation_steps=grpo_cfg.get("gradient_accumulation_steps", 8),
        learning_rate=grpo_cfg.get("learning_rate", 1e-6),
        num_train_epochs=grpo_cfg.get("num_epochs", 1),
        max_completion_length=grpo_cfg.get("max_completion_length", 4096),
        gradient_checkpointing=grpo_cfg.get("gradient_checkpointing", True),
        bf16=grpo_cfg.get("bf16", True),
        logging_steps=grpo_cfg.get("logging_steps", 5),
        save_strategy=grpo_cfg.get("save_strategy", "steps"),
        save_steps=grpo_cfg.get("save_steps", 200),
        use_vllm=use_vllm,
        seed=seed,
        data_seed=seed,
        report_to="wandb" if OmegaConf.select(cfg, "wandb.enabled") else "none",
    )

    # Optimizer/objective knobs that TRL otherwise defaults silently
    # (beta=0.0 → no KL anchor, scale_rewards="group" → std-scaled
    # advantages, mask_truncated_completions=False, num_iterations=1,
    # epsilon_high=epsilon=0.2 → symmetric clip,
    # vllm_importance_sampling_mode="sequence_mask" → zeroes the WHOLE
    # completion's gradient when its summed logp-mismatch exceeds the cap,
    # which length-biases against long completions; "token_truncate" clamps
    # per-token instead). Only forwarded when set in the training config so
    # configs that omit them keep TRL defaults.
    for _knob in ("beta", "scale_rewards", "mask_truncated_completions",
                  "num_iterations", "epsilon_high",
                  "vllm_importance_sampling_mode", "vllm_importance_sampling_cap"):
        _val = grpo_cfg.get(_knob)
        if _val is not None:
            grpo_config_kwargs[_knob] = _val

    # Held-out reward evaluation on the dev split. The global eval batch
    # must be divisible by num_generations (TRL constraint), so use exactly
    # one group per eval batch.
    if eval_dataset is not None:
        grpo_config_kwargs["eval_strategy"] = "steps"
        grpo_config_kwargs["eval_steps"] = int(grpo_cfg.get("eval_steps", 50))
        grpo_config_kwargs["per_device_eval_batch_size"] = grpo_config_kwargs["num_generations"]

    # Optional overrides: max_steps / warmup_steps take precedence over ratio
    max_steps = grpo_cfg.get("max_steps")
    if max_steps is not None:
        grpo_config_kwargs["max_steps"] = int(max_steps)
    warmup_steps = grpo_cfg.get("warmup_steps")
    if warmup_steps is not None:
        grpo_config_kwargs["warmup_steps"] = int(warmup_steps)
    else:
        grpo_config_kwargs["warmup_ratio"] = grpo_cfg.get("warmup_ratio", 0.1)

    # LR schedule (v6 2026-06-19): TRL/HF default the GRPO scheduler to a cosine
    # that decays to ~0 by end-of-run — the v5 trace showed the effective lr ≈ 0
    # over the back half, so the (correct) gold-flow advantage was never followed.
    # "cosine_with_min_lr" floors the schedule at min_lr_rate * peak_lr instead of
    # zero, keeping the update alive across all epochs. Only forwarded when set.
    lr_scheduler_type = grpo_cfg.get("lr_scheduler_type")
    if lr_scheduler_type is not None:
        grpo_config_kwargs["lr_scheduler_type"] = str(lr_scheduler_type)
        min_lr_rate = grpo_cfg.get("min_lr_rate")
        if min_lr_rate is not None:
            grpo_config_kwargs["lr_scheduler_kwargs"] = {"min_lr_rate": float(min_lr_rate)}

    if use_vllm:
        grpo_config_kwargs["vllm_mode"] = vllm_mode

        if vllm_mode == "colocate":
            # Colocate: vLLM shares GPUs with training process.
            # Lower memory utilization to leave room for training.
            grpo_config_kwargs["vllm_gpu_memory_utilization"] = grpo_cfg.get(
                "vllm_gpu_memory_utilization", 0.3
            )
            # Optional: offload vLLM weights during optimizer step
            grpo_config_kwargs["vllm_enable_sleep_mode"] = grpo_cfg.get(
                "vllm_enable_sleep_mode", True
            )
            tp = grpo_cfg.get("vllm_tensor_parallel_size")
            if tp:
                grpo_config_kwargs["vllm_tensor_parallel_size"] = tp
            max_len = grpo_cfg.get("vllm_max_model_length")
            if max_len:
                grpo_config_kwargs["vllm_max_model_length"] = max_len

            print(f"[grpo_training] vLLM colocate mode: "
                  f"gpu_mem={grpo_config_kwargs['vllm_gpu_memory_utilization']}, "
                  f"sleep_mode={grpo_config_kwargs['vllm_enable_sleep_mode']}")

        elif vllm_mode == "server":
            # Server: separate vLLM process on dedicated GPUs.
            # The runner must have started `trl vllm-serve` beforehand.
            grpo_config_kwargs["vllm_server_host"] = grpo_cfg.get(
                "vllm_server_host", "0.0.0.0"
            )
            grpo_config_kwargs["vllm_server_port"] = grpo_cfg.get(
                "vllm_server_port", 8000
            )
            grpo_config_kwargs["vllm_server_timeout"] = grpo_cfg.get(
                "vllm_server_timeout", 240.0
            )
            print(f"[grpo_training] vLLM server mode: "
                  f"host={grpo_config_kwargs['vllm_server_host']}:"
                  f"{grpo_config_kwargs['vllm_server_port']}")

    training_args = GRPOConfig(**grpo_config_kwargs)

    # libcudart-stub guard (colocate vLLM init). fla (pulled in transitively when
    # transformers loads the qwen3.5 gated-delta-rule path during the LoRA merge)
    # imports tilelang, which dlopens a `libcudart_stub.so`. vLLM's cumem
    # allocator availability check calls find_loaded_library("libcudart"), whose
    # substring scan of /proc/self/maps matches the stub first (filename
    # "libcudart_stub" satisfies the startswith("libcudart") assert) and loads a
    # runtime missing cudaDeviceReset → AttributeError, killing engine init.
    # Fix (additive, colocate-only): preload the REAL cuda runtime so it is
    # resident in maps, and wrap find_loaded_library to skip any "_stub" shadow.
    # No-op for models that never import tilelang (e.g. gemma-4). FLA_TILELANG=0
    # already disables tilelang *kernels*; this closes the *import-time* dlopen.
    if bool(grpo_cfg.get("use_vllm", True)):
        try:
            import ctypes as _ctypes
            _ctypes.CDLL("libcudart.so.12", mode=_ctypes.RTLD_GLOBAL)
        except Exception as _e:
            print(f"[grpo_training] libcudart preload skipped: {_e}")
        try:
            from vllm.utils import system_utils as _vsu

            _orig_find_loaded_library = _vsu.find_loaded_library

            def _find_loaded_library_skip_stub(lib_name: str):
                try:
                    with open("/proc/self/maps") as _f:
                        for _line in _f:
                            if lib_name in _line and "_stub" not in _line:
                                _start = _line.index("/")
                                _path = _line[_start:].strip()
                                _fname = _path.split("/")[-1]
                                if _fname.rpartition(".so")[0].startswith(lib_name):
                                    return _path
                except OSError:
                    pass
                return _orig_find_loaded_library(lib_name)

            _vsu.find_loaded_library = _find_loaded_library_skip_stub
            # cuda_wrapper binds the symbol at its module top (`from ... import
            # find_loaded_library`); patch that reference too if already imported.
            import sys as _sys

            _cw = _sys.modules.get(
                "vllm.distributed.device_communicators.cuda_wrapper"
            )
            if _cw is not None and hasattr(_cw, "find_loaded_library"):
                _cw.find_loaded_library = _find_loaded_library_skip_stub
            print("[grpo_training] Installed libcudart-stub guard for colocate vLLM init")
        except Exception as _e:
            print(f"[grpo_training] Warning: libcudart-stub guard not installed: {_e}")

    # ── Colocate weight-sync runtime patches (per model family) ──
    # TRL gives no passthrough for its colocate engine kwargs and no hook on its
    # weight-sync path, so three corrections install as method wrappers. They
    # live in stages/vllm_weight_sync_patches.py; the install ORDER matters and
    # that module owns it. See its docstring for the architecture notes.
    model_family = str(OmegaConf.select(cfg, "model.model_family", default="") or "")
    _original_model_source = str(OmegaConf.select(cfg, "model.model_source", default="") or "")
    _applied_patches = apply_colocate_patches(
        model=model,
        model_family=model_family,
        model_source=_original_model_source,
        use_vllm=use_vllm,
        vllm_mode=vllm_mode,
        grpo_cfg=grpo_cfg,
    )
    print(f"[grpo_training] colocate patches applied: {_applied_patches or 'none'}")

    print(f"[grpo_training] Starting GRPO (G={training_args.num_generations}, "
          f"lr={training_args.learning_rate}, beta={training_args.beta}, "
          f"scale_rewards={training_args.scale_rewards}, "
          f"mask_truncated={training_args.mask_truncated_completions}, "
          f"vllm={use_vllm}, mode={vllm_mode if use_vllm else 'N/A'})")

    # Callback to fix base_model_name_or_path in intermediate checkpoint
    # adapter configs.  PEFT records model.name_or_path (the ephemeral scratch
    # dir) — rewrite to the persistent base model path after every save.
    import json as _json_cb

    from transformers import TrainerCallback

    class _FixAdapterBasePathCallback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            ac_path = os.path.join(ckpt_dir, "adapter_config.json")
            if os.path.exists(ac_path):
                with open(ac_path) as f:
                    acfg = _json_cb.load(f)
                if acfg.get("base_model_name_or_path") != base_model_path:
                    acfg["base_model_name_or_path"] = base_model_path
                    with open(ac_path, "w") as f:
                        _json_cb.dump(acfg, f, indent=2)

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_fn,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        callbacks=[_FixAdapterBasePathCallback()],
    )

    trainer.train()

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Fix adapter_config.json: PEFT records model.name_or_path as
    # base_model_name_or_path, which points to the ephemeral scratch dir
    # used during training.  Rewrite it to the original base model path
    # so vLLM can validate architecture compatibility at inference time.
    _adapter_cfg_path = os.path.join(output_dir, "adapter_config.json")
    if os.path.exists(_adapter_cfg_path):
        import json as _json
        with open(_adapter_cfg_path) as _f:
            _acfg = _json.load(_f)
        if _acfg.get("base_model_name_or_path") != base_model_path:
            _acfg["base_model_name_or_path"] = base_model_path
            with open(_adapter_cfg_path, "w") as _f:
                _json.dump(_acfg, _f, indent=2)
            print(f"[grpo_training] Fixed adapter_config base_model_name_or_path → {base_model_path}")

    # Write training metadata sidecar so eval runs can inherit
    # GRPO hyperparameters for W&B filtering.
    _training_meta = {
        "contrastive_ratio": _contrastive,
        "contrastive_lambda": float(grpo_cfg.get("contrastive_lambda", 0.5)),
        "num_generations": training_args.num_generations,
        "learning_rate": training_args.learning_rate,
        "lr_scheduler_type": str(training_args.lr_scheduler_type),
        "min_lr_rate": grpo_cfg.get("min_lr_rate"),
        "num_epochs": grpo_config_kwargs["num_train_epochs"],
        "beta": training_args.beta,
        "scale_rewards": training_args.scale_rewards,
        "mask_truncated_completions": training_args.mask_truncated_completions,
        "num_iterations": training_args.num_iterations,
        "epsilon_high": training_args.epsilon_high,
        "vignette_ratio": _vignette_ratio,
        # Units (m-series): n_vignettes_{pre,post}_screen count vignette
        # BATTERY rows; n_vignettes_{yes,no}_* count gold-labelled ITEMS summed
        # over those batteries. Before 2026-11-09 pre_screen held the
        # post-screen battery count and the yes/no fields were always 0.
        "n_vignettes_pre_screen": n_batteries_built,
        # Final training set (post-screen, post-split), like n_flow_chunks —
        # the realized vignette mix, vs. the configured pre-screen ratio.
        "n_vignettes_post_screen": _train_vignettes,
        # Realised vignette FORCE mix (gold yes:no) before/after screening.
        # The screen is force-blind and has historically halved "no"-vignette
        # survival, so the ratio the policy actually trains on must be
        # auditable per run (see 2026-07-01 field note).
        "n_vignettes_yes_pre_screen": _vig_pre["yes"],
        "n_vignettes_no_pre_screen": _vig_pre["no"],
        "n_vignettes_yes_post_screen": _vig_post["yes"],
        "n_vignettes_no_post_screen": _vig_post["no"],
        "reward_composition": _composition,
        "reward_weights": list(weights),
        "enable_thinking_grpo": enable_thinking_grpo,
        "n_training_rows": len(dataset),
        "n_screened_out": _n_screened_out,
        "dev_fraction": _dev_fraction,
        "n_dev_rows": len(eval_dataset) if eval_dataset is not None else 0,
        "n_flow_chunks": _train_gold_pos,
        "n_no_flow_chunks": _train_gold_neg,
        "base_model": base_model_path,
        "sft_checkpoint": sft_checkpoint,
    }
    _meta_path = os.path.join(output_dir, "training_metadata.json")
    # MERGE, never clobber (audit 2026-07-28): build_modular_dataset writes
    # this file first with the principle-6 audit trail (prescreen_report,
    # battery_compositions, realized task mix, m1_cache_signature) — the m1
    # wave destroyed all of it by overwriting here, which is why the m1
    # record shows n_vignettes 0 despite training 180 batteries.
    _existing_meta: dict = {}
    try:
        if os.path.exists(_meta_path):
            with open(_meta_path) as _mf:
                _existing_meta = json.load(_mf)
    except Exception:
        _existing_meta = {}
    _existing_meta.update(_training_meta)
    with open(_meta_path, "w") as _mf:
        json.dump(_existing_meta, _mf, indent=2, default=str)
    _training_meta = _existing_meta
    print(f"[grpo_training] Wrote training metadata to {_meta_path}")

    # Mirror the FULL training metadata into the W&B run config — same dict
    # as training_metadata.json, so the two can never drift apart (the old
    # hand-copied subset silently omitted every redesign knob: rground_scoring,
    # reward_composition, n_screened_out, vignette counts, beta, ...).
    try:
        import wandb as _wandb
        if _wandb.run is not None:
            _wandb.run.config.update({
                "grpo_runtime": {
                    **_training_meta,
                    "n_contrastive_rows": sum(
                        1 for m in reward_fn.prompt_metadata.values()
                        if m.get("is_contrastive")
                    ),
                }
            }, allow_val_change=True)
    except Exception:
        pass

    # Run the promotion gates immediately and put the verdict next to the
    # training curves — a cell that fails gates should be visible in the
    # sweep table without anyone remembering to run the checker script.
    # (scripts/check_grpo_promotion_gates.py still works for re-checks.)
    try:
        from ..gates import check_promotion_gates
        _gates_report = check_promotion_gates(output_dir)
        _gates_path = os.path.join(output_dir, "promotion_gates.json")
        with open(_gates_path, "w") as _gf:
            json.dump(_gates_report, _gf, indent=2)
        print(f"[grpo_training] Promotion gates: "
              f"promote={_gates_report.get('promote')} → {_gates_path}")
        import wandb as _wandb
        if _wandb.run is not None:
            _wandb.run.summary["gates/promote"] = bool(_gates_report.get("promote"))
            for _gname, _g in (_gates_report.get("gates") or {}).items():
                _wandb.run.summary[f"gates/{_gname}/status"] = _g.get("status")
                for _k, _v in _g.items():
                    if isinstance(_v, (int, float)) and not isinstance(_v, bool):
                        _wandb.run.summary[f"gates/{_gname}/{_k}"] = _v
    except Exception as _e:
        print(f"[grpo_training] WARNING: promotion gates did not run: {_e}")

    print(f"[grpo_training] Saved GRPO checkpoint to {output_dir}")
