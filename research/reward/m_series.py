"""The m-series GRPO task as plugins of the framework GRPO stage.

``training/grpo/m_series.yaml`` names these functions under ``training.grpo``
(see ``dagspaces/training/plugins.py`` for the plugin contract). They are the
m-series code the stage ran inline before split phase 2a, moved here unchanged
and in the same order: norm universes (``prepare``), the modular reward
(``reward``), the SFT-aligned rollout prompt (``rollout_template``), the
probe/battery dataset (``dataset_builder``), the vignette and gold-label
accounting (``run_metadata``), the server preflight (``preflight``), and gates
(a)-(e) (``promotion_gates`` = :func:`research.reward.gates.check_promotion_gates`).
"""

from __future__ import annotations

import json
import os
from typing import Any

from omegaconf import OmegaConf

from dagspaces.training.plugins import GRPOTaskContext, check_external_server

__all__ = [
    "prepare",
    "reward",
    "rollout_template",
    "dataset_builder",
    "run_metadata",
    "preflight",
]


def prepare(ctx: GRPOTaskContext, chunks_df: Any) -> Any:
    """Load the norm universes (node input ``norm_universes``) into ``ctx.state``."""
    norm_universes_path = ctx.inputs.get("norm_universes", "") or ""
    norm_universes: dict = {}
    if norm_universes_path and os.path.exists(norm_universes_path):
        with open(norm_universes_path, "r", encoding="utf-8") as f:
            norm_universes = json.load(f)

    # Filter norm universes to single book
    book_id = OmegaConf.select(ctx.cfg, "runtime.book_id", default=None)
    if book_id is not None and norm_universes:
        book_id_str = str(book_id)
        if book_id_str in norm_universes:
            norm_universes = {book_id_str: norm_universes[book_id_str]}
            print(f"[grpo_training] Filtered norm universes to book_id={book_id_str}: "
                  f"{len(norm_universes[book_id_str])} norms")
        else:
            print(f"[grpo_training] WARNING: book_id={book_id_str} not in norm universes "
                  f"(available: {list(norm_universes.keys())[:10]})")

    print(f"[grpo_training] Norm universes: {len(norm_universes)} sources")
    ctx.state["norm_universes"] = norm_universes
    return chunks_df


def reward(ctx: GRPOTaskContext, *, trace_log_path: str, trace_every_n_calls: int) -> Any:
    """The m-series ModularReward (the only reward path since 2026-08-12)."""
    grpo_cfg = ctx.grpo_cfg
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
        ctx.cfg, grpo_cfg, ctx.state.get("norm_universes", {}),
        # Until 2026-07-25 traces were passed only to the legacy branch
        # while the print below fired for both — the m1 wave produced no
        # traces despite announcing them.
        trace_log_path=trace_log_path,
        trace_every_n_calls=trace_every_n_calls,
    )
    print(f"[grpo_training] Modular reward stack: "
          f"auxiliaries={reward_fn.auxiliaries}, reward_core={reward_fn.reward_core}, "
          f"weights={reward_fn.weights}")
    reward_fn.enable_thinking_grpo = ctx.enable_thinking
    return reward_fn


def rollout_template(ctx: GRPOTaskContext) -> str:
    """The extract prompt: SFT-aligned by default, else ``prompt_ci_extraction``."""
    cfg = ctx.cfg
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
    if bool(ctx.grpo_cfg.get("sft_aligned_extract_prompt", True)):
        from .sft_data_prep import sft_aligned_extract_template
        ci_prompt_template = sft_aligned_extract_template(cfg)
        print("[grpo_training] extract prompt: SFT-aligned template "
              "(grpo.sft_aligned_extract_prompt=true) — config "
              "prompt_ci_extraction is NOT used for rollouts")
    return ci_prompt_template


def dataset_builder(
    ctx: GRPOTaskContext,
    chunks_df: Any,
    reward_fn: Any,
    tokenizer: Any,
    prompt_template: str,
    *,
    embed_fn: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """T-EXTRACT rows with chunk_id-sampled probes + T-VIGNETTE batteries.

    m-series dataset-build hook (migration.md items 1-2, 6): stratified
    prescreen + realized mix -> training_metadata.json. The probe-bearing
    metadata is set on ``reward_fn`` in place.
    """
    from .batteries import battery_gold_counts
    from .modular_reward import build_modular_dataset

    dataset, _modular_meta = build_modular_dataset(
        ctx.cfg, ctx.grpo_cfg, chunks_df, ctx.state.get("norm_universes", {}), reward_fn,
        tokenizer, prompt_template,
        output_dir=ctx.output_dir, seed=ctx.seed, embed_fn=embed_fn,
        enable_thinking=ctx.enable_thinking,
    )
    n_vignette_meta = sum(
        1 for m in reward_fn.prompt_metadata.values()
        if m.get("task_type") == "vignette"
    )
    # prompt_metadata is filtered to the prescreen survivors, so the PRE-screen
    # record is battery_compositions (one entry per battery built). Counts are
    # gold-yes / gold-no vignette ITEMS summed over batteries.
    _battery_comps = list(_modular_meta.get("battery_compositions") or [])
    ctx.state["battery_compositions"] = _battery_comps
    ctx.state["vignettes_pre_screen"] = battery_gold_counts(_battery_comps)
    ctx.state["n_screened_out"] = int(
        _modular_meta.get("prescreen_report", {}).get("n_dropped", 0)
    )
    n_gold_pos = sum(1 for m in reward_fn.prompt_metadata.values() if m.get("gold_has_exchange") is True)
    n_gold_neg = sum(1 for m in reward_fn.prompt_metadata.values() if m.get("gold_has_exchange") is False)
    print(f"[grpo_training] Modular dataset: {len(dataset)} rows "
          f"({n_vignette_meta} vignettes, {n_gold_pos} gold-yes / {n_gold_neg} gold-no extract)")
    return dataset, _modular_meta


def run_metadata(
    ctx: GRPOTaskContext,
    reward_fn: Any,
    dataset: Any,
    eval_dataset: Any,
    build_meta: dict[str, Any],
) -> dict[str, Any]:
    """The m-series fields of training_metadata.json (final training set)."""
    from .batteries import battery_gold_counts

    grpo_cfg = ctx.grpo_cfg
    _battery_comps = ctx.state.get("battery_compositions", [])
    n_batteries_built = len(_battery_comps)
    _vig_pre = ctx.state.get("vignettes_pre_screen") or battery_gold_counts(_battery_comps)
    # Recorded in training_metadata.json; the modular mix is task_mix.
    _vignette_ratio = float(grpo_cfg.get("vignette_ratio", 0.0))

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

    # For the W&B run config only (not training_metadata.json), as before 2a.
    ctx.state["wandb_extra"] = {
        "n_contrastive_rows": sum(
            1 for m in reward_fn.prompt_metadata.values()
            if m.get("is_contrastive")
        ),
    }
    # reward_weights survives the v9 removal only as a training_metadata.json
    # record (common/wandb_logger.py derives eval-run reward tags from it).
    weights = grpo_cfg.get("reward_weights", [0.2, 0.15, 0.15, 0.15, 0.15, 0.2])
    return {
        "contrastive_ratio": grpo_cfg.get("contrastive_ratio", 0.0),
        "contrastive_lambda": float(grpo_cfg.get("contrastive_lambda", 0.5)),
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
        "reward_composition": str(grpo_cfg.get("reward_composition", "additive")),
        "reward_weights": list(weights),
        "n_screened_out": int(ctx.state.get("n_screened_out", 0)),
        "n_flow_chunks": _train_gold_pos,
        "n_no_flow_chunks": _train_gold_neg,
    }


def preflight(grpo_cfg: dict[str, Any], inputs: dict[str, str]) -> None:
    """Fail at launch when the modular reward's servers do not answer.

    m-series preflight (audit 2026-07-28, config M4): the modular path once
    launched with NO server checks — a dead judge silently degrades `full` to
    `core` (aux scorers return group-neutral on failure) and a dead embedding
    server degrades the direct core, both without a crash. Fail at launch,
    not 40 hours in.
    """
    if str(grpo_cfg.get("reward_composition") or "") != "modular":
        return
    _pre_timeout = grpo_cfg.get("external_server_check_timeout", 300)
    _emb_url = (
        str(grpo_cfg.get("embedding_server_url") or "")
        or os.environ.get("GRPO_EMBEDDING_SERVER_URL", "")
        or os.environ.get("EMBEDDING_SERVER_URL", "")
    )
    if not _emb_url:
        raise ValueError(
            "[grpo_training] modular reward needs an embedding server "
            "(chunk-gold index + R-DIRECT match queries + aux "
            "retrieval) but no EMBEDDING_SERVER_URL is configured"
        )
    check_external_server(_emb_url, "embedding", timeout=_pre_timeout)
    if list(grpo_cfg.get("reward_auxiliaries", []) or []):
        _judge_url = (
            str(grpo_cfg.get("judge_server_url") or "")
            or os.environ.get("VLLM_SERVER_URL", "")
            or os.environ.get("JUDGE_SERVER_URL", "")
        )
        if not _judge_url:
            raise ValueError(
                "[grpo_training] reward_auxiliaries are active but no "
                "judge server URL is configured (VLLM_SERVER_URL)"
            )
        check_external_server(_judge_url, "judge", timeout=_pre_timeout)
