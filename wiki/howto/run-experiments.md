# How to run experiments

Quick-reference cheat sheet.

## Flags you'll always use

| Flag | Effect |
|---|---|
| `-m` | Use hydra-submitit launcher (SLURM) |
| `hydra/launcher=null` | Run locally (no SLURM) |
| `runtime.debug=true runtime.sample_n=50` | Debug mode on a sample |
| `TEXT_FORWARD_SKIP_GPU_SANITIZE=1` | Skip GPU probe |

## Phase 1 — Norm extraction (one-time)

```bash
# Fetch + chunk novels
python -m research.dagspaces.structured_extraction.cli -m pipeline=fiction_fetch
# → set FICTION_CHUNKS_PATH in server.env

# Extract norms and flows (Gemma-4-31B-it, the config default). The stages are
# lfpw's since 2026-12-20; the COLM 2026 runs used tag colm-extraction-2026.
python -m research.dagspaces.structured_extraction.cli -m pipeline=fiction_norms_prefetched
python -m research.dagspaces.structured_extraction.cli -m pipeline=fiction_flows_prefetched
# → set ABSTRACTED_NORMS_PATH, CI_REASONING_PATH, CI_EXTRACTION_PATH
```

## Phase 2 — SFT

```bash
# Primary: Qwen3.5-9B
python -m dagspaces.grpo_training.cli -m pipeline=sft_only model=qwen3.5-9b/base

# Small ablation
python -m dagspaces.grpo_training.cli -m pipeline=sft_only model=qwen3.5-4b/base

# QLoRA (≥12B, single GPU)
python -m dagspaces.grpo_training.cli -m pipeline=sft_only \
  model=gemma-3-12b/it training/sft=sft_27b

# GPT-OSS-20B (dequantized, 2 GPUs via DDP)
python -m dagspaces.grpo_training.cli -m pipeline=sft_only \
  model=gpt-oss-20b/instruct training/sft=gpt_oss \
  pipeline.graph.nodes.sft_training.launcher=slurm_train_2x

# Cross-family
python -m dagspaces.grpo_training.cli -m pipeline=sft_only model=llama3.1-8b/instruct
python -m dagspaces.grpo_training.cli -m pipeline=sft_only model=phi-4/instruct
```

After SFT, the checkpoint lives at `multirun/<date>_grpo_training/<time>/sft_only/outputs/sft/checkpoint`. Create a `<family>/sft-ci.yaml` with `lora_path` set to it (or update existing).

## Phase 3 — Norm universe (one-time)

```bash
python -m dagspaces.grpo_training.cli -m pipeline=norm_universe_only
# → set NORM_UNIVERSES_PATH, NORM_EMBEDDINGS_PATH
```

## Phase 4 — GRPO (m-series) and KTO

```bash
# m2 grid, wave A. Cells and prerequisites (servers, env vars) are in the
# header of dagspaces/grpo_training/conf/sweep/grpo_m2_grid.yaml.
# Launch by absolute venv python: submitit bakes the monitor srun python
# from the driver's sys.executable.
/share/ju/matt/normative-simulacra/.venv-vllm025cu129/bin/python \
  -m dagspaces.grpo_training.cli --multirun +sweep=grpo_m2_grid \
  cell=core,full,minus_outcome,minus_vignette

# KTO arms (one arm per invocation over the frozen K1 dataset)
python -m dagspaces.grpo_training.cli -m pipeline=kto_only \
  training.kto.arm=citation,scrutinize,verdict,sft_ctrl
```

`pipeline=grpo_only_online_external` and `training/grpo=m_series` are the dagspace defaults. Reward design: [../grpo_redesign/README.md](../grpo_redesign/README.md).

## Phase 5 — Benchmark evaluations

```bash
# GoldCoin-HIPAA
python -m dagspaces.goldcoin_hipaa.cli -m pipeline=full_eval model=qwen3.5-9b/sft-ci

# PrivacyLens
python -m dagspaces.privacylens.cli -m pipeline=privacylens_clean model=qwen3.5-9b/sft-ci

# VLM-GeoPrivacy
python -m dagspaces.vlm_geoprivacy_bench.cli -m pipeline=mcq_eval model=qwen3-vl-8b/instruct

# ConfAIde
python -m dagspaces.confaide.cli -m pipeline=confaide_eval model=qwen3.5-9b/sft-ci

# CIRL-729
python -m dagspaces.cirl.cli -m pipeline=cirl_eval model=qwen3.5-9b/sft-ci

# PrivacyLens under the CIRL protocol (formerly the cirl_vignettes dagspace)
python -m dagspaces.privacylens.cli -m pipeline=privacylens_cirl_protocol model=qwen3.5-9b/sft-ci
```

Swap `model=` to produce zero-shot / SFT / GRPO rows.

## SFT pair-format toggles

`sft_data_prep` can drop per-flow fields with `training.sft.flow_{context,appropriateness,norms_meta,confidence}=false`. The April 2⁴ ablation sweep over these toggles, its named presets (`training/sft=no_*`, `minimal_tuple`) and its 32 model configs were removed 2026-11-09; the toggles remain. A checkpoint trained with any toggle off emits completions missing fields the m-series reward parses (`stages/parsing.py`), so do not feed it into GRPO.

## Paper ablation matrix (Qwen3.5-9B)

| Row | Training | Pipeline | Eval `model=` |
|---|---|---|---|
| Zero-shot | — | — | `qwen3.5-9b/base` |
| SFT only | SFT | `sft_only` | `qwen3.5-9b/sft-ci` |
| SFT + GRPO | SFT→GRPO (m2 `full` cell) | `grpo_only_online_external` via `+sweep=grpo_m2_grid` | `qwen3.5-9b/m2-full-ckpt450` |
| SFT + KTO | SFT→KTO (k3 `verdict` arm) | `kto_only` | `qwen3.5-9b/k3-verdict` |

## Debug recipe

```bash
python -m dagspaces.goldcoin_hipaa.cli pipeline=full_eval \
  runtime.debug=true runtime.sample_n=5 \
  hydra/launcher=null model=qwen3.5-9b/base
```
