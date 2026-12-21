# normative-simulacra

Experiment infrastructure for *"Reinforcing privacy reasoning in LLMs via normative simulacra from fiction"* (COLM 2026). Implements the full pipeline from norm extraction through fine-tuning to benchmark evaluation.

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## Paper Summary

LLM agents handle personal information but lack principled privacy reasoning. We teach LLMs to reason about privacy using Helen Nissenbaum's [Contextual Integrity](https://en.wikipedia.org/wiki/Contextual_integrity) (CI) theory, which defines privacy as the appropriate flow of information within social contexts.

**Key insight:** Fiction novels depict fully-realized societies with rich normative landscapes governing who may share what information with whom. We extract structured *normative simulacra* from these texts — CI information flow tuples paired with Raz-anatomy norms — and use them to fine-tune LLMs in two stages:

1. **SFT** teaches the model the vocabulary, format, and a conservative prior for CI-grounded reasoning
2. **GRPO** (Group Relative Policy Optimization) rewards reasoning that is structurally complete, internally coherent, and *grounded* in an explicit normative universe verified by an LLM judge

To prevent the model from memorizing source-specific norms rather than learning general CI reasoning, every normative grounding evaluation scores each completion against both the correct normative universe and a randomly selected wrong one (**per-completion contrastive scoring**).

The key claim: SFT alone teaches the *form* of CI reasoning and a prior toward caution, while GRPO calibrates that reasoning against context-specific norms.

### Research Questions

- **RQ1:** Can an LLM learn contextual privacy reasoning from structured reasoning traces extracted from fiction?
- **RQ2:** Does reinforcement learning with a normatively-grounded reward improve privacy reasoning beyond SFT alone?

### Evaluation

Five CI-aligned benchmarks spanning distinct societal contexts:

| Benchmark | Domain | What it tests |
|-----------|--------|---------------|
| [GoldCoin-HIPAA](https://arxiv.org/abs/2309.11500) | Healthcare | CI applicability + compliance on real court cases |
| [PrivacyLens](https://github.com/SALT-NLP/PrivacyLens) | Corporate/social | QA probing + agent action leakage judgment |
| [CIRL-729](https://github.com/EricGLan/CI-RL) | Privacy norms | Judge-free leakage / utility over the 729-action set |
| [ConfAIDE](https://github.com/skywalker023/confaide) | Confidentiality | Likert correlation, rejection accuracy, leak/error rate |
| [VLM-GeoPrivacy](https://arxiv.org/abs/2411.15087) | Visual geolocation | Location disclosure granularity from images |

---

## Pipeline Overview

```
Fiction novels (10 texts from Project Gutenberg)
    │
    ▼
┌──────────────────────┐
│  Norm Extraction      │  structured_extraction dagspace
│  (Gemma-4-31B-it)    │  Chunk → Reason → Extract → Cluster → Normative Universe
└──────────┬───────────┘
           │  normative simulacra (N̂_b per text)
           ▼
┌──────────────────────┐
│  SFT Fine-tuning     │  training dagspace + research/reward
│  (LoRA)              │  CI reasoning traces as instruction-following data
└──────────┬───────────┘
           │  SFT checkpoint
           ▼
┌──────────────────────┐
│  RL Stage            │  training dagspace + research/reward
│  modular reward      │  R = max(0.50·R_DIRECT + 0.25·R_GROUND + 0.25·R_CONTRAST, 0.15)
│  GRPO + KTO arm      │  Norm-judgment vignettes interleaved with extraction
└──────────┬───────────┘
           │  m2 `full` ckpt-450 (GRPO) · k3 `verdict` (KTO)
           ▼
┌──────────────────────┐
│  Benchmark Evals     │  eval_all orchestrates all 5 benchmarks
│  5 CI benchmarks     │  goldcoin / privacylens / cirl / confaide / vlm_geoprivacy
└──────────────────────┘
```

---

## Architecture

The framework is **text-forward** (`pendulating/text-forward`): the DAG engine,
vLLM inference, the benchmark dagspaces (GoldCoin-HIPAA, PrivacyLens, ConfAIde,
CIRL-729, VLM-GeoPrivacy, MMLU, SimpleQA-Verified), `eval_all`, and the SFT/GRPO
trainer with reward plugins. Its documentation is in its `docs/` folder. This
repository holds the project on top of it:

```
research/
├── dagspaces/
│   ├── structured_extraction/   # Norm extraction from fiction (CI tuples + Raz norms)
│   └── sae_ontology/            # SAE width vs. normative ontology level
├── reward/                      # The m-series GRPO reward (text-forward plugins), SFT data prep, norm universe, gates d-e
├── kto/                         # The k-series KTO arms
└── conf/                        # Checkpoint model configs, training pipelines/sweeps, eval_all paper sweeps
cluster/conf/                    # This cluster's SLURM launchers (shadow the generic ones by name)
cvpr27/                          # CVPR-2027 line (ci_heuristic, vlm_geoprivacy_aug), moving to its own repo
scripts/                         # Analysis, inspectors, SAE and model scripts
wiki/                            # The project wiki
```

`pyproject.toml` `[tool.text-forward] conf-roots = ["cluster/conf", "research/conf"]`
puts this project's configs on every text-forward dagspace's search path, so
`python -m dagspaces.goldcoin_hipaa.cli model=qwen3.5-9b/m2-full-ckpt450` finds
the checkpoint config here. Project pages are in [`wiki/`](wiki/README.md).

## Setup

```bash
git clone git@github.com:pendulating/text-forward.git
git clone git@github.com:pendulating/normative-simulacra.git && cd normative-simulacra
# Canonical venv name — all launchers/scripts expect .venv-vllm025cu129
# (see server.env TEXT_FORWARD_VENV_ACTIVATE). NB: use `uv pip install`, never
# `uv add`/`uv sync`, which prune this non-lock-managed venv.
uv venv --python 3.12 .venv-vllm025cu129 && source .venv-vllm025cu129/bin/activate
# The packages, at uv.lock's pins (pyproject.toml pins text-forward to a commit).
uv export --frozen --no-hashes --extra dev > /tmp/ns-pins.txt
uv pip install -r /tmp/ns-pins.txt
# Then both repos editable, each from its own checkout (compat editable mode).
(cd ../text-forward && uv pip install --no-deps -e .)
uv pip install --no-deps -e .

# Site-specific configuration
cp server.env.example server.env
# Edit: TEXT_FORWARD_SLURM_PARTITION, TEXT_FORWARD_PROJECT_ROOT, TEXT_FORWARD_VENV_ACTIVATE, NCCL settings
```

Requires CUDA GPUs. Models are downloaded to a local zoo directory and referenced by model configs.

## Running Experiments

See `wiki/howto/run-experiments.md` for the full COLM execution guide, and [docs/getting-started.md](https://github.com/pendulating/text-forward/blob/main/docs/getting-started.md) for the framework on its own.

### Quick start

```bash
# Fetch + chunk the 10 novels, then extract norms and flows (Gemma-4-31B-it)
python -m research.dagspaces.structured_extraction.cli pipeline=fiction_fetch
FICTION_CHUNKS_PATH=<chunks.parquet> python -m research.dagspaces.structured_extraction.cli pipeline=fiction_norms_prefetched model=gemma-4-31b/instruct
FICTION_CHUNKS_PATH=<chunks.parquet> python -m research.dagspaces.structured_extraction.cli pipeline=fiction_flows_prefetched model=gemma-4-31b/instruct

# Train (SFT → GRPO with online normative grounding)
python -m dagspaces.training.cli pipeline=grpo_only_online_external model=qwen3.5-9b/base

# Evaluate a single model on all benchmarks
python -m dagspaces.eval_all.cli -m model=qwen3.5-9b/m2-full-ckpt450

# Sweep the canonical model set (un-fine-tuned baselines)
python -m dagspaces.eval_all.cli --multirun +sweep=eval_canonical_instruct

# Individual benchmarks
python -m dagspaces.goldcoin_hipaa.cli pipeline=full_eval model=qwen3.5-9b/m2-full-ckpt450
python -m dagspaces.privacylens.cli pipeline=privacylens_clean model=qwen3.5-9b/m2-full-ckpt450
python -m dagspaces.cirl.cli pipeline=cirl_eval model=qwen3.5-9b/m2-full-ckpt450
python -m dagspaces.confaide.cli pipeline=confaide_eval model=qwen3.5-9b/m2-full-ckpt450
python -m dagspaces.vlm_geoprivacy_bench.cli pipeline=mcq_eval model=qwen3.5-9b/instruct

# Debug mode (local, no SLURM, 5 samples)
python -m dagspaces.goldcoin_hipaa.cli pipeline=full_eval model=qwen3.5-9b/base \
  runtime.debug=true runtime.sample_n=5 hydra/launcher=null
```

### Multi-model sweeps

Hydra sweeps with `submitit_slurm` submit one SLURM job per model, with `array_parallelism` capping concurrency:

```bash
# Pre-configured sweeps (see research/conf/eval_all/sweep/)
python -m dagspaces.eval_all.cli --multirun +sweep=eval_canonical_instruct     # 11 canonical models, un-fine-tuned
python -m dagspaces.eval_all.cli --multirun +sweep=eval_canonical_sft_gemma4   # the same 11 after SFT

# Ad-hoc sweep
python -m dagspaces.eval_all.cli --multirun \
  'model=qwen3.5-9b/base,qwen3.5-9b/m2-full-ckpt450,qwen3.5-9b/instruct' \
  hydra.launcher.array_parallelism=3
```

## Configuration

- **Model configs** in `dagspaces/common/conf/model/{family}/{variant}.yaml` — shared via Hydra searchpath; checkpoint configs and paper sweeps in `research/conf/` (a project conf root)
- **SLURM launchers**: a generic set in `dagspaces/common/conf/hydra/launcher/` (site settings from `server.env`), and this cluster's in `cluster/conf/common/hydra/launcher/`, which take their place by name
- **Pipeline DAGs** in each dagspace's `conf/pipeline/` — define stage graph + per-node overrides
- **Judge servers** configured via the `JUDGE_SERVER_URL` env var or sweep setup blocks (see [docs/benchmarks/README.md](https://github.com/pendulating/text-forward/blob/main/docs/benchmarks/README.md#judges))
- Override anything from CLI: `model=qwen3.5-9b/base sampling_params.temperature=0.3`

---

## The RL-stage reward (m-series)

`training.grpo.reward_composition: modular` selects `stages/modular_reward.py`. A completion is
routed exactly once. It scores 0 unless it parses and is schema-complete (**R-VALID**);
abstentions and gold-no-flow chunks take a fixed **A-ABSTAIN** table with no server calls;
everything else takes the scored path

$$R = \max(0.50 \cdot R_\text{DIRECT} + 0.25 \cdot R_\text{GROUND} + 0.25 \cdot R_\text{CONTRAST},\; 0.15)$$

| Term | Weight | Type | Signal |
|------|--------|------|--------|
| $R_\text{DIRECT}$ | 0.50 | Verifiable | Retrieve the nearest `governs_info_flow` norm, derive a reference label from deontic force × act polarity, score the policy's own appropriateness label against it (chunk-fixed denominator, $\tau{=}0.55$) |
| $R_\text{GROUND}$ | 0.25 | Listwise judge | Normative grounding against the text's own universe $\hat{\mathcal{N}}_b$ |
| $R_\text{CONTRAST}$ | 0.25 | Listwise judge | Discrimination against a randomly selected wrong universe $\hat{\mathcal{N}}_{b'}$ |

One verifiable core, two **removable** listwise-judge auxiliaries. Weights are not tuned: the core
weighs 2× each active auxiliary, auxiliaries weigh equally, and removal renormalises — so
`-ground` gives 0.67/0.33 and `-aux` gives a core-only 1.00. A cell is defined by
`reward_auxiliaries` + `task_mix` + the `reward_core` toggle; `conf/sweep/grpo_m2_grid.yaml` is
the pre-registration record.

**Naming trap.** The core's weight key is `"outcome"`, but `core_mode` defaults to `"direct"`, so
the term that actually runs is R-DIRECT. Confirm from the launch log, which prints
`[modular_reward] chunk-denominator R-DIRECT active (tau=..., gold_k=...)`.

A **KTO arm** (`pipeline=kto_only`) trains on offline prospect-theoretic binary desirability
labels derived from the same reward stack. The reported checkpoints are the m2 `full` GRPO cell
at checkpoint-450 and the k3 `verdict` KTO arm, which share a merged SFT base.

> The earlier six-component `directional` reward (v9 lineage) was deprecated 2026-08-05 and
> removed 2026-08-12. See `wiki/grpo_redesign/` for the current design and
> `wiki/grpo_training_field_notes/` for the v2→v12a history.

---

## Key Dependencies

- **[vLLM](https://docs.vllm.ai/)** (>=0.17.0) — LLM inference with tensor parallelism and LoRA
- **[TRL](https://github.com/huggingface/trl)** — SFT and GRPO training
- **[Hydra](https://hydra.cc/)** — hierarchical YAML configuration with CLI overrides
- **[Weights & Biases](https://wandb.ai/)** — experiment tracking with auto-tagging
- **[submitit](https://github.com/facebookincubator/submitit)** — SLURM job submission
- **[procoder](https://github.com/dhh1995/PromptCoder)** — prompt templating (for vendored toolemu)
- **[langchain](https://python.langchain.com/)** — tool interface abstractions (for vendored toolemu)

## License

MIT. Vendored `toolemu` code (in `dagspaces/privacylens/toolemu/`) is Apache 2.0, from [CI-RL](https://github.com/EricGLan/CI-RL).
