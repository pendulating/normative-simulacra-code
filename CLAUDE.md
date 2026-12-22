# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Wiki and framework docs (read first)

The engineering wiki at `wiki/` (`/share/ju/matt/normative-simulacra/wiki/`) is the canonical reference for this project. Consult it **before** planning architectural changes, new stages, new dagspaces, or modifications to training/eval flow. Index: `wiki/README.md`. Most-likely-relevant pages: `wiki/architecture.md`, `wiki/dagspaces.md`, `wiki/grpo_redesign/README.md`, `wiki/normative-simulacra.md`, `wiki/thinking-modes.md`, `wiki/howto/run-experiments.md`. The wiki is shorter and more navigable than the source code — start there.

**The framework is text-forward**, a separate repo (`pendulating/text-forward`, private; checkout `/share/ju/matt/text-forward`, printed by `text-forward-home`). Since split phase 6 (2026-12-21) this repo holds only the project: `research/` (project dagspaces, the m-series reward, the KTO arms, `research/conf/`), `cluster/conf/` (this cluster's launchers), `scripts/` (project scripts), `wiki/`, `notebooks/`, `papers/`. Paths below under `dagspaces/`, `hydra_plugins/`, `docs/`, `examples/`, `scripts/ops/` (except `config_baseline.py`), `scripts/servers/`, `scripts/batch_judging/`, `scripts/new_dagspace.py` and `scripts/models/merge_lora.py` are in the text-forward checkout. Its docs (index `docs/README.md`) cover the framework; a wiki page with the same name holds only this project's part. Keep text-forward project-neutral: no paper, cluster or user specifics, no `/share` paths. `pyproject.toml` here pins a text-forward commit; the live venv `.venv-vllm025cu129` has both repos installed editable (compat mode), so `python -m dagspaces.<name>.cli` runs the text-forward checkout as it is on disk. A framework change is made, tested (`python -m pytest tests/ -q` in that checkout) and pushed there; bump the pin here when the project needs it.

## Project Overview

This repo (GitHub `pendulating/normative-simulacra-code`, formerly `trawler`; distribution `normative-simulacra`) is the project for a COLM 2026 paper (`pendulating/normative-simulacra` is the separate public results explorer the papers cite): *"Reinforcing privacy reasoning in LLMs via normative simulacra."* The paper proposes a method to teach LLMs contextual integrity (CI) reasoning by: (1) extracting structured normative representations from fiction novels, (2) fine-tuning via SFT then GRPO (with a KTO arm) against a modular reward grounded in each text's normative universe, and (3) evaluating on five CI-aligned benchmarks. It runs on text-forward, a DAG framework using vLLM for multi-GPU inference, Hydra for configuration, and SLURM for cluster execution. Python 3.12 only.

## Common Commands

```bash
# Install (the live venv already has both; for a new venv, from each checkout,
# so that each repo's [tool.uv] compat editable mode applies)
(cd /share/ju/matt/text-forward && uv pip install --no-deps -e .)
uv pip install --no-deps -e .

# Norm extraction from fiction (stages adopted from lfpw 2026-12-20; the COLM
# 2026 extraction is at tag colm-extraction-2026)
# (fiction_fetch writes chunks.parquet; point FICTION_CHUNKS_PATH at it)
python -m research.dagspaces.structured_extraction.cli pipeline=fiction_fetch
FICTION_CHUNKS_PATH=<chunks.parquet> python -m research.dagspaces.structured_extraction.cli pipeline=fiction_norms_prefetched model=gemma-4-31b/instruct
FICTION_CHUNKS_PATH=<chunks.parquet> python -m research.dagspaces.structured_extraction.cli pipeline=fiction_flows_prefetched model=gemma-4-31b/instruct
# Optional, before and after the flows (order and BookNLP step: wiki/dagspaces.md):
# fiction_front_matter, run_booknlp.py, fiction_party_passes, fiction_abstraction

# Training: SFT, then the m-series GRPO grid (the reported RL stage).
# Launch by ABSOLUTE venv python — submitit bakes the monitor srun python from
# the driver's sys.executable, so shell activation is not enough.
python -m dagspaces.training.cli pipeline=sft_only model=qwen3.5-9b/base
/share/ju/matt/normative-simulacra/.venv-vllm025cu129/bin/python \
    -m dagspaces.training.cli --multirun +sweep=grpo_m2_grid \
    cell=core,full,minus_outcome,minus_vignette

# Benchmark evaluations (model= takes any config under conf/model/<family>/)
python -m dagspaces.goldcoin_hipaa.cli pipeline=full_eval model=qwen3.5-9b/m2-full-ckpt450
python -m dagspaces.privacylens.cli pipeline=privacylens_clean model=qwen3.5-9b/m2-full-ckpt450
python -m dagspaces.vlm_geoprivacy_bench.cli pipeline=mcq_eval model=qwen3.5-9b/instruct

# A whole model set across every benchmark
python -m dagspaces.eval_all.cli --multirun +sweep=<sweep_name>

# Debug mode (local, sampled)
python -m dagspaces.goldcoin_hipaa.cli pipeline=full_eval runtime.debug=true runtime.sample_n=5 hydra/launcher=null
```

See `wiki/howto/run-experiments.md` for the full COLM execution guide.

## Testing workflow (required)

Pytest suite at `tests/` is the regression bar. **Run `python -m pytest tests/ -q` before reporting any source change as complete** — covers edits anywhere under `research/`, `cluster/`, `scripts/`, `tests/`, or any module the suite imports. A change in the text-forward checkout also needs its own suite there (`cd /share/ju/matt/text-forward && python -m pytest tests/ -q`). Doc-only edits (`*.md`, `wiki/`, comment-only changes) skip the re-run. For multi-step changes, run at the natural end of each logical unit (not after every single edit).

When ANY test fails, STOP and follow this protocol:

1. **Loudly flag** the failure in your next response. Quote the failing test ID (e.g. `tests/privacylens/test_prompts.py::TestQAPromptLeakage::test_no_final_action_canary_in_any_axis`) and the assertion message. Do not bury it under other status updates.
2. **Reason through** the failure before acting. Answer in your response: (a) was it caused by the change you just made, or is it pre-existing? (b) what invariant does the assertion encode — *why* was it written? (c) is the test stale (the change makes the old invariant obsolete) or did the change introduce a regression? Cite file:line for both the test and the production code you suspect.
3. **Ask the user** via `AskUserQuestion` before deciding how to resolve. Offer the concrete options that fit the failure — typically some subset of: revert the change, fix the production code, update the test to encode the new invariant, or investigate further. Never silently rewrite a test to make it pass — assertions encode invariants the user may want to preserve, and a green suite acquired by editing assertions is worse than a red one.

Markers (`conftest.py`): `data` marks tests that read data outside git (model zoo, `outputs/`, other projects' corpora; paths from server.env via `tests/site_paths.py`, never a literal `/share` path); `gpu` and `slurm` are registered for tests that need them. A clean clone runs `pytest -m "not gpu and not slurm and not data"`. text-forward's CI (`.github/workflows/ci.yml` there) runs that selection and `ruff check .`; this repo has no CI (it would need access to the private text-forward repo). The ruff per-file-ignores in `pyproject.toml` are a BLE001/S110 ratchet, so never add a line there to make CI pass.

Layout: `tests/research/` (project dagspaces, `reward/`, `kto/`, configs, launchers), `tests/scripts/` (project scripts). The framework's tests (`tests/common`, the benchmark folders, ...) are in text-forward.

Split boundary: `tests/boundaries.py` maps each project dagspace to its package (`folder()` gives a framework dagspace's folder in the text-forward checkout). `tests/test_boundaries.py` checks that `research/` and `scripts/` import only the framework names text-forward's `tests/test_project_api.py` lists; to use another, add it there (in text-forward) deliberately. Contract checks for project dagspaces are in `tests/research/` (shared helpers: `tests/_contracts.py`).

## Architecture

### Dagspace Pattern
Each domain pipeline is a self-contained "dagspace" under `dagspaces/{name}/` with the layout below. Since split phase 2f, project dagspaces (structured_extraction, sae_ontology) live in `research/dagspaces/` and run as `python -m research.dagspaces.<name>.cli`; the CVPR-2027 line (ci_heuristic, vlm_geoprivacy_aug) is in `pendulating/ci-geoprivacy`. Since phase 2a the trainer is the framework dagspace `training` (`dagspaces/training/`, generic SFT/GRPO with reward plugins); the m-series reward, its data prep and gates are in `research/reward/`, the KTO arms in `research/kto/`, and their pipelines, sweeps and `training/grpo/m_series.yaml` in `research/conf/training/`. `tests/boundaries.py` (`package()`, `folder()`) maps a dagspace name to its place. Each has:
- `cli.py` - Hydra entry point (`python -m dagspaces.{name}.cli`)
- `orchestrator.py` - DAG execution (imports shared utilities from `common/orchestrator.py`): loads pipeline graph, topologically sorts nodes, resolves inputs via ArtifactRegistry, submits jobs to SLURM or runs locally
- `conf/` - Hydra configs: `config.yaml` (base), `pipeline/` (DAG definitions), `prompt/` (LLM templates)
- `runners/` - Stage runner classes extending `StageRunner` base; lazy-loaded via `get_stage_registry()`
- `stages/` - Stage implementation functions

Core dagspaces:
- **structured_extraction** — Norm extraction from fiction novels (CI tuples + Raz norms → normative simulacra). Stages adopted from lfpw 2026-12-20: strict JSON (no repair), failed rows kept and marked in `*_error` columns, one length rerun, a snippet-in-chunk check, no book context. Runs set `runtime.on_context_overflow: fail_row`, `on_template_error: fail_row`, `reasoning_fallback: raise`. Needs the spaCy model `en_core_web_sm`. Outputs from before then (all COLM corpora) use the old schema; `research/reward/extraction_compat.py` reads both.
- **training** — SFT and GRPO (`dagspaces.training.cli`). Its GRPO stage calls the plugins `training.grpo` names (`reward`, `dataset_builder`, optional `prepare`, `rollout_template`, `run_metadata`, `promotion_gates`, `preflight`; `dagspaces/training/plugins.py`); `research/conf/training/project/normative_simulacra.yaml`, in every project pipeline's defaults, selects the m-series ones. Project stages (`sft_data_prep`, `norm_universe`, `kto_training`) register through `pipeline.stage_runners`. Runs keep the experiment name `grpo_training` and W&B project `grpo-ci-training`.

Benchmark dagspaces (the five CI-aligned benchmarks the paper reports, plus controls):
- **goldcoin_hipaa** — GoldCoin-HIPAA (healthcare CI)
- **privacylens** — PrivacyLens (QA probing + leakage/helpfulness judgment)
- **confaide** — ConfAIde tiers
- **cirl** — CIRL-729 action set (judge-free leakage/utility). PrivacyLens-under-CIRL-protocol lives in `privacylens` as `pipeline=privacylens_cirl_protocol`, not here.
- **vlm_geoprivacy_bench** — VLM-GeoPrivacy (visual geolocation CI)
- **mmlu**, **simpleqa_verified** — capability controls. simpleqa_verified is not reported in the paper and is disabled in `eval_all`'s `all_benchmarks.yaml`.
- **eval_all** — the sweep driver that runs a model set across every benchmark above

Also present: **sae_ontology** (SAE feature-ontology analysis). The CVPR-2027 line (ci_heuristic, vlm_geoprivacy_aug) moved to its own repo, `pendulating/ci-geoprivacy` (checkout `/share/ju/matt/ci-geoprivacy`), on 2026-12-21.

### The GRPO reward (m-series)

`training.grpo.reward_composition: modular` selects `research/reward/modular_reward.py` (built by the `reward` plugin, `research/reward/m_series.py`). A completion is routed exactly once: it scores 0 unless it parses and is schema-complete (`R-VALID`); abstentions and gold-no-flow chunks take a fixed `A-ABSTAIN` table with no server calls; everything else takes the scored path

    R = max(0.50·R_DIRECT + 0.25·R_GROUND + 0.25·R_CONTRAST, 0.15)

with one verifiable core and two **removable** listwise-judge auxiliaries. Weights are not tuned: the core weighs 2× each active auxiliary, auxiliaries weigh equally, and removal renormalizes (so `-ground` gives 0.67/0.33 and `-aux` gives a core-only 1.00). A cell is defined by `reward_auxiliaries` + `task_mix` + the `reward_core` toggle; see `research/conf/training/sweep/grpo_m2_grid.yaml`, which is the pre-registration record.

Naming trap: the core's weight key is `"outcome"`, but `core_mode` defaults to `"direct"`, so the term that actually runs is **R-DIRECT** (retrieve the nearest `governs_info_flow` norm, derive a reference label from its deontic force × act polarity, score the policy's own appropriateness label against it, chunk-fixed denominator, τ=0.55). The legacy frozen-answerer probe core (`core_mode: "outcome"`) was REMOVED 2026-08-12; `core_mode` now rejects anything but `"direct"`. Confirm which one a run used from its launch log: it prints `[modular_reward] chunk-denominator R-DIRECT active (tau=..., gold_k=...)`.

**The v9 keeper (`directional` composition) was DEPRECATED 2026-08-05 and REMOVED 2026-08-12.** `stages/rewards.py`, `training/grpo/online_rground_external.yaml`, the five v9 sweeps, and the v8/v9/v10/v11probe model configs are gone; `research/reward/parsing.py` now holds the completion parsers the m-series needs. `reward_composition` other than `modular` raises. Do not report v9 numbers: v9 trained from a qwen-teacher-era SFT base, so any v9-vs-m2 gap is an SFT lineage difference rather than an RL result. The reported checkpoints are the m2 `full` GRPO cell at checkpoint-450 and the k3 `verdict` KTO arm, which share a merged SFT base. `answerer_client.py` and the outcome core were removed 2026-08-12; the `answerer:` config node survives only as the listwise judge's fallback when `aux_judge:` is absent: base URL via `aux_scorers._resolve_judge_url`, and model name in `aux_scorers` (default `gemma-4-31b`). The rest of the v9-era stack (`OnlineRGround`, the `reward_prep` stage, the legacy prescreen, the 11 non-modular `training/grpo/*` configs and their pipelines) was deleted 2026-11-09 (69acad7); the project pipelines select `training/grpo=m_series` (the framework default is the generic `training/grpo=default` and `pipeline=sft`).

### Shared Configuration

Model configs live in `dagspaces/common/conf/` and are resolved by all dagspaces via Hydra searchpath (`pkg://dagspaces.common.conf`). Dagspace-local `conf/model/` or `conf/hydra/launcher/` overrides take precedence when present. This cluster's SLURM launchers are in `cluster/conf/common/hydra/launcher/` (split phase 3c); they take the place, by name, of the generic set in `dagspaces/common/conf/hydra/launcher/` (`local`, `slurm_cpu`, `slurm_gpu_{1,2,4}x`, `slurm_train_{1..4}x`, `slurm_monitor`; site settings from `server.env`, `TEXT_FORWARD_SLURM_{PARTITION,ACCOUNT,QOS,CONSTRAINT,EXCLUDE}`). `pyproject.toml` `[tool.text-forward] conf-roots` puts `cluster/conf` and `research/conf` on every dagspace's search path through `hydra_plugins/text_forward_searchpath`. Since phase 3d the project's checkpoint model configs are in `research/conf/common/model/` and the eval_all paper sweeps in `research/conf/eval_all/sweep/`, under the same names; framework model configs read weights from `${oc.env:TEXT_FORWARD_MODEL_ZOO}`. Stage job names are `<TEXT_FORWARD_JOB_PREFIX, default $USER>-<job>`.

Site-specific settings (SLURM partition, project paths, NCCL) are in `server.env`, loaded automatically by `ensure_dotenv()`. Copy `server.env.example` to `server.env` for a new cluster. Runs go to the SLURM cluster `g3` (B300/B200; account and QOS `nissenbaum`, `g3` for multi-GPU; 1-day limit). This login node defaults to unicorn, so launch drivers with `cluster/submit_on_g3.sh <module> [overrides]` (see `wiki/slurm-and-env.md`; the generic launchers and `server.env` keys are in `docs/slurm-and-env.md`).

### Key Abstractions

**Common modules** (`dagspaces/common/`): `orchestrator.py` (shared DAG utilities, dataclasses, SLURM helpers, `build_run_config()`), `vllm_inference.py` (direct LLM inference with LoRA support and think-block stripping), `wandb_logger.py` (experiment tracking with auto-tagging for cross-model comparison), `stage_utils.py` (`ensure_dotenv`, `extract_last_json`, `sanitize_for_json`), `config_schema.py` (pipeline dataclasses), `runners/base.py` (StageRunner protocol).

**StageRunner** (`dagspaces/common/runners/base.py`): Base class all runners extend. Receives `StageExecutionContext` with cfg, node spec, resolved inputs, output paths, and optional WandbLogger. Returns `StageResult`.

**Pipeline Graph** (`dagspaces/common/config_schema.py`): `PipelineGraphSpec` / `PipelineNodeSpec` dataclasses define DAG structure. Nodes declare stage name, dependencies, inputs (referencing sources or other node outputs), outputs, per-node config overrides, and optional SLURM launcher override.

**ArtifactRegistry**: Tracks sources and node outputs. Cross-node input references resolve as `node_name.output_key` or `source_name`.

### LLM / GPU Patterns
- Stages use vLLM directly via the shared utility `dagspaces/common/vllm_inference.py` (`run_vllm_inference()`)
- The `LLM` class handles multi-GPU tensor parallelism internally via `distributed_executor_backend="mp"`
- GPU sanitization: orchestrator probes each GPU in a subprocess before stage execution, removes broken ones, adjusts tensor parallelism automatically
- Set `TEXT_FORWARD_SKIP_GPU_SANITIZE=1` to bypass GPU checks
- NCCL env vars for PCIe GPUs (P2P/IB/SHM disable) are configured via `server.env`
- When `chat_template_kwargs.enable_thinking` is `false`, vLLM inference automatically strips `<think>` blocks from model output
- Prompts loaded from YAML configs under `conf/prompt/`

### Hydra Configuration
- Version base: `1.3`
- Uses config composition, `@package` directives, `${oc.env:VAR}` interpolation
- Pipeline YAML defines the full DAG including per-node overrides and launcher selection
- Shared configs resolved via `hydra.searchpath: [pkg://dagspaces.common.conf]`
- Outputs go to `outputs/YYYY-MM-DD_experiment_name/HH-MM-SS/` with `.hydra/` metadata

### W&B Integration
`common/wandb_logger.py` is the canonical implementation; each dagspace has a thin shim with dagspace-specific defaults (project name, column exclusions). Runs are auto-tagged with `bench:<dagspace>`, `family:<model>`, `finetuned`/`base`, `task:<eval_task>`. Supports single-run or per-stage runs, table sampling. This project's own W&B keys, tags and columns (the SFT flow toggles, the contrastive keys, GRPO lineage tags, `sft_data_prep` full tables, the `norm_universe_json` exclusion) are in `research/wandb_metadata.py`, which `pyproject.toml` names as `[tool.text-forward] wandb-metadata`; the project's SFT data-prep toggles are set in `research/conf/training/project/normative_simulacra.yaml`. Settings use `TEXT_FORWARD_*` names only: the `TRAWLER_`/`UAIR_` aliases were dropped 2026-12-21.

## Adding a New Stage
Details: `docs/add-a-stage.md` (a new dagspace: `docs/add-a-dagspace.md`).
1. Create stage function in `dagspaces/{name}/stages/mystage.py`
2. Create runner class in `dagspaces/{name}/runners/mystage.py` extending `StageRunner`
3. Register in `dagspaces/{name}/runners/__init__.py` inside `get_stage_registry()`
4. Add node to a pipeline YAML in `conf/pipeline/`
5. Optionally add prompt config in `conf/prompt/`

## Adding a New Model
Details: `docs/add-a-model.md` and `docs/models.md`.
1. Download to `$TEXT_FORWARD_MODEL_ZOO/<ModelName>/` (the zoo folder from `server.env`)
2. Create `dagspaces/common/conf/model/<model-family>/<variant>.yaml` with `@package _global_` format and `model_source: ${oc.env:TEXT_FORWARD_MODEL_ZOO}/<ModelName>` (e.g., `qwen3.5-9b/base.yaml`). A fine-tuned checkpoint of this project (sft-*, m2-*, k3-*) goes in `research/conf/common/model/<model-family>/` instead (split phase 3d), with paths under `${project_root:}`; `tests/common/test_model_configs.py` keeps framework model configs free of them.
3. Use with any dagspace: `model=<model-family>/<variant>` (e.g., `model=qwen3.5-9b/base`, `model=qwen3.5-9b/m2-full-ckpt450`)

## Key Dependencies
hydra-core, hydra-submitit-launcher, omegaconf, vllm (>=0.17.0), pandas, pyarrow, wandb, torch, transformers, sentence-transformers, trl, peft
