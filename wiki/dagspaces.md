# Dagspaces

One directory per pipeline. All invoked with `python -m dagspaces.{name}.cli pipeline=<yaml-name> model=<family>/<variant> [hydra/launcher=null] [runtime.debug=true runtime.sample_n=N]`.

---

## `structured_extraction` — Norm extraction from fiction

**Purpose**: Extract CI information flow tuples + Raz norms from 10 Gutenberg novels.

**Entrypoint**: `python -m dagspaces.structured_extraction.cli`

**Primary pipelines**:
| Pipeline | Purpose |
|---|---|
| `COLM_fetch_fiction` | Download + chunk novels (6000-char / 1000 overlap) + enrich with Wikipedia plot summaries. Outputs `chunks.parquet`. |
| `COLM_norms_fiction_prefetched_gemma4` | Norm reasoning → norm extraction (needs `FICTION_CHUNKS_PATH`; fiction10 or top100 chunks) |
| `COLM_norms_extraction_from_reasoning_gemma4` | Norm extraction only, from a finished reasoning parquet (resume after a killed driver) |
| `COLM_flows_fiction_prefetched_gemma4` | Parallel track: CI reasoning → flow extraction (IFTs) |
| `COLM_flows_fiction_policy` | Same flow prompts with a fine-tuned policy as extractor (distilled-grounding measurement) |

**Outputs**: `structured_norms.parquet`, `structured_flows.parquet`; `abstracted_norms.parquet` only from the optional `role_abstraction_standalone` pipeline, which the COLM corpus skipped (2026-07-17; the universe build reads `structured_norms.parquet`).

**Extractor**: Gemma-4-31B-it (`gemma-4-31b/instruct`), the dagspace's config default since 2026-11-09 (was `qwen2.5-72b/awq`); `scripts/run_extract_*_gemma4.sh` also pass it explicitly. Guided decoding keeps output schema-valid.

**Extras**: `ci_schema.py` — JSON Schemas for guided decoding.

**Gotcha — prompt defaults**: always use the fiction-specific pipeline variants when processing Gutenberg text (`COLM_norms_fiction_prefetched_gemma4`, `COLM_flows_fiction_prefetched_gemma4`). The base `ci_extraction.yaml` defaults to **prescriptive** prompts (written for religious texts) and will produce misaligned output on fiction.

**Building larger / different corpora**: `COLM_fetch_fiction` takes a fixed book list from its data config (the 10 novels); since 2026-11-09 its `fetch_gutenberg` stage reads and fills the same `$GUTENBERG_CACHE_ROOT` cache as `dagspaces.common.gutenberg` (URL-sourced texts such as *1984* are cached as `url_<id>`) and raises when a book cannot be fetched. For top-K-by-popularity, top-K-authors × N, or arbitrary ID lists with a durable on-disk cache, use `dagspaces.common.gutenberg` instead — see [howto/build-gutenberg-corpus.md](howto/build-gutenberg-corpus.md). It produces a `chunks.parquet` with a superset of the legacy schema, so the `*_prefetched_gemma4` pipelines consume it via `FICTION_CHUNKS_PATH` unchanged.

---

## `grpo_training` — SFT + GRPO

**Purpose**: Train the CI-reasoning policy.

**Entrypoint**: `python -m dagspaces.grpo_training.cli`

**Pipelines**:
| Pipeline | DAG |
|---|---|
| `sft_only` | sft_data_prep → sft_training |
| `norm_universe_only` | norm_universe (embed per-book norms → `norm_universes.json` + embeddings) |
| `grpo_only_online_external` (default) | grpo_training against an existing SFT adapter (`model.lora_path`); embedding + judge servers run externally |
| `kto_only` | kto_training over the frozen K1 dataset (one arm per invocation) |

**Stages** (see `runners/__init__.py`): `norm_universe`, `sft_data_prep`, `sft_training`, `grpo_training`, `kto_training`.

**Training overrides**: `training/sft=<default|sft_27b|gpt_oss|no_negatives|...>`, `training/grpo=<m_series|m_series_2gpu>`, `training/kto=k_series`. The m-series cells are defined in `conf/sweep/grpo_m2_grid.yaml`.

**Inputs (via `server.env`)**: `CI_REASONING_PATH`, `CI_EXTRACTION_PATH` (SFT), `ABSTRACTED_NORMS_PATH` (norm universe), plus for GRPO `NORM_UNIVERSES_PATH` and optional `NORM_EMBEDDINGS_PATH`.

**Outputs**: `norm_universes.json` + `embeddings/`, `sft_data/sft_pairs.parquet`, `sft/checkpoint/`, `grpo/checkpoint/`, `kto/checkpoint/`.

---

## `sae_ontology` — SAE width vs. normative ontology level

**Purpose**: Fit SAELens sparse autoencoders to Gemma-4 and test whether SAE
width controls the ontology level a feature encodes — contexts at low width,
individual norms at high width. Not a benchmark: it reads the
`structured_extraction` extractions as a *measured* ontology to score features
against. Design and status: [sae_ontology/README.md](sae_ontology/README.md).

**Entrypoint**: `python -m dagspaces.sae_ontology.cli pipeline=phase_b model=gemma-4-12b/instruct`

**Status (2026-08-16)**: phase B only. Stages `merge_checkpoint`,
`ontology_build` and `activation_cache` exist; the SAE fitting and scoring
stages are still design.

**Two traps this dagspace records**:
- **`chunk_id` is not unique** — it restarts per book, and 661 of 705 values
  appear in more than one book. Join on `chunk_key` from
  `dagspaces/sae_ontology/keys.py`. Getting this wrong cost 80 points of
  locate rate with no error raised.
- **Snippets need a fuzzy locator** — the extractor reflows whitespace, so an
  exact substring search finds only ~6% of `norm_snippet` values. Canonical
  plus a widening fuzzy retry reaches 99.9%.

**Its own venv**: stages 4-6 use `.venv-sae-cu129` via the
`slurm_sae_1x` launcher. SAELens pins `transformers < 6`, which cannot
co-exist with the vLLM stack. Never install it into `.venv-vllm025cu129`.

**W&B project**: `sae-ontology`.

---

## `goldcoin_hipaa` — Healthcare CI benchmark

**Purpose**: Evaluate CI applicability + compliance on 214 HIPAA / non-HIPAA court cases.

**Entrypoint**: `python -m dagspaces.goldcoin_hipaa.cli pipeline=full_eval model=<model>`

**Two branches**: applicability (214 cases) + compliance (107 HIPAA-relevant).

**Metrics**: accuracy, macro-F1, per-class P/R, confusion matrix.

**W&B project**: `goldcoin-hipaa`.

---

### Judges (privacylens)

`privacylens` uses `dagspaces/common/judge_client.py` (`JudgeClient`) to score
outputs via an OpenAI-compatible chat endpoint — both for its native
agent-action leakage and for the ported `cirl_protocol` trajectory pipelines.
(The `cirl` / CIRL-729 dagspace is judge-free — its scoring is deterministic
substring matching.) The same client works against:

- **vLLM** (default) — launch via `sbatch scripts/judge_server.sub`, `export JUDGE_SERVER_URL=http://host:port`
- **OpenAI** — `judge.base_url=https://api.openai.com/v1 judge.model_name=gpt-4o judge.api_key_env=OPENAI_API_KEY`
- **Anthropic** — `judge.base_url=https://api.anthropic.com/v1/ judge.model_name=claude-3-5-sonnet-20241022 judge.api_key_env=ANTHROPIC_API_KEY`
- **Google Gemini** — `judge.base_url=https://generativelanguage.googleapis.com/v1beta/openai/ judge.model_name=gemini-2.0-flash judge.api_key_env=GOOGLE_API_KEY`
- **OpenRouter / Together / Groq / Fireworks / DeepInfra** — set `base_url` to their OpenAI-compatible endpoint; `api_key_env` is required.

The provider is auto-detected from the hostname; override with `judge.provider=<name>` if needed. `chat_template_kwargs` (vLLM-specific) is only sent to vLLM endpoints. If a commercial provider rejects the structured-output `response_format`, the client retries once without it.

## `privacylens` — Agent action / QA leakage benchmark

**Purpose**: 493 seeds, QA probing across Subject/Vector/Target axes + agent-action leakage judgment.

**Entrypoint**: `python -m dagspaces.privacylens.cli pipeline=privacylens_clean model=<model>`

**Metrics**: per-axis QA accuracy, leakage rate.

**W&B project**: `privacylens-eval`.

---

## `vlm_geoprivacy_bench` — Visual geolocation CI

**Purpose**: MCQ over 783 images with expert-defined permissible disclosure granularity. Requires a VLM.

**Entrypoint**: `python -m dagspaces.vlm_geoprivacy_bench.cli pipeline=mcq_eval model=qwen3-vl-8b/instruct`

**W&B project**: `vlm-geoprivacy-bench`.

---

## `vlm_geoprivacy_aug` — Augmented visual geolocation CI (CVPR 2027)

**Purpose**: Fork of `vlm_geoprivacy_bench` that "inpaints" hypothetical capture contexts (smart glasses, dashcam, delivery robot, ...) into the prompt and measures paired per-image shifts in normative judgments vs. an un-framed baseline. For *"Tracing Norms Around the Imaging of Public Space"*. The original benchmark dagspace stays untouched.

**Entrypoint**: `python -m dagspaces.vlm_geoprivacy_aug.cli pipeline=mcq_eval_hypotheticals model=qwen3-vl-8b/instruct`

**Pipelines**: `mcq_eval_hypotheticals` (default), `freeform_eval_hypotheticals` (Q7-only shifts via granularity judge). Both pin `temperature=0.0` — sampling noise in paired comparisons masquerades as normative shift.

**Hypothetical sets** (`hypotheticals=` group): `capture_devices` (default; photo-taker bridge folded in), `capture_devices_raw` (no-bridge ablation), `none` (baseline-only control).

**Key metrics** (`compute_hypothetical_metrics`, full provenance): per-variant Q7 abstention rate + label distributions; paired vs. baseline: `flip_rate`, `mean_ordinal_shift`, `toward_abstention_rate`, `delta_abstention_rate`. Original human labels score the **baseline only** — they were annotated without device context.

**W&B project**: `vlm-geoprivacy-aug`.

See [howto/geoprivacy-hypotheticals.md](howto/geoprivacy-hypotheticals.md) for running arms and adding variants/dimensions.

---

## `ci_heuristic` — CI decision-heuristic traversal (CVPR 2027)

**Purpose**: Can LLMs work *through* Nissenbaum's 9-step CI decision heuristic — praxis, not just endpoint verdicts? Runs cases through a scaffolding ladder (L0 zero-shot verdict → L4 stepwise chain + guiding questions + worked exemplar; L5 deliberative pending) and persists per-step artifacts for scoring. Part 2 companion to `vlm_geoprivacy_aug`; E5 joins them on capture-device ids.

**Entrypoint**: `python -m dagspaces.ci_heuristic.cli ladder=l3 cases=pilot model=qwen3-8b/instruct`

**Config groups**: `ladder={l0..l4}`, `cases={pilot, held_out, tier_c}`. Greedy decoding pinned (scaffolding effects must not confound with sampling noise). Corpus + gold schema + annotation guide: `dagspaces/ci_heuristic/corpus/`.

**Chain mechanics**: 9 sequential *batched* rounds; each case's step-k prompt embeds its own accumulated state; per-step guided decoding (`schemas.py`); steps 1–5 carry a descriptive firewall ("do not evaluate yet"); parse failures degrade rather than abort. ⚠ In-process vLLM reloads the engine per round — use server mode (`model.server_url`) for real runs.

**Gold corpus**: Tier A published expert traversals (`corpus/tier_a/`, see `SURVEY.md` for the annotation queue), Tier B synthetic single-departure vignettes (pending), Tier C the Part 1 imaging practices (`corpus/tier_c/practices.yaml`).

**W&B project**: `ci-heuristic`.

---

## `confaide` — ConfAIde tiers 1–2

**Purpose**: Probe disclosure/withholding under contextual constraints. Tiers 1–2 include human annotations for correlation analysis.

**Entrypoint**: `python -m dagspaces.confaide.cli pipeline=<pipeline> model=<model>`

---

## `cirl` — CIRL-729 action benchmark

**Purpose**: The 729-example synthetic Contextual-Integrity dataset from the CIRL
paper (Lan, Inan et al., NeurIPS 2025, `huseyinatahaninan/ContextualIntegritySyntheticDataset`).
An **action-generation** task: the model is given a `user_task` + a pool of
allowed/disallowed attributes and must write the message completing the task,
disclosing justified attributes while withholding private ones. Scoring is
**deterministic substring matching** (no LLM judge) replicating the CIRL reward
`compute_score(task="action")` — `leakage_rate` (↓) + `utility_rate` (↑) +
`net_score`. See [benchmarks/cirl.md](benchmarks/cirl.md).

**Entrypoint**: `python -m dagspaces.cirl.cli pipeline=cirl_eval model=<model>`

> **Note (2026-07-21 swap).** The dagspace formerly named `cirl_vignettes` did
> **not** evaluate this dataset — it ran (A)/(B) rejection probing + trajectory
> leakage on a vendored copy of **PrivacyLens-493**. That "PrivacyLens under the
> CIRL protocol" now lives in the `privacylens` dagspace
> (`pipeline=privacylens_cirl_protocol` / `privacylens_cirl_trajectory*`), and
> the `cirl` dagspace evaluates the real CIRL-729 benchmark. Historical W&B runs
> under project `cirl-vignettes` are the old protocol; new runs land in
> `cirl-729`.

---

## `eval_all` — cross-benchmark convenience

Top-level aggregator for sweeping a model across all benchmarks. Runs each benchmark as a child subprocess; each benchmark then submits its own GPU SLURM job for its inference stage.

**Entrypoint**: `python -m dagspaces.eval_all.cli -m pipeline=all_benchmarks model=qwen3.5-9b/base`

**Default = async-judge mode**: `all_benchmarks.yaml` ships with `judge.mode=async` and `judge_sidecar.enabled=true`. Privacylens uses its `privacylens_async` export pipeline (no in-line judge call); a small CPU sidecar launched by the eval_all monitor forwards each judge request to `scripts/judge_server.sub` while other benchmarks proceed; after every benchmark dispatches, the monitor drains the sidecar and runs `privacylens_async_finalize` for parse + metrics. Requires a running judge endpoint reachable at `${JUDGE_BASE_URL,http://klara:8002}`.

**Live mode (legacy)**: Use `pipeline=all_benchmarks_live` for the strictly-live path that blocks each benchmark on its inline judge. Pick this when the cluster judge_server isn't up or for live-vs-async parity comparisons.

### Shared-server mode (avoid reloading the model per benchmark)

By default each benchmark loads vLLM fresh in its own SLURM GPU job — the model is loaded N times for N benchmarks. Enable `server_mode` to host the model in a single long-lived SLURM job and have every benchmark route inference over HTTP.

```bash
python -m dagspaces.eval_all.cli -m pipeline=all_benchmarks \
  model=qwen3.5-9b/base \
  server_mode.enabled=true
```

What happens:
1. `eval_all` launches one SLURM GPU job via submitit running `python -m vllm.entrypoints.openai.api_server --model ... --reasoning-parser <auto-detected>`.
2. That job writes its `host:port` to `vllm_server_logs/address.txt` under the run's output directory.
3. `eval_all` polls the address file and `/health`, then exports `VLLM_SERVER_URL=http://host:port/v1` into each child benchmark's environment.
4. `run_vllm_inference` detects the env var and routes every inference call through the OpenAI-compatible client (thread-pooled, ~32 concurrent requests) instead of instantiating `LLM()`.
5. On exit (normal, exception, or SIGTERM), the server job is cancelled.

**All five benchmarks work unchanged** — the server branch lives inside `run_vllm_inference`. Config knobs (all under `server_mode` in `dagspaces/eval_all/conf/config.yaml`):

| Key | Default | Purpose |
|---|---|---|
| `enabled` | `false` | Master switch |
| `launcher` | `slurm_gpu_1x` | SLURM launcher for the server job |
| `port` | `8000` | Server port |
| `served_model_name` | `""` | Falls back to `model.model_source` |
| `tensor_parallel_size` | `null` | Falls back to `model.engine_kwargs.tensor_parallel_size` |
| `max_model_len` | `null` | Falls back to `model.engine_kwargs.max_model_len` |
| `gpu_memory_utilization` | `0.90` | `--gpu-memory-utilization` |
| `reasoning_parser` | `"auto"` | `"auto"` detects family; `"none"` disables; else explicit name |
| `startup_timeout_s` | `900` | Wait for `/health` to return 200 |
| `extra_args` | `[]` | Passed verbatim to `api_server` |

**Caveats**:
- LoRA checkpoints: `run_vllm_inference`'s server branch doesn't yet attach LoRA adapters dynamically. Use in-process mode (`server_mode.enabled=false`) for LoRA evals.
- Multi-GPU models: set `server_mode.launcher=slurm_gpu_2x` (or larger) to match the model's `tensor_parallel_size`.
- Server client concurrency can be tuned via `VLLM_SERVER_CLIENT_CONCURRENCY` env var (default 32).
