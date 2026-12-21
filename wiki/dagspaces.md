# Dagspaces

One directory per pipeline. All invoked with `python -m dagspaces.{name}.cli pipeline=<yaml-name> model=<family>/<variant> [hydra/launcher=null] [runtime.debug=true runtime.sample_n=N]`.

---

## `structured_extraction` — Norm extraction from fiction

**Purpose**: Extract CI information flow tuples + Raz norms from 10 Gutenberg novels.

**Entrypoint**: `python -m research.dagspaces.structured_extraction.cli`

**Primary pipelines** (the stages were adopted from lfpw on 2026-12-20; the COLM 2026 pipelines `COLM_fetch_fiction`, `COLM_{norms,flows}_fiction_prefetched_gemma4`, `COLM_norms_extraction_from_reasoning_gemma4`, `COLM_flows_fiction_policy` and `role_abstraction_standalone` are at tag `colm-extraction-2026`):
| Pipeline | Purpose |
|---|---|
| `fiction_fetch` | Clean (cleaner v2) and chunk novels (6000-char / 1000 overlap); default corpus `data/fiction10.yaml`. Outputs `chunks.parquet`. No book summaries (lfpw d-0008). |
| `fiction_norms_prefetched` | Norm reasoning → norm extraction from `FICTION_CHUNKS_PATH` |
| `fiction_flows_prefetched` | CI reasoning → flow extraction (IFTs) from `FICTION_CHUNKS_PATH` |
| `norm_extraction`, `ci_extraction`, `norm_extraction_fiction`, `norm_reasoning_fiction` | Fetch + stages in one DAG; the first two use the prescriptive prompts |
| `fiction_front_matter` | Where each book's text proper starts (lfpw d-0060). The model is asked about the sections that start in the first 10%; its book table is `fiction_fetch`'s `FRONT_MATTER_PATH`. |
| `fiction_party_passes` | Over `FLOWS_PATH`: is each party string multiparty, then which BookNLP characters of its chunk it names (`BOOKNLP_DIR`), with -1 / -2 / -3 for not-a-candidate / group / narrator-or-reader (lfpw d-0086 to d-0095) |
| `fiction_abstraction` | Over `PARTY_LINKING_PATH`: the unique values of the six flow fields, then levels 1–3 of "abstract this:" (or `general_concept`, `concept_one_phrase`), each reusing earlier levels; `abstraction.replicates=K` votes over K sweeps (lfpw d-0102 to d-0110) |

**Full order with the extras**: `fiction_front_matter` → `fiction_fetch` (`FRONT_MATTER_PATH`) → `run_booknlp.py` on the fetch's `texts.parquet` → `fiction_flows_prefetched` → `fiction_party_passes` → `fiction_abstraction`. BookNLP is not a DAG stage. It needs transformers 4.x and runs in its own environment: `PYTHONUTF8=1 uv run --script research/dagspaces/structured_extraction/run_booknlp.py --texts … --out-dir …`. The big-model weights are at `/scratch/$USER/zoo/models/{booknlp,google}` on g3-compute-12; set `BOOKNLP_MODEL_DIR` and `BOOKNLP_BASE_MODELS_ROOT` elsewhere. The party passes replay the fetch's chunking over BookNLP's copy of each text and refuse a chunk that differs, so the BookNLP run must be over the same fetch.

**What the lfpw stages do differently** (decision ids are lfpw's, `/share/ju/matt/lfpw/notebooks/decisions.jsonl`):
- Strict JSON: no `json_repair`; an unparseable reply is a failed row (d-0001). Failed rows are kept and marked in `ci_reasoning_error`, `ci_extraction_error`, `norm_reasoning_error`, `norm_extraction_error` (d-0020).
- The config sets `runtime.on_context_overflow: fail_row`, `on_template_error: fail_row` and `reasoning_fallback: raise`. A prompt that does not fit is not clamped, and a reasoning split that fails is not regex-guessed.
- Rows cut at `max_tokens` get one rerun: at `length_rerun.max_tokens` (16384) in the reasoning stages, and at twice the cap in norm extraction (d-0058, d-0067, d-0072).
- Snippet check: a flow or norm whose quote is not in its chunk is skipped. A chunk left with nothing becomes one failed row (d-0038).
- Chunks with no exchange or no content are carried once with null columns.
- `is_new_flow` → `ci_novel_flow`. There are no flow or norm caps. `raz_act_polarity` is added; `norm_source` and `confidence_quant` are gone from norms; `condition_of_application` is never null.
- One norm-reasoning row per chunk. Norm extraction makes one call per reasoning entry, giving one row per norm (`extracted_norm_index`).
- Name flags (`norm_quality_flags`) come from spaCy NER (`en_core_web_sm`, a dependency) plus titles. There is no per-novel blocklist and no role abstraction.
- Consumers read both schemas through `research/reward/extraction_compat.py`; old-schema SFT output is byte-identical.

**Outputs**: `structured_norms.parquet` (norms), `ci_flows.parquet` (flows), and their reasoning parquets.

**Extractor**: Gemma-4-31B-it (`gemma-4-31b/instruct`), the dagspace's config default since 2026-11-09 (was `qwen2.5-72b/awq`); `scripts/run_extract_*_gemma4.sh` also pass it explicitly. Guided decoding keeps output schema-valid.

**Extras**: `ci_schema.py` — JSON Schemas for guided decoding.

**Gotcha — prompt defaults**: always use the fiction-specific pipeline variants when processing Gutenberg text (`fiction_norms_prefetched`, `fiction_flows_prefetched`). The base `ci_extraction.yaml` defaults to **prescriptive** prompts (written for religious texts) and will produce misaligned output on fiction.

**Building larger / different corpora**: `fiction_fetch` takes a book list from its data config: `gutenberg_ids`, `text_urls` (cached as `url_<id>`), or local files under `books: [{id, path, text_start?}]`. An optional `text_start` gives the first words of the text proper; the front matter before them is dropped (lfpw d-0039). The stage reads and fills the `$GUTENBERG_CACHE_ROOT` cache shared with `dagspaces.common.gutenberg`. The cache holds cleaned text, so each cleaner version has its own folders (`raw_clean2/`, `chunks/clean2_cs…`); v1, the COLM corpus, keeps `raw/` and `chunks/cs…`. For top-K-by-popularity, top-K-authors × N, or arbitrary ID lists with a durable on-disk cache, use `dagspaces.common.gutenberg` instead — see [howto/build-gutenberg-corpus.md](howto/build-gutenberg-corpus.md). It produces a `chunks.parquet` with a superset of the legacy schema, so the `fiction_*_prefetched` pipelines consume it via `FICTION_CHUNKS_PATH` unchanged.

---

## Training (`training` + `research/reward`, `research/kto`) — SFT + GRPO + KTO

**Purpose**: Train the CI-reasoning policy. Since split phase 2a the trainer is the framework dagspace `training` (generic SFT/GRPO, reward plugins); this project supplies the m-series reward (`research/reward/`), the KTO arms (`research/kto/`) and the pipelines and sweeps below (`research/conf/training/`). Each project pipeline adds `/project: normative_simulacra`, which selects `training/grpo=m_series` and its plugins and keeps the experiment name `grpo_training` and W&B project `grpo-ci-training`.

**Entrypoint**: `python -m dagspaces.training.cli`

**Pipelines**:
| Pipeline | DAG |
|---|---|
| `sft_only` | sft_data_prep → sft_training |
| `norm_universe_only` | norm_universe (embed per-book norms → `norm_universes.json` + embeddings) |
| `grpo_only_online_external` | grpo_training against an existing SFT adapter (`model.lora_path`); embedding + judge servers run externally |
| `kto_only` | kto_training over the frozen K1 dataset (one arm per invocation) |

**Stages**: `sft_training` and `grpo_training` from the framework (`dagspaces/training/runners/__init__.py`); `norm_universe`, `sft_data_prep` and `kto_training` from the project, registered by each pipeline's `pipeline.stage_runners`.

**Training overrides**: `training/sft=<default|sft_27b|gpt_oss>`, `training/grpo=m_series`, `training/kto=k_series`. The m-series cells are defined in `research/conf/training/sweep/grpo_m2_grid.yaml`.

**Inputs (via `server.env`)**: `CI_REASONING_PATH`, `CI_EXTRACTION_PATH` (SFT), `ABSTRACTED_NORMS_PATH` (norm universe), plus for GRPO `NORM_UNIVERSES_PATH` and optional `NORM_EMBEDDINGS_PATH`.

**Outputs**: `norm_universes.json` + `embeddings/`, `sft_data/sft_pairs.parquet`, `sft/checkpoint/`, `grpo/checkpoint/`, `kto/checkpoint/`.

---

## `sae_ontology` — SAE width vs. normative ontology level

**Purpose**: Fit SAELens sparse autoencoders to Gemma-4 and test whether SAE
width controls the ontology level a feature encodes — contexts at low width,
individual norms at high width. Not a benchmark: it reads the
`structured_extraction` extractions as a *measured* ontology to score features
against. Design and status: [sae_ontology/README.md](sae_ontology/README.md).

**Entrypoint**: `python -m research.dagspaces.sae_ontology.cli pipeline=phase_b model=gemma-4-12b/instruct`

**Status (2026-08-16)**: phase B only. Stages `merge_checkpoint`,
`ontology_build` and `activation_cache` exist; the SAE fitting and scoring
stages are still design.

**Two traps this dagspace records**:
- **`chunk_id` is not unique** — it restarts per book, and 661 of 705 values
  appear in more than one book. Join on `chunk_key` from
  `research/dagspaces/sae_ontology/keys.py`. Getting this wrong cost 80 points of
  locate rate with no error raised.
- **Snippets need a fuzzy locator** — the extractor reflows whitespace, so an
  exact substring search finds only ~6% of `norm_snippet` values. Canonical
  plus a widening fuzzy retry reaches 99.9%.

**Its own venv**: stages 4-6 use `.venv-sae-cu129` via the
`slurm_sae_1x` launcher. SAELens pins `transformers < 6`, which cannot
co-exist with the vLLM stack. Never install it into `.venv-vllm025cu129`.

**W&B project**: `sae-ontology`.

---


## The benchmark dagspaces (framework)

`goldcoin_hipaa`, `privacylens` (with its judges and the CIRL-protocol
pipelines), `confaide`, `cirl`, `vlm_geoprivacy_bench`, `mmlu`,
`simpleqa_verified` and the `eval_all` sweep driver (async judging,
shared-server mode, the benchmark entries) are framework dagspaces. Their
reference is [docs/benchmarks/README.md](https://github.com/pendulating/text-forward/blob/main/docs/benchmarks/README.md) and
[docs/benchmarks/eval_all.md](https://github.com/pendulating/text-forward/blob/main/docs/benchmarks/eval_all.md); what to quote
from each is [docs/metric-trust.md](https://github.com/pendulating/text-forward/blob/main/docs/metric-trust.md). This project's
paper sweeps are in `research/conf/eval_all/sweep/`; see
[howto/run-experiments.md](howto/run-experiments.md).

---

## `vlm_geoprivacy_aug` — Augmented visual geolocation CI (CVPR 2027)

**Purpose**: Fork of `vlm_geoprivacy_bench` that "inpaints" hypothetical capture contexts (smart glasses, dashcam, delivery robot, ...) into the prompt and measures paired per-image shifts in normative judgments vs. an un-framed baseline. For *"Tracing Norms Around the Imaging of Public Space"*. The original benchmark dagspace stays untouched.

**Entrypoint**: `python -m cvpr27.dagspaces.vlm_geoprivacy_aug.cli pipeline=mcq_eval_hypotheticals model=qwen3-vl-8b/instruct`

**Pipelines**: `mcq_eval_hypotheticals` (default), `freeform_eval_hypotheticals` (Q7-only shifts via granularity judge). Both pin `temperature=0.0` — sampling noise in paired comparisons masquerades as normative shift.

**Hypothetical sets** (`hypotheticals=` group): `capture_devices` (default; photo-taker bridge folded in), `capture_devices_raw` (no-bridge ablation), `none` (baseline-only control).

**Key metrics** (`compute_hypothetical_metrics`, full provenance): per-variant Q7 abstention rate + label distributions; paired vs. baseline: `flip_rate`, `mean_ordinal_shift`, `toward_abstention_rate`, `delta_abstention_rate`. Original human labels score the **baseline only** — they were annotated without device context.

**W&B project**: `vlm-geoprivacy-aug`.

See [howto/geoprivacy-hypotheticals.md](howto/geoprivacy-hypotheticals.md) for running arms and adding variants/dimensions.

---

## `ci_heuristic` — CI decision-heuristic traversal (CVPR 2027)

**Purpose**: Can LLMs work *through* Nissenbaum's 9-step CI decision heuristic — praxis, not just endpoint verdicts? Runs cases through a scaffolding ladder (L0 zero-shot verdict → L4 stepwise chain + guiding questions + worked exemplar; L5 deliberative pending) and persists per-step artifacts for scoring. Part 2 companion to `vlm_geoprivacy_aug`; E5 joins them on capture-device ids.

**Entrypoint**: `python -m cvpr27.dagspaces.ci_heuristic.cli ladder=l3 cases=pilot model=qwen3-8b/instruct`

**Config groups**: `ladder={l0..l4}`, `cases={pilot, held_out, tier_c}`. Greedy decoding pinned (scaffolding effects must not confound with sampling noise). Corpus + gold schema + annotation guide: `cvpr27/dagspaces/ci_heuristic/corpus/`.

**Chain mechanics**: 9 sequential *batched* rounds; each case's step-k prompt embeds its own accumulated state; per-step guided decoding (`schemas.py`); steps 1–5 carry a descriptive firewall ("do not evaluate yet"); parse failures degrade rather than abort. ⚠ In-process vLLM reloads the engine per round — use server mode (`model.server_url`) for real runs.

**Gold corpus**: Tier A published expert traversals (`corpus/tier_a/`, see `SURVEY.md` for the annotation queue), Tier B synthetic single-departure vignettes (pending), Tier C the Part 1 imaging practices (`corpus/tier_c/practices.yaml`).

**W&B project**: `ci-heuristic`.
