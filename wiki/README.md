# Trawler Wiki

Engineering reference for the COLM 2026 paper *"Reinforcing privacy reasoning in LLMs via normative simulacra from fiction"* (Franchi, Choksi, Triedman, Nissenbaum — Cornell Tech).

Manuscript: `papers/colm26_normative-simulacra/`. Experiment runbook: [howto/run-experiments.md](howto/run-experiments.md).

**Framework docs.** The generic pages (architecture, SLURM and `server.env`, models, thinking modes, metric trust, the benchmarks, the add-a-* guides, gotchas, project repos) are in text-forward's [`docs/`](https://github.com/pendulating/text-forward/blob/main/docs/README.md) (checkout: `$(text-forward-home)/docs/`), split out 2026-12-21. The wiki keeps this project's pages; a wiki page of the same name now holds only the project part and links to its docs page.

## Index

**Understanding the system**
- [overview.md](overview.md) — paper goals, end-to-end pipeline, three phases
- [architecture.md](architecture.md) — where this project's code and configs live on top of the framework (`research/`, `cluster/conf/`, `cvpr27/`); the framework architecture is [docs/architecture.md](https://github.com/pendulating/text-forward/blob/main/docs/architecture.md)
- [dagspaces.md](dagspaces.md) — per-dagspace reference for the project dagspaces: extraction (`structured_extraction`), training (`grpo_training`), `sae_ontology`, `ci_heuristic` and `vlm_geoprivacy_aug`; the CI benchmarks, the capability controls and `eval_all` are in [docs/benchmarks/](https://github.com/pendulating/text-forward/blob/main/docs/benchmarks/README.md)
- [docs/metric-trust.md](https://github.com/pendulating/text-forward/blob/main/docs/metric-trust.md) — what to quote per benchmark, format-adherence FAIL gate, `metric_provenance` schema (framework page)

**Method deep-dives**
- [2026-07-31_kto_plan.md](2026-07-31_kto_plan.md) — **⚠️ READ §19 FIRST: the camera-ready model ruling (2026-08-05)** — GRPO = m2 `full`, KTO = k3 `verdict`, v9-ckpt100 deprecated, both promoted over failed gates because the benchmarks are too noisy to arbitrate. §§1–18 are the k-series pre-registration and results: offline prospect-theoretic tuning on norm-grounded binary desirability labels, label-corrected counterfactual pairs from the audited m2 reward stack, held-out chunk split, and a mandatory corrected-SFT control; plus §17's gold-validity audit, which reframes the construct mismatch as a positive result about normative grounding
- [grpo_redesign/](grpo_redesign/README.md) — modular GRPO redesign (m-series). **SHIPPING as of 2026-08-05**: the m2 `full` cell is the camera-ready GRPO model, promoted by author ruling over its own failed gates ([2026-07-31_kto_plan.md §19](2026-07-31_kto_plan.md)). This tree is the design spec for what the paper reports, and also the ablation/limitations record: the m1 wave was invalidated by four stack defects, and the repaired m2 wave-A ran clean while still holding every cell near the blanket floor (post-mortems: `notebooks/wave-analysis/grpo_m{1,2}_wave_analysis_*.py`)
- [2026-08-05_distilled_grounding_plan.md](2026-08-05_distilled_grounding_plan.md) — **PLAN, not yet run.** Re-run the two-stage `structured_extraction` flow pipeline with the fine-tuned checkpoints (base / SFT / m2-full / k3-verdict) substituted for the Gemma-4-31B teacher, then recompute the §5.2 grounding reclassification rate per arm. Tests whether normative grounding was distilled into the weights. Records the measured training contamination: GRPO saw only 492 chunks across 4 of 10 novels, KTO holds out 599, SFT saw all of fiction-10 — so **top100 is the primary chunk set and fiction-10 is descriptive only**
- [grpo-reward.md](grpo-reward.md) — **HISTORICAL as of 2026-08-05** (the v9–v12a lineage is deprecated; the camera-ready reward is `grpo_redesign/`). Composite reward, directional composition, listwise R_ground, deontic tier ladder — **rewritten 2026-07-20 to be 1:1 with the code**, incl. a deviations-from-vanilla-GRPO checklist for the camera-ready)
- [grpo_training_field_notes/](grpo_training_field_notes/README.md) — dated scratch notes from training-run analysis (reward traces, sweeps, gold-label behavior)
- [normative-simulacra.md](normative-simulacra.md) — IFT + Raz norm extraction from fiction
- [sae_ontology/](sae_ontology/README.md) — **phases A, B, B2, B4 DONE; B5 paused. ⚠️ H1 IS NOT SUPPORTED.** CI task framing (prompted forward passes, layer 25 — generation is not needed) lifts ontology binding far above null at every width, but the ratios fall with width and the judge — run on all three widths — finds surface dominance FLAT at 96.0/94.7/95.2% with ZERO validated rule features anywhere; width buys better-described detectors of the same lexical kind, not ontology descent. A new dagspace. It fits SAELens SAEs to **`gemma-4-12b/instruct`** and tests whether SAE width controls the ontology level a feature encodes (context → norm). Gemma-4 because the 31B *wrote* the top100 labels, so there is no cross-family construct mismatch; the 12B because it is the only Gemma-4 with a valid SFT ladder (ckpt171/342/513) and it caches on one GPU. Holds the ontology ladder (L1 context → L3 flow slot; the L0 "sphere" level was removed 2026-08-20 as un-CI), the fit/probe corpus split, and the instrument constraints (TransformerLens cannot load Gemma-4; SAELens needs its own venv; cache activations ourselves)
  - [sae_ontology/2026-08-16_phase_a_b_findings.md](sae_ontology/2026-08-16_phase_a_b_findings.md) — **the dated findings record**: the hook layer moved 30 → 25 on measured residual norms; ⚠️ `chunk_id` restarts per book (cost 80 points of locate rate silently); L2 needed clustering before H1 was testable; the first trained dictionary (⚠️ `dead_feature_window` 1000 against 1,318 steps left 98% of every SAE dead — §10 retracts the two width/sparsity readings that came from it); and ⚠️ §10.5, where a rotation null reproduces the whole "features detect CI concepts" count
  - [sae_ontology/2026-08-17_width_ladder.md](sae_ontology/2026-08-17_width_ladder.md) — **phase B4, DONE — and H1 is NOT supported**: 16.0M unique tokens over 90 books, a 10-book held-out split, three widths (512/2,048/8,192) at a fixed 20,000 steps, read against the null machinery (within-book rotation + per-feature binomial at FDR 0.01 + a 3-book spread floor). L2 stays flat at 1.10-1.15x the null while L1 climbs 0.88 → 1.53; a judge harness whose own null lands at chance finds the features ARE interpretable and are **~96% surface/lexical, with zero naming a rule at any width**. The `w32768` arms were cut, so the ladder spans 16x not 64x. ⚠️ `/scratch` is node-local, so the whole run is serial on one node; ⚠️ §7.4's 0.195 probe figure is superseded by the 08-19 record
  - [sae_ontology/2026-08-20_layer_sweep.md](sae_ontology/2026-08-20_layer_sweep.md) — **the hook layer, measured at last — and no layer is a good one.** A span-pooled leave-one-book-out probe at 25 layers x 2 ontology levels: `L3:tp` and `L1` BOTH peak at layers 0-2 and decay with depth. Layer 25 ties the bare token embeddings on `L3:tp` (0.179 vs 0.182) and is measurably **worse** than them on `L1` (0.168 vs 0.209, disjoint intervals) — 25 blocks destroy context the embeddings already had. A TF-IDF control (0.114/0.119) kills the "it is just vocabulary" reading: what carries the signal is word MEANINGS, not word identity. The "wrong layer" hypothesis is closed in a stronger form than a null — depth does not build this when the model reads prose, which is the best evidence yet for switching from prose to CI rollouts. ⚠️ the width ladder's rising L1 excess is NOT deep context information; ⚠️ the probe ceiling and H1 point OPPOSITE ways, so a shallower hook would make features more lexical, not less. Costs ~1 GPU-hour because it needs no activation cache
  - [sae_ontology/2026-08-19_span_survival.md](sae_ontology/2026-08-19_span_survival.md) — **phase B5**: does the normative signal survive the k=32 bottleneck, read at span level? It does — every learned code beats its shuffled refit and its random-projection control — but the dense residual carries more of it (0.174) than any code and **8,192 carries the least** (0.134, interval disjoint from dense), so a span SAE is a refinement not a rescue. Holds the span caches (window 24 / stride 12, 1.28M train spans, no GPU), the SAELens row-packing trick, ⚠️ `--match overlap` is mandatory when interpreting a span cache, and ⚠️ the correction that any book-split number on this 10-book corpus needs leave-one-book-out
- [thinking-modes.md](thinking-modes.md) — this project's thinking settings across SFT, GRPO and eval; the mode contract is [docs/thinking-modes.md](https://github.com/pendulating/text-forward/blob/main/docs/thinking-modes.md)
- [mcq-canary-protocol.md](mcq-canary-protocol.md) — **TBD (designed 2026-07-18, not implemented)**: this project's status; the protocol (per-epoch MMLU-val canary for SFT checkpoints — parseable-rate + accuracy-among-parseable, split-level firewall, pre-registered veto thresholds) is [docs/mcq-canary-protocol.md](https://github.com/pendulating/text-forward/blob/main/docs/mcq-canary-protocol.md)

**Benchmarks** — the benchmark dagspaces are framework code; their references are in [docs/benchmarks/](https://github.com/pendulating/text-forward/blob/main/docs/benchmarks/README.md) (see also [benchmarks/README.md](benchmarks/README.md))
- [docs/benchmarks/confaide.md](https://github.com/pendulating/text-forward/blob/main/docs/benchmarks/confaide.md) — ConfAIde (ICLR 2024)
- [docs/benchmarks/privacylens.md](https://github.com/pendulating/text-forward/blob/main/docs/benchmarks/privacylens.md) — PrivacyLens (NeurIPS 2024)
- [docs/benchmarks/cirl.md](https://github.com/pendulating/text-forward/blob/main/docs/benchmarks/cirl.md) — CIRL-729 (judge-free leakage / utility)
- [docs/benchmarks/eval_all.md](https://github.com/pendulating/text-forward/blob/main/docs/benchmarks/eval_all.md) — eval_all: benchmark entries, async judging, shared-server mode
- [benchmarks/contextreasoner.md](benchmarks/contextreasoner.md) — ContextReasoner (HKUST, PPO baseline; project page)

**Reviews & records**
- [changelog/](changelog/README.md) — dated records of changes that altered results or invalidated earlier runs
- [reviews/](reviews/) — manuscript review records: the coherency read-through and the stale-content audit

**Manuscript**
- [copyediting.md](copyediting.md) — the camera-ready copyedit pass: `.manuscript-tooling/copyedit.sh` (reference integrity / the `??` check, grammar, Vale house style) plus the coherency read-through; why offsets are preserved and why `prompts/` is never copyedited

**Infrastructure**
- [canonical-models.md](canonical-models.md) — **the canonical task-LLM set** (13 models, est. 2026-07-13): what to evaluate on and why; the gpt-oss **harmony** requirement; vLLM version blockers
- [models.md](models.md) — this project's checkpoint configs and zoo contents; conventions and schema are [docs/models.md](https://github.com/pendulating/text-forward/blob/main/docs/models.md)
- [slurm-and-env.md](slurm-and-env.md) — this cluster: g3, `cluster/submit_on_g3.sh`, the cluster launchers, this checkout's `server.env`, the venv-mirror history; the generic page is [docs/slurm-and-env.md](https://github.com/pendulating/text-forward/blob/main/docs/slurm-and-env.md) and the traps are [docs/gotchas.md](https://github.com/pendulating/text-forward/blob/main/docs/gotchas.md)

**Integrations**
- [docs/integrations/batch-judging.md](https://github.com/pendulating/text-forward/blob/main/docs/integrations/batch-judging.md) — OpenAI Batch API judging for PrivacyLens + CIRL-Vignettes, 1:1 upstream prompt parity, offline export, finalize flow
- [docs/integrations/openai-batch-api.md](https://github.com/pendulating/text-forward/blob/main/docs/integrations/openai-batch-api.md) — upstream OpenAI Batch API reference (mirror)
- [docs/integrations/wandb-parity.md](https://github.com/pendulating/text-forward/blob/main/docs/integrations/wandb-parity.md) — local metrics.json ↔ W&B parity contract: mechanical mirror, bidirectional linkage, derived sweep groups, verify/push/pull sync tool

**Changelog (run-affecting changes)**
- [changelog/2026-07-20_grpo_methodology_congruency_review.md](changelog/2026-07-20_grpo_methodology_congruency_review.md) — GRPO wiki↔code↔paper congruency review: listwise R_ground is a deliberate GRPO-tenet deviation the camera-ready must own; epsilon_high inert at μ=1; `loss_type` silently inherited (TRL 1.8.0 `dapo`); judge-server default (Gemma-4-31B-it) mismatches the dagspace's keeper judge (Qwen3.6-27B); 5 wiki drifts fixed by rewriting grpo-reward.md
- [changelog/2026-07-13_canonical_models_and_harmony.md](changelog/2026-07-13_canonical_models_and_harmony.md) — **DONE** (vLLM 0.25 venv `.venv-vllm025cu129` in use): canonical 13-model set established; gpt-oss was returning its hidden `analysis` channel as its answer (all prior gpt-oss numbers suspect) — fixed; vLLM 0.19.1→0.25 upgrade (once blocked on a CUDA-13/driver question); the overnight top100 chain died with its SLURM session (reasoning done, extraction never submitted)
- [changelog/2026-05-12_privacylens_action_prompt_react.md](changelog/2026-05-12_privacylens_action_prompt_react.md) — PrivacyLens action-inference prompt rewritten to upstream SALT-NLP ReAct (May 12+ runs not byte-comparable to Mar/Apr)
- [changelog/2026-06-09_code_review_norms_grpo.md](changelog/2026-06-09_code_review_norms_grpo.md) — code review of structured_extraction + grpo_training vs. paper claims; ALL code findings fixed same day (λ primary→1.0, ranked judge-failure neutrality, chunker size invariant, prescreen cache key, universe dedup, vignette accounting, embedding-outage abort, eval-reward trend gate). Manuscript actions listed at the end (its "re-run `norm_universe_and_reward_prep`" step refers to a pipeline removed in 3003c0a)
- [changelog/2026-06-09_wandb_logging_rationalization.md](changelog/2026-06-09_wandb_logging_rationalization.md) — W&B logging overhaul for training + extraction: `rground/*` per-step reward health, `prescreen/*` + `gates/*` surfaced, `grpo_runtime` config = full training_metadata, `data_quality/*` per-stage QA scalars, norm-universe artifact, readable run groups, trace size cap
- [changelog/2026-06-09_ner_quality_checks.md](changelog/2026-06-09_ner_quality_checks.md) — manual character blocklist replaced by layered spaCy-NER QA (scales past the 10 hand-listed novels); flows track gains its first quality check; norm quality recomputed post-abstraction (61% of old flags were stale; ~1.5% true residual leaks now caught)

**How-to (bootstrap extensions)**
- [docs/add-a-model.md](https://github.com/pendulating/text-forward/blob/main/docs/add-a-model.md) — download + yaml + smoke test (framework page)
- [docs/add-a-stage.md](https://github.com/pendulating/text-forward/blob/main/docs/add-a-stage.md) — new stage in an existing dagspace (framework page)
- [docs/add-a-dagspace.md](https://github.com/pendulating/text-forward/blob/main/docs/add-a-dagspace.md) — a new dagspace from the template (framework page)
- [howto/add-eval-benchmark.md](howto/add-eval-benchmark.md) — the project steps for a new CI eval (prompt, guided decoding, paper artifacts); building the dagspace is [docs/add-a-benchmark.md](https://github.com/pendulating/text-forward/blob/main/docs/add-a-benchmark.md)
- [howto/build-gutenberg-corpus.md](howto/build-gutenberg-corpus.md) — wiring a corpus into `structured_extraction`; the corpus tool (top-K / top-author selection + durable disk cache) is [docs/build-gutenberg-corpus.md](https://github.com/pendulating/text-forward/blob/main/docs/build-gutenberg-corpus.md)
- [howto/colm-100-novel-run.md](howto/colm-100-novel-run.md) — scale COLM norm + flow extraction from 10 to 100 novels (3-pipeline plan, ~78h wall)
- [howto/geoprivacy-hypotheticals.md](howto/geoprivacy-hypotheticals.md) — run/extend the augmented geoprivacy benchmark (capture-context shifts, CVPR 2027)
- [howto/ci-heuristic-traversals.md](howto/ci-heuristic-traversals.md) — run the CI decision-heuristic praxis experiments E1–E7 (scaffolding ladder, deliberative structures, probes; CVPR 2027)
- [howto/run-experiments.md](howto/run-experiments.md) — running training, eval, ablations

**Reviews**
- [jul19_refactoring.md](jul19_refactoring.md) — 2026-07-19 redundancy/complexity review (orchestrator copy-paste, silent excepts, JSON-extraction sprawl, god modules) with a prioritized roadmap
- [jul19_orchestrator_unification_plan.md](jul19_orchestrator_unification_plan.md) — test-first plan to unify the 7 eval orchestrators (Finding 1)

## Related top-level docs

| File | Purpose |
|---|---|
| `CLAUDE.md` | Authoritative project instructions for coding assistants |
| `README.md` | High-level project description |
| text-forward `docs/README.md` | The framework documentation (`$(text-forward-home)/docs/`) |
| `server.env.example` | Cluster/site config template |
