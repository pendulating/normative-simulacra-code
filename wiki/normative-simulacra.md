# Normative Simulacra

Structured representations extracted from fiction, serving dual roles:
1. **Training signal** for GRPO's `R_ground` reward (per-book normative universe).
2. **Standalone scholarly artifact** — a machine-readable model of each text's normative landscape.

## Two structured types

### CI information flow tuple (IFT)
Following Benthall et al. 2024: $(s, r, u, a, t)$
- `s` — sender
- `r` — recipient
- `u` — subject (information subject / data subject)
- `a` — attribute (information type)
- `t` — transmission principle

Annotated with: societal context, appropriateness (`appropriate` / `inappropriate` / `ambiguous`), invoked norms, extraction confidence.

### Raz norm
Following Raz 1999 (**prescriptive** interpretation of norms per Nissenbaum 2020): $(d, s, a, c)$
- `d` — deontic element (the prescriptive "ought")
- `s` — norm subject
- `a` — norm act
- `c` — condition of application

Annotated with: normative force (`obligatory` / `prohibited` / `permitted` / `recommended` / `discouraged`), societal context, informational-vs-conduct flag.

> CI uses the **prescriptive** interpretation; NormBank et al. use the descriptive (observed regularity) interpretation.

## Extraction pipeline (two-stage CoT)

Chunking: 6000-char chunks, 1000-char overlap, processed sequentially.

1. **Reasoning** (`prompt:norm-reasoning-fiction`) — identify normative content in the chunk; free-form reasoning.
2. **Structured extraction** (`prompt:norm-extraction-fiction`) — formalize reasoning into typed tuples via guided decoding.

Role abstraction (`pipeline=role_abstraction_standalone`, removed 2026-12-20 with the lfpw stages; at tag `colm-extraction-2026`) replaced character names with social roles (the *role* matters more than the *person* for CI reasoning). The COLM corpus **skipped it** (decision 2026-07-17): the Gemma-4 extractor already emits name-free functional-role subjects, and the extraction-stage `norm_quality_passed` gate catches name leakage. Downstream stages read the extraction output `structured_norms.parquet` directly. See [grpo_redesign/data.md](grpo_redesign/data.md).

**The norm/flow distinction** is a critical design constraint:
- Norm track → what society *expects* (the "ought")
- Flow track → how information *moves* (descriptive exchange)

This distinction is verifiable and becomes a reward signal during GRPO.

### Robustness / fallback notes

- **`has_information_exchange` fallback is a dead path in practice**: the field is required by the guided-decoding schema (`CIReasoningList`), so the `len(flows) > 0` inference in `ci_reasoning.py` only fires if `extract_json` hand-repairs a malformed output that dropped the field — a narrow edge case, not a routine silent fallback (verified 2026-06-09 review, S11).
- **Conservative row-expansion defaults**: the flow-expansion step applies empty-string defaults on malformed flow entries so the pipeline doesn't crash mid-run. Schema validity is enforced upstream by guided decoding, but check parse traces if numbers look off.
- **Extraction receives a per-flow snippet**, not the full chunk, with fallback to `article_text` if the snippet is absent. Reasoning sees the whole chunk; extraction sees the snippet the reasoning pointed to. Affects context-dependent flows that need wider lookaround.

## Schemas

- `research/dagspaces/structured_extraction/ci_schema.py` — the Pydantic models used for guided decoding: CI reasoning (`CIReasoningList`), IFT extraction (`CIExtractionResult`), Raz norms (`RazNormTuple`), role abstraction

The IG 2.0 `schema.py` and the unused `schema_builders.py` were removed in 194ef6f.

## Normative universe

For each source text $b$: aggregate abstracted norms into $\mathcal{N}_b$, embed with sentence-transformers, and cache embeddings to disk.

Built in `research/reward/norm_universe.py` (runner: `research/reward/runners/norm_universe.py`). Output:
- `outputs/norm_universe/norm_universes.json` — per-book norm lists + metadata
- `outputs/norm_universe/embeddings/*.npy` — per-book embeddings

At GRPO time, each extracted flow retrieves top-k norms from $\hat{\mathcal{N}}_b$ via cosine similarity, and the judge scores against those.

## Extraction model

Default: **Qwen2.5-72B-Instruct-AWQ** on 2 GPUs with guided decoding for schema validity. Config: `dagspaces/common/conf/model/qwen2.5-72b/awq.yaml`.

Judge model for `R_ground`: keeper-era (v9–v12a paper runs) used **Qwen3.6-27B** (TP=2; served by `scripts/servers/judge_server.sub` or `scripts/servers/launch_auxiliary_servers.sh`; configurable via `JUDGE_MODEL` env var). **Canonical judge going forward (revised 2026-07-23): Gemma-4-31B-it (`gemma-4-31b/instruct`)** — the gold-label teacher/judge family for all m-series / camera-ready work per [canonical-models.md](canonical-models.md); do not reuse the Qwen3.6-27B judge for new runs.
