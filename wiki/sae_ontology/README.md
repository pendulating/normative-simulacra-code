# `sae_ontology` — SAE width vs. normative ontology level

**Status: PHASES A, B, B2, B4 DONE; B5 PAUSED. The prompted ladder is DONE
(2026-08-21).** Task framing lifts ontology binding far above the null at every
width, but **H1 stays unsupported** and the judge still finds ~96% surface
features with no validated rule. See the 08-21 and 08-20 records. Stages 1-3 exist
and run on real data; stages 4-9 are still design, and the SAE fitting and
interpretation live in `scripts/sae_ontology/` until they are wired in. See §12
for what is built.
**Primary subject: `gemma-4-12b/instruct`** (author decision, 2026-08-16 — see §1).

> ⚠️ **H1 IS NOT SUPPORTED at 512 / 2,048 / 8,192.** Width does not walk features
> down the ontology. L2 (norm) stays flat at 1.10-1.15x the null at every width
> while L1 (context) climbs 0.88 -> 1.48 -> 1.53, and a judge harness validated
> against its own null finds **~96% of features are surface/lexical and zero name
> a rule at any width**. The signal IS present at layer 25, linearly, at span
> level, and weakly. Everything below is the design that got there; the results
> are in the 08-17 and 08-19 records.

Dated records, newest first:

- [2026-08-21_prompted_ladder.md](2026-08-21_prompted_ladder.md) — **the ladder
  refit on PROMPTED activations. Two things are true at once.** Ontology binding
  leaves the null at EVERY level and width — L2 (the H1 column) goes from a flat
  1.10-1.15x on prose to **2.29 / 1.67 / 1.46x** — and the nulls barely moved, so
  it is not a power artefact. ⚠️ But **H1 is still NOT supported**: the ratios
  fall MONOTONICALLY with width and L1 > L2 > L3 at every width, the same
  ordering prose gave. ⚠️ And the judge, run on ALL THREE widths, says the
  features have not changed kind — surface dominance is **FLAT at 96.0 / 94.7 /
  95.2%** (prose 96.7%) and **ZERO `rule` features validate at any width**, so
  §3's L2/L1 creep has no mechanism and is noise. Width buys legibility
  (detect accuracy 0.702 → 0.727 → 0.743), not abstraction.
  A lexical detector binds to a label because scenes sharing a label share
  vocabulary. ⚠️ `judge_features.py` had a silent-failure defect (fixed): a
  wrong `--judge-model` 404'd every request and it reported `n_features: 0` and
  exited 0 — which reads exactly like "no rule features".
- [2026-08-20_rollout_turn.md](2026-08-20_rollout_turn.md) — **the corpus was the
  problem, and the fix is TASK FRAMING, not generation (MEASURED 08-21).** Under
  the CI instruction the probe RISES with depth (`prompt` +0.075 layer 0→25,
  reaching 0.227 at 25); on raw prose it is FLAT (+0.006). ⚠️ A generated
  rollout is **statistically indistinguishable from a prompted forward pass at
  layers 21 and 25** (paired, +0.003 / +0.007 ns) — so **fit the SAE on prompted
  forwards, not rollouts**: same signal, no generation, and it scales to the
  full fit corpus. ⚠️ this partly REHABILITATES layer 25 — the layer sweep's "no
  layer is good" is conditional on raw prose. ⚠️ the rollout's shallow-layer
  edge is completion vocabulary (significant at layer 0). The original
  ROLLOUTS framing: Prose is the wrong activation
  distribution: an SAE spends its slots on what dominates the variance, and
  reading a novel never requires representing a norm. ⚠️ the fix is NOT to
  autoencode the ontology strings (circular, and ~10^5 tokens) — the flow tuples
  go in as the INPUT TO A DECISION, with the evaluated field withheld from the
  prompt. ⚠️ a rollout number must NOT be compared against the span-level 0.174:
  a chunk carries 3.4 distinct principles, so the matched prose control is
  mandatory. Instrument built; **no result yet**.
- [2026-08-20_layer_sweep.md](2026-08-20_layer_sweep.md) — **the hook layer,
  measured: no layer is a good one.** Two levels x 25 layers. `L3:tp` and `L1`
  BOTH peak at layers 0-2 and decay with depth; layer 25 ties the bare token
  embeddings on `L3:tp` (0.179 vs 0.182) and is **worse** than them on `L1`
  (0.168 vs 0.209, disjoint intervals). A TF-IDF control kills the "it is just
  vocabulary" reading (0.114/0.119), so what carries it is word MEANINGS, not
  word identity. ⚠️ the ladder's rising L1 excess is NOT deep context
  information; ⚠️ the probe ceiling and H1 point opposite ways — do NOT refit the
  ladder at layer 1.
- [2026-08-19_span_survival.md](2026-08-19_span_survival.md) — phase B5. Does the
  normative signal survive the k=32 bottleneck? It does, but the dense residual
  carries more of it than any code and 8,192 carries the least. ⚠️ corrects the
  span-probe number in the 08-17 record. Span caches built; span SAEs not trained.
- [2026-08-17_width_ladder.md](2026-08-17_width_ladder.md) — phase B4, the first
  real test of H1 and the answer to it, plus ⚠️ the null machinery every count is
  now read against.
- [2026-08-16_phase_a_b_findings.md](2026-08-16_phase_a_b_findings.md) — the
  build, the first trained dictionary, and two retractions.

A new dagspace. It fits sparse autoencoders (SAEs) with [SAELens](https://github.com/decoderesearch/SAELens)
to Gemma-4 checkpoints. It then tests one question:

> **Does SAE width control the ontology level that a feature encodes?**
> **H1**: a narrow SAE gives features that match *contexts*. A wide SAE gives
> features that match *individual norms*.

The user term "hyperdimension" is `d_sae` in SAELens, and "width" in this page.
The three words mean the same thing.

This is post-camera-ready work. It does not change any COLM 2026 number.

---

## 1. The subject, and the arm set

### 1.1 Why this project can ask the question at all

Feature splitting is a known SAE effect (Bricken et al. 2023). Matryoshka SAEs
(Bussmann et al. 2025) were built for hierarchical concepts. The usual problem
is that nobody has a ground-truth hierarchy to score the features against. The
scorer is an LLM, and the "levels" are a judgment call.

This project **already holds a labelled hierarchy**. The `structured_extraction`
extractions give, per text chunk:

| Source column | What it names |
|---|---|
| `raz_context`, `ci_context` | the societal context of a norm or a flow |
| `raz_prescriptive_element` + `raz_norm_subject` + `raz_norm_act` + `raz_condition_of_application` | one Raz norm |
| `raz_normative_force` | the deontic force of that norm |
| `ci_information_type`, `ci_transmission_principle`, `ci_sender`, `ci_recipient` | the slots of one CI flow |

So the ontology is measured, not assumed.

### 1.2 Why Gemma-4, and why the 12B

The family choice is about the labels. **Gemma-4-31B-it generated the top100
norms and flows corpus** (`project_gemma_stack_migration`, 2026-07-16). So the
labels come from inside this family, and the vocabulary they use is this
family's vocabulary. That removes the cross-model construct mismatch that cost
this project once already: `project_gold_validity_defect` found kappa 0.05
between the R-DIRECT gold and the teacher, and the cause was a different
construct, not noise.

The size choice is about arms and cost. **The 12B is the right primary subject
for three reasons:**

1. **It has a real training ladder.** `gemma-4-12b` carries SFT adapters at
   three checkpoints — 171, 342 and 513 — all from the same
   `2026-07-19_sft_canonical_gemma4_repair_oom/12-49-41/1` run. The 31B has no
   fine-tuned arms at all. So the 12B can ask "does normative-simulacra training
   move the feature ontology, and when during training?" The 31B cannot ask it.
2. **It fits on one GPU.** 23.9 GB of weights, so activation caching needs one
   A6000, not two. The residual is 3840 wide instead of 5376, so every cached
   token costs 29% less disk.
3. **The ladder is the expensive part.** Five widths × two seeds × several arms.
   Halving the per-arm cost is what makes the full design affordable.

**The honest cost of the size choice.** The 12B did **not** write the labels —
the 31B did. So the argument weakens from "the labels are the subject's own
judgments" to "the labels come from the subject's family". That is still much
stronger than a cross-family comparison, but it is not the same claim.
**A3 below restores it**: the 31B runs as a confirmation arm, so the strong
version of the claim is still testable, just not on the critical path.

### 1.3 The arm set

| Arm | Config | Role |
|---|---|---|
| **A1** | `gemma-4-12b/instruct` | **Primary.** The width ladder runs here. |
| **A2** | `gemma-4-12b/sft-canonical-ckpt{171,342,513}` | Paired with A1. Does training move the level distribution, and when? |
| **A3** | `gemma-4-31b/instruct` | **Confirmation.** The actual labeller. Does the effect hold on the model that wrote the ontology? |
| **A4** | `qwen3.5-9b/instruct` | **Cross-family control.** Is the effect a Gemma habit? |

A1 alone answers H1. A2 is the training question and is cheap, because it reuses
A1's ontology and probe pipeline. A3 and A4 are the two controls that decide how
far the claim generalises — A3 upward within the family, A4 sideways across
families.

> ⚠️ **Never use the bare `gemma-4-12b/sft-canonical.yaml`.** It points at the
> **2026-07-15** run, which is before the 2026-07-18 template fix, so it carries
> the Gemma-3-template defect in `project_gemma4_sft_template_bug` and is
> invalid. Only the `ckpt171` / `ckpt342` / `ckpt513` variants are safe — they
> all come from the 2026-07-19 repair run. Probe P6 confirms this before the
> first fit.

**Do not use `gemma-4-e2b` or `gemma-4-e4b` as SAE subjects.** Their configs
carry `hidden_size_per_layer_input: 256` and `num_kv_shared_layers` of 18–20.
They are nested / per-layer-embedding models. "The residual stream" is not one
clean object in them, and an SAE fitted to it is hard to interpret. They stay
evaluation subjects.

---

## 2. The ontology ladder

H1 needs an ordered set of levels. The raw columns do not give one, because the
context fields are free text. Measured on the **top100 gemma-4** extractions:

| Field | Rows | Unique values |
|---|---|---|
| `raz_context` (norms) | 53,494 | **3,813** |
| `ci_context` (flows) | 90,091 | **14,704** |

`ci_context` has far more unique strings than there are norms. The strings also
collide by case and by separator: `social etiquette`, `Social etiquette`,
`family/social etiquette`, `family / social etiquette`.

**Without canonicalisation, H1 is not testable.** The "context" level would be
finer than the "norm" level, and the predicted direction would have no meaning.
So the dagspace builds the ladder first, as stage 2:

| Level | Name | Unit | Target size |
|---|---|---|---|
| **L1** | context | a cluster of canonical context strings | ~40–340 |
| **L2** | norm type | a cluster of Raz norms (subject + act + condition + force) | ~3,000–8,000 |
| **L3** | flow slot | one `information_type`, one `transmission_principle`, or one role pair | ~10,000+ |

⚠️ **There is no level above L1.** An earlier build carried an **L0 "sphere"**
level — a hand-fixed list of ~12 spheres of life (health, family, courtship,
law, …) that L1 atoms were mapped up into. It was **REMOVED 2026-08-20**.
Contextual integrity defines no stratum coarser than the context, so the sphere
level was an invention of this dagspace, and it made the ladder look more
principled than the theory is. **L1 is the root**, and its `parent_id` is empty.
Nothing measured depended on L0; the dated records below still print its rows,
which is why they carry a banner.

The L1 size is measured, not guessed. **Probe P5 ran on 2026-08-16**,
on top100. Split each context string on `/ , ; | &` and on the word `and`,
lowercase it, then count the atoms:

| Field | Unique | Atoms | Atoms for 80% of mentions | for 90% | for 95% |
|---|---|---|---|---|---|
| `raz_context` | 3,813 | 1,829 | **11** | 41 | 153 |
| `ci_context` | 14,704 | 5,794 | **64** | 336 | 1,123 |

The head is small and clean. The top norm atoms are `social propriety`,
`class`, `status`, `professional conduct`, `family`, `governance`, `gender`,
`courtship`, `economic conduct`, `religious observance`. The top flow atoms are
`social etiquette`, `family`, `legal`, `governance`, `courtship`, `military`,
`domestic`, `commerce`, `medical`, `workplace`.

So L1 is the atom set to 90% coverage, with the tail assigned by embedding
nearest-neighbour.
Lexical splitting does most of the work. Embedding clustering only cleans the
tail.

### ⚠️ L2 clustering is a prerequisite, not a phase-D nicety

The phase-B build measured mentions per label on a 10,000-row slice of top100:

| Level | Labels | Mentions per label |
|---|---|---|
| L1 | 110 | 90.8 |
| **L2** | **3,989** | **1.0** |
| L3 | 5,047 | 2.4 |

**L2 has one mention per label.** Keying a norm type by its exact
(subject, act, condition, force) tuple makes almost every norm its own label. A
label that appears once cannot be matched to an SAE feature — there is no
repeated firing pattern to match against, and the F1 in §6 is undefined in
practice.

So H1 **cannot be tested at L2** until norm types are clustered. That moves
embedding clustering off the phase-D list and onto the critical path: it is now
a gate for phase C, not a refinement after it. `ontology_build` prints this
table and flags any level below 2.0 mentions per label, so the problem cannot be
missed on a later run.

### Sparsity is a property of a label family, not of a level

Measuring L3 as one level hid something. Split by slot, on the full corpus:

| Family | Distinct labels | Mentions/label | Singletons |
|---|---|---|---|
| `L2` | 53,381 | 1.00 | 99.8% |
| `L3:attr` (information type) | 70,605 | 1.28 | ~94% |
| **`L3:tp`** (transmission principle) | **123** | **732.4** | **0%** |

`ci_transmission_principle` is a **fixed extraction vocabulary** — 123 values,
every one of them dense. Clustering it would destroy resolution for no gain.
`ci_information_type` is free text with obvious near-duplicates: *"social
reputation or character assessment"* (1,019 mentions) sits beside *"social
reputation and character assessment"* (814).

So the clustering stage measures each **family** and touches only the sparse
ones. Nothing is special-cased by name — a rule that keyed off the level would
have flattened `L3:tp` from 123 labels to 36,036 clusters and destroyed the one
clean sub-level in the ladder.

### Phase B2: the `ontology_cluster` stage

Reads `ontology_build`'s two outputs, merges the sparse families, writes the
same two files back plus a traceable `cluster_map.parquet`. Downstream stages
need no change.

Three decisions worth knowing:

**`k = ceil(n_mentions / target_mentions_per_label)`.** The knob means exactly
what it says. The phase-C gate is 5 mentions per label, so the target is 5.

**Clustering is global, never constrained inside the L1 parent.** Bucketing
norms by context first would make the ladder nested by construction, and the
stage-8 subsumption test would then be measuring its own assumption. Nesting has
to stay an *observed* property. Parents are re-derived afterwards by modal vote
over the spans, and the agreement rate is reported as the honest measure of how
nested the result actually is.

**Spherical k-means, not HDBSCAN.** `scripts/recluster_norms_qwen3emb.py` (removed
2026-11-10, last present at commit 0a4724e) used HDBSCAN, which is right for finding dense norm themes. It is wrong here for two
reasons: it leaves noise points unassigned, and every unassigned point stays a
singleton — the exact condition this stage exists to remove — and it gives no
way to target a mentions-per-label figure. K-means on unit-normalised
embeddings is cosine clustering with a directly chosen `k`.

**The quality number to watch is `mean_intra_cosine`** — the average cosine
between a member and its own cluster centroid. Near 1.0 means the merged labels
really were paraphrases. A low value means `k` was pushed too far and unrelated
norms were merged just to hit the density target, which would corrupt the level.
It is reported per family, not assumed.

**⚠️ `k = floor(n_mentions / target)`, not `ceil`.** The first version used
`ceil`, which guarantees `n / k <= target` — so the family lands just *under*
the gate. The smoke run caught it: 3,996 L2 mentions at target 5 gave k=800 and
**4.995** mentions per label, and the stage's own gate printed `LOW`. With
`floor`, k=799 and 5.001. The guard "refuse when k is not below the label count"
was removed with the fix, because under `floor` it is provably unreachable.

### Measured result (10,000-row slice of top100, one A5000, ~7 min)

| Family | Before | After | Verdict |
|---|---|---|---|
| L1 | 110 labels, 90.8/label | untouched | `skip_dense` |
| **L2** | 3,989 labels, **1.00**/label | **799 labels, 5.001/label** | clustered |
| **L3:attr** | 5,023 labels, 1.19/label | 1,198 labels | clustered |
| L3:tp | 24 labels, 249.7/label | untouched | `skip_small` |

Quality: L2 mean intra-cluster cosine **0.885** (median size 4, max 35, 138
singletons); L3:attr **0.879**. Parent modal agreement **81.2%**. 9,012 labels
merged.

The merges are real, not numerical. One L2 cluster of 35 members reads:

```
a chief mate  | enforce the captain's orders and maintain crew discipline …
a crew member | immediately obey the direct orders of the ship's captain …
a crew member | obey the captain's orders immediately and without question …
a crew member | obey the direct orders of the captain promptly and without …
```

That is one norm type the exact-tuple key had shattered into 35.

Note that `L3:tp` was protected here by the `skip_small` guard rather than by
`skip_dense`, because this slice holds only 24 of its 123 values. Both guards
reach the right answer, which is the point of having two.

**Running it by hand needs `LD_LIBRARY_PATH`.** `sentence-transformers` pulls
`torchcodec`, whose dlopen fails without the bundled FFmpeg 7.1 libs. Every
SLURM launcher sources `scripts/ops/activate_stage_venv.sh`, which sets it, so the
DAG path is fine. The stage now raises a message naming the fix rather than a
raw `OSError`.

L1 is healthy and is left alone. The `L1:other` tail (2.8% of L1 spans)
is still unassigned; reassigning it by embedding is deferred, and its cost is
measured rather than hidden.

`scripts/embed_norms_and_flows.py` and `scripts/recluster_norms_qwen3emb.py`
embedded and clustered these fields (removed 2026-11-10, last present at commit 0a4724e); the surviving embedding
script is `scripts/analysis/embed_camera_ready_norms_flows.py`.
Qwen stays the embedding family (`project_gemma_stack_migration`) even though
the subject is Gemma-4. The embedder is infrastructure, not a subject.

---

## 3. Two corpora, on purpose

SAE quality needs tokens. Label quality needs extraction. The two demands pull
apart, so the dagspace splits them.

| Corpus | File | Size | Role |
|---|---|---|---|
| **Fit corpus** | `gutenberg_cache/chunks_top1000_fiction_en.parquet` | 136,704 chunks ≈ **191M raw tokens**, **148M cacheable** | trains the SAEs. No labels needed. |
| **Probe corpus** | `chunks_top100_fiction_en.parquet` + the top100 gemma-4 extractions | 15,875 chunks ≈ **22M tokens**, 100 books, **53,494 norms + 90,091 flows** | scores the features. Labels needed. |

The probe corpus is rich: 143,585 labelled rows over 100 books. That is what
makes the per-feature F1 in §6 meaningful.

**The fit corpus ceiling is 148M, not 191M.** Measured with the real Gemma-4
tokenizer over a 1,500-chunk sample (2026-08-16): 1,394 tokens per chunk on
average, 3.98 characters per token, so 190.6M raw. But a chunk yields 2.11 whole
512-token windows and the remainder is dropped, so only **1,082 tokens per chunk
are cacheable — 77.6% of raw, or 147.9M**. A full single-layer cache of it would
be **1.11 TB**.

That 22.4% loss is the price of the "drop the partial window" rule (§5, stage
3). Packing chunks end to end would recover it, and `token_index` could still
carry a per-position `chunk_key`, so the label join would survive. It is not
worth doing while the ceiling is not binding — the budget below uses far less
than 148M.

### Contamination rule

**A1, A3 and A4 carry no weight contamination.** None of those three checkpoints
ever took a gradient step on this corpus. The 31B saw the chunks in context at
extraction time, which is not a weight update.

**A2 is the exception, and the rule still holds there.** That adapter trained on
fiction-10 derived SFT pairs (`project_sft_canonical_sweep`). So: **exclude the
10 fiction-10 books from the probe corpus for every A2 claim**, and for the
A1 vs. A2 comparison. Report fiction-10 separately and mark it descriptive. The
`book_title` column makes the split exact.

---

## 4. Instrument constraints, all verified against the code

These decide the architecture. Each was probed on 2026-08-16, not assumed.

### 4.1 Gemma-4 geometry

| Model | Arch class | `d_model` | Layers | `full_attention` at | head_dim | Weights |
|---|---|---|---|---|---|---|
| **gemma-4-12B-it** | `Gemma4UnifiedForConditionalGeneration` | **3840** | 48 | 5, 11, 17 … 47 | 256 | 23.9 GB, single file |
| Gemma-4-31B-it | `Gemma4ForConditionalGeneration` | 5376 | 60 | 5, 11, 17 … 59 | 256 | ~62 GB |

Both are VLM-shaped wrappers. Both interleave `sliding_attention` with
`full_attention` every 6 layers.

**The 12B module path is confirmed**, read straight from the safetensors header
(677 tensors, all under `model.`):

```
model.language_model.layers.<i>.*      664 tensors   <- hook here
model.language_model.embed_tokens
model.vision_embedder.*                  9 tensors
model.embed_vision.*, model.embed_audio.*
```

Layer-0 shapes confirm `d_model` 3840 and `intermediate_size` 15360. So the hook
target is `model.language_model.layers[i]`, and `AutoModelForCausalLM` returns
the full multimodal wrapper — a vision tower and an audio projection come along
for the ride. They cost memory and nothing else, because a text-only forward
never touches them.

**P1 confirmed the runtime structure** (2026-08-16, CPU load, 16 s):
`AutoModelForCausalLM` returns `Gemma4UnifiedForConditionalGeneration`; its
children are `model` and `lm_head`; `model`'s children are `language_model`,
`embed_vision` and `embed_audio`. So:

- the hook path is `model.language_model.layers.<i>` → `Gemma4UnifiedTextDecoderLayer`
- the **text tower** is `model.language_model`, and calling it directly skips
  the LM head

All 48 blocks emit `(batch, seq, 3840)`, and a `sliding_attention` block hooks
exactly like a `full_attention` one.

**Truncate the model at the deepest hooked block.** Nothing above the hook can
change what we cache. At layer 25 of 48 that removes ~48% of the decoder, and
calling the text tower also skips the **1.0B-parameter** LM head (Gemma-4's
vocabulary is 262,144 wide). Verified exact on the real 12B: hooking layer 25
with 48 blocks and with 26 gave **bitwise identical** activations, max absolute
difference 0.0. This is what lets the 12B cache on a 24 GB card instead of
needing a 48 GB one.

### 4.2 TransformerLens cannot load these

TransformerLens has no Gemma-4 architecture, and none for the `…Unified` variant
either. The `HookedTransformer` path in SAELens is therefore closed to us.

Confirmed against the installed `transformer_lens 3.7.2` registry
(`get_official_model_name` error, 2026-08-16): it carries `google/gemma-2-*`,
`google/gemma-3-*` and `google/medgemma-*`, and **no gemma-4 at any size**. It
also has no Qwen3.5 — the newest Qwen entries are `Qwen/Qwen3-*`. So this closes
the TransformerLens path for the A4 control as well as for every Gemma arm.

### 4.2b ⚠️ The SAELens LLM runner is model-coupled

`LanguageModelSAETrainingRunner.__init__` calls `load_model()`
**unconditionally** — `use_cached_activations=True` does not skip it
(`llm_sae_training_runner.py:138`). It then builds an `LLMSaeEvaluator` that
holds the model. Separately, `ActivationsStore.from_config` raises when
`dataset_path` is empty, even though a cache makes the dataset unnecessary.

So "cache the activations ourselves and hand SAELens a cache" needs two
overrides, both of which the constructor supports:

```python
LanguageModelSAETrainingRunner(
    cfg,                       # use_cached_activations=True, cached_activations_path=...
    override_model=StubLM(),   # a HookedRootModule that raises if it is ever called
    override_dataset=stub_ds,  # one row, only to satisfy the dataset_path check
)
```

with `exclude_special_tokens=False` (otherwise the store wants a tokenizer off
the model) and `n_eval_batches=0` (otherwise the evaluator runs the model).

Verified end to end on 2026-08-16: SAELens trained a `BatchTopKTrainingSAE`
(`d_in` 3840, `d_sae` 15,360, exactly 32 active features per token) from a cache
this dagspace wrote, **with no model loaded at all** — the stub's `forward`
raises, and it never fired. Stage 4 must build these overrides; that is the
adapter phase C needs.

### 4.3 The SAELens HuggingFace path exists, but is not enough

`sae_lens/load_model.py` accepts `model_class_name` of `HookedTransformer`,
`HookedMamba`, or `AutoModelForCausalLM`. Anything else raises. The third one
wraps a HF model in `HookedProxyLM`.

The auto-mapping does resolve, in the pinned transformers 5.13.1:

```
gemma4_unified  causal_lm = Gemma4UnifiedForConditionalGeneration
gemma4          causal_lm = Gemma4ForConditionalGeneration
```

So `AutoModelForCausalLM` loads both. It is a real fallback. It is not the
primary path, for three reasons:

1. It returns the VLM wrapper, so hook names must be
   `model.language_model.layers.<i>` (§4.1), not the TransformerLens style.
2. `HookedProxyLM` re-runs the model for every fit. The width ladder is 5 fits
   per arm. Caching once and fitting 5 times is ~5× cheaper.
3. We need chat-template formatting, `<think>`-block handling, and a
   token→character-span table to attach labels. SAELens gives none of these.

**Decision: cache the activations ourselves, then hand SAELens a cache.**
Keep the `AutoModelForCausalLM` path as a validation check, not as the pipeline.

### 4.4 The cache format is ours to write

`sae_lens/cache_activations_runner.py` writes a HuggingFace `datasets` Arrow
directory. Columns are `{hook_name: (context_size, d_in)}` plus
`token_ids: (context_size,)`. Training reads it with
`use_cached_activations=True` and `cached_activations_path=<dir>`.

That format is easy to write with `Dataset.from_dict(...).save_to_disk(...)`.
Stage 3 writes it directly. The version coupling is one function and one test.

### 4.5 A1, A3 and A4 need no merge. A2 does.

`gemma-4-12b/instruct`, `gemma-4-31b/instruct` and `qwen3.5-9b/instruct` are
dense checkpoints, so stage 1 passes them through. The A2 configs set
`model_source` to the stock 12B and `lora_path` to the adapter, so stage 1
merges each of the three checkpoints. `scripts/models/merge_lora.py` already exists.

Note that `gemma-4-12b` is absent from the vLLM 0.19.1 registry
([canonical-models.md](../canonical-models.md)). That does not bite here —
stage 3 uses HF transformers, not vLLM — but any step that does touch vLLM must
run from `.venv-vllm025cu129`.

### 4.6 SAELens needs its own venv

SAELens 6.49.1 requires `transformer-lens >= 2.16.1` and pins
`transformers >= 4.38, < 6.0`. The canonical venv holds vLLM 0.25.0+cu129 and
torch 2.11.0+cu129, and `project_uv_nfs_and_prune_hazard` records that
`uv add` / `uv sync` prune it.

**Do not install SAELens into `.venv-vllm025cu129`.** Build
`.venv-sae-cu129` beside it, with `uv pip install` only.

**The build recipe** (run 2026-08-16; `TEXT_FORWARD_SAE_VENV` in `server.env`):

```bash
export UV_CACHE_DIR=/scratch/$USER/uv-cache
uv venv /share/ju/matt/normative-simulacra/.venv-sae-cu129 --python 3.12
# torch FIRST, so sae-lens cannot drag in a cu13 build the r570 driver refuses
uv pip install --python .venv-sae-cu129/bin/python "torch==2.11.0" \
    --extra-index-url https://download.pytorch.org/whl/cu129 \
    --index-strategy unsafe-best-match
uv pip install --python .venv-sae-cu129/bin/python sae-lens \
    --extra-index-url https://download.pytorch.org/whl/cu129 \
    --index-strategy unsafe-best-match
uv pip install --python .venv-sae-cu129/bin/python "wandb==0.28.0"   # see below
scripts/ops/sync_venv_to_scratch.sh /share/ju/matt/normative-simulacra/.venv-sae-cu129
```

Result: `sae-lens 6.49.1`, `transformer-lens 3.7.2`, `transformers 5.15.0`,
`datasets 5.0.1`, `torch 2.11.0+cu129` — sae-lens did **not** swap torch. No
`torchcodec`, so this venv needs none of the FFmpeg `LD_LIBRARY_PATH` handling
the canonical one does.

**⚠️ Pin `wandb==0.28.0`.** SAELens 6.49.1 declares no wandb bound, and
`sae_lens/config.py:362` calls `wandb.util.generate_id()`. That attribute exists
in 0.28.0 and was **removed by 0.28.2**, so a fresh install crashes in
`LanguageModelSAERunnerConfig.__init__` before any training starts. 0.28.0 also
matches the canonical venv, so the two stay consistent.

Wiring, so the /scratch mirror still works: add a launcher
`conf/hydra/launcher/slurm_sae_1x.yaml`. Its `setup:` block re-exports
`TEXT_FORWARD_DRIVER_VENV` to the SAE venv **before** it sources
`scripts/ops/activate_stage_venv.sh`. That script keys the mirror lookup off
`TEXT_FORWARD_DRIVER_VENV` and checks the `src=` line in `.sync_complete`, so the
re-export makes the mirror match. Add `TEXT_FORWARD_SAE_VENV_ACTIVATE` to
`server.env`. Stages 1, 3, 6 keep the canonical venv. Stages 4 and 5 use the
SAE venv. Stages 2, 7, 8, 9 are CPU-only and need neither.

---

## 5. The DAG

Nine stages. The split is deliberate: the model runs **twice** in total per arm
(fit cache, probe cache), and every SAE in the ladder reads those caches.

```
merge_checkpoint ──┬─> activation_cache(fit)   ─┬─> sae_fit  [× width]  ─┐
                   │                             └─> sae_matryoshka_fit ─┤
                   └─> activation_cache(probe) ───────────────────────────┼─> feature_activations
                                                                          │
ontology_build ──> ontology_cluster ──────────────────────────────────┐   │
                                                                      │   │
                                        feature_labeling <────────────┴───┘
                                             │
                                             ├─> splitting_graph ─┐
                                             └────────────────────┴─> ontology_metrics
```

| # | Stage | Launcher | venv | Output |
|---|---|---|---|---|
| 1 | `merge_checkpoint` | `slurm_gpu_1x` | canonical | dense HF model dir |
| 2 | `ontology_build` | `slurm_cpu_beefy` | canonical | `ontology.parquet` + `label_spans.parquet` + stats |
| 2b | `ontology_cluster` | `slurm_gpu_1x` | canonical | the same two, sparse families merged, + `cluster_map.parquet` |
| 3 | `activation_cache` | `slurm_gpu_1x` (A1, A2, A4) / `slurm_gpu_2x` (A3) | canonical | SAELens Arrow cache + `token_index.parquet` |
| 4 | `sae_fit` | `slurm_sae_1x` | **SAE** | one SAE per width |
| 5 | `sae_matryoshka_fit` | `slurm_sae_1x` | **SAE** | one nested SAE |
| 6 | `feature_activations` | `slurm_sae_1x` | **SAE** | sparse fire table over the probe cache |
| 7 | `feature_labeling` | `slurm_cpu_beefy` | canonical | `feature_labels.parquet` |
| 8 | `splitting_graph` | `slurm_cpu_beefy` | canonical | `splitting_edges.parquet` |
| 9 | `ontology_metrics` | `slurm_cpu` | canonical | `metrics.json` + W&B |

### Stage notes

**1 `merge_checkpoint`.** Input a `model=` config. If `lora_path` is set, merge
it into `model_source` and write a dense directory. If not, pass the path
through. Cache by adapter path, so each arm merges once.

**2 `ontology_build`.** Read the top100 norm and flow parquets. Canonicalise the
context strings per §2. Cluster into L1–L3. Write the parent links. Also write
`label_spans.parquet`: one row per (chunk_id, char_start, char_end, level,
label_id). The spans come from `norm_snippet` and `ci_flow_snippet`, which are
the substrings the extractor pointed at.

**⚠️ The join key is `chunk_key`, never `chunk_id`.** `chunk_id` restarts at 0
for every book. The top100 norms parquet holds 53,494 rows under only **705
distinct `chunk_id` values**, 661 of which appear in more than one book, and one
of which appears in all 100. The composite `(gutenberg_id, chunk_id)` gives
15,665 groups, each mapping to exactly one `article_text`.

This is a silent failure, and the phase-B build hit it. Grouping rows by
`chunk_id` to fold each chunk once mixed books together, so every snippet was
matched against the wrong book's text. **The locate rate fell from ~100% to
19.7% and nothing raised.** One definition now lives in
`research/dagspaces/sae_ontology/keys.py`, both stages use it, and it refuses to fall
back to `chunk_id` when a column is missing.

**The locator must be fuzzy. A plain substring search fails.** Measured by
probe P4 on 2026-08-16, on the full top100 corpus, and confirmed in the
production code path:

| Locator | norms (53,494 snippets) | flows (90,091 snippets) |
|---|---|---|
| exact substring | ~6% | ~11% |
| canonical (NFKC + quotes + dashes + whitespace) | **81.5%** | **67.1%** |
| + fuzzy fallback, anchored window only | 97.0% | 91.8% |
| + widening retry on the whole chunk | **99.9%** | **99.9%** |

The last row matters: an anchored window is cheap but it can clip a snippet
whose edits pushed its true span past the padding. A window miss must therefore
retry against the whole chunk before the snippet is given up. That retry is
worth 3 points on norms and 8 on flows.

The extractor reflows whitespace, so exact search finds almost nothing. The
residual misses are near-verbatim, not paraphrase: on a 400-miss sample of each,
**99.8% and 100% reach ≥0.90 character coverage** under
`difflib.SequenceMatcher`. So the misses are small edits, and a fuzzy pass
recovers essentially all of them.

Required locator, in order: canonicalise (NFKC, curly quotes and dashes to
ASCII, collapse whitespace), search, then fall back to a best-window fuzzy match
at a ≥0.90 coverage floor. Keep an offset map from the canonical string back to
the raw string, so the char spans stay valid against `article_text`.

A snippet that still does not locate is dropped **and counted**. Do not let it
pass silently (see `feedback_congruence` and the silent-drop audit habit).

**3 `activation_cache`.** Load the dense model with `AutoModelForCausalLM`.
Register a forward hook on `model.language_model.layers[i]` (§4.1). Run the
corpus at a fixed `context_size`. Write the Arrow cache **and**
`token_index.parquet`, one row per cached token:
`(shard, row, pos, chunk_id, char_start, char_end)`. That table is the join key
for stage 7. Without it the labels cannot reach the features. Run once for the
fit corpus and once for the probe corpus.

**4 `sae_fit`.** `LanguageModelSAERunnerConfig` with
`use_cached_activations=True`. `BatchTopKTrainingSAEConfig` with **k held
fixed** and `d_sae` swept. Fixed k is the clean instrument: only width moves.
Set `normalize_activations="expected_average_only_in"` (§4.1). One SLURM job per
(arm × layer × width × seed).

**5 `sae_matryoshka_fit`.** `MatryoshkaBatchTopKTrainingSAEConfig` with nested
widths. This arm is the strong one for H1: the nested prefixes give a
parent→child map inside a single SAE, so the splitting test in stage 8 needs no
cross-model matching.

**6 `feature_activations`.** Encode the probe cache with each SAE. Keep only
fires above a per-feature threshold. Write `(sae_id, feature, shard, row, pos,
value)`. Sparse, so this stays small.

**7 `feature_labeling`.** Join fires to `label_spans` through `token_index`.
Per feature and per label, compute F1 (definition in §6). Write the best label
at each level, its F1, the feature entropy at each level, and the level index.

**8 `splitting_graph`.** For the ladder arm: match each width-2W feature to its
nearest width-W feature by decoder cosine. Keep edges above 0.5. For the
Matryoshka arm: the nesting gives the edges. Then test subsumption.

**9 `ontology_metrics`.** The curves, the nulls, the noise floor, the W&B push.

---

## 6. What gets measured

> ⚠️ **DESIGNED-NOT-RUN, flagged 2026-08-22.** Three controls specified in this
> section were never executed by any run of this dagspace: the **subsumption
> nulls** (label shuffle, random parent — "The splitting test" below), the
> **two frequency controls** ("Two controls, both required before any claim" —
> "The frequency confound" below), and the **2-seed noise-floor gate** ("The
> noise floor" below). No result has ever been read against any of them. The
> within-book rotation null the 08-17 ladder introduced is different machinery,
> and that one did run. **The seed floor remains owed**;
> [2026-08-22_prereg_frozen_analysis.md](2026-08-22_prereg_frozen_analysis.md)
> freezes it as an entry condition on the next arms.

### Feature-to-label match

> ⚠️ **SUPERSEDED 2026-08-16 — the F1 matching defined below was declared wrong
> on 2026-08-16.** A norm span is ~30 tokens and a feature fires on one or two,
> so token-level precision caps near **0.23** and F1 matching is uninterpretable:
> it ranks every feature–label pair near zero whatever the feature detects. See
> the metric lessons in
> [2026-08-16_phase_a_b_findings.md](2026-08-16_phase_a_b_findings.md) §10.
> **The current standard is the per-feature binomial test at Benjamini-Hochberg
> FDR 0.01 against the within-book null.** The text below stays as the design
> record.

For feature `f` and label `ℓ`:

- `A_f` = probe tokens where `f` fires above threshold `θ_f`.
- `S_ℓ` = probe tokens inside a span carrying `ℓ`.
- `F1(f, ℓ) = 2·|A_f ∩ S_ℓ| / (|A_f| + |S_ℓ|)`.
- `θ_f` is chosen to maximise the best F1 over all labels — the standard
  per-feature sweep.

Then:

- `best(f, level) = max_ℓ∈level F1(f, ℓ)`
- `level_index(f) = argmax_level best(f, level)`, but only if that value clears
  `τ_match`. Otherwise `f` is **unmatched**, and it counts as unmatched. Do not
  drop it.

### The headline curve

For each width W, the share of features at each level. H1 predicts mass moves
from L1 to L2 as W grows. Report the unmatched share and the dead-feature share
on the same axis, because both can produce a fake shift.

### The splitting test — the stronger claim

A level shift alone is weak. It can come from any change in granularity. The
real claim is that splitting **respects the ontology**:

> `subsumption_rate` = the share of parent→child edges where the child's best
> label is a descendant of the parent's best label.

Two nulls, both required:

1. **Label shuffle** within a level, so cardinality is held.
2. **Random parent** assignment at the same edge count.

The repo habit is a null for every claim (`project_paired_displacement_figure`,
`project_grounding_disagreement_notebook`). Keep it.

### The frequency confound — the biggest threat to H1

L2 labels are rarer than L1 labels by construction. A rarer label has a smaller
`S_ℓ`, and F1 against a rare label behaves differently from F1 against a common
one. **A pure frequency effect would produce the predicted curve with no
ontology content at all.**

Two controls, both required before any claim:

- **Frequency-matched label sets.** Sub-sample L1 and L2 so the two levels have
  matched label-frequency histograms. Re-run the curve.
- **Per-label null.** For each label, draw a random token set of the same size
  and compute the F1 a random feature would reach. Report F1 minus that null.

### The two generality controls

The labels were written by Gemma-4-31B-it. So there are two separate questions
about how far a positive result travels, and one arm answers each:

- **A3 (`gemma-4-31b/instruct`) — does it hold on the labeller itself?** If the
  12B shows the width effect but the 31B does not, the effect is about model
  size, not about the ontology.
- **A4 (`qwen3.5-9b/instruct`) — does it hold outside the family?** If a
  different family also encodes the same L1 contexts at low width, the ontology
  is a property of the text, not of Gemma-4.

Report A1, A3 and A4 on the same axes, always.

### The noise floor

`project_benchmark_variance_gate` set the house rule: gate every "best" on the
measured re-run spread. Fit **2 seeds per cell**. Report the seed-to-seed spread
on the headline curve. Any level shift inside that band is not a result.

### The training question

A1 vs. A2 asks whether normative-simulacra SFT moves the level distribution, and
the three checkpoints (171 / 342 / 513) turn that into a trajectory rather than
a single before-and-after. `project_distilled_grounding` found that the RL stage,
not SFT, carries the grounding gain, and that SFT sits near base on norm
citations. So the honest prior is **A2 ≈ A1 at every checkpoint**. A null is the
expected outcome. It is still worth measuring, because it is the only training
arm the Gemma-4 family offers, and because a *monotone* drift across the three
checkpoints would be informative even if the endpoint gap is small.

---

## 7. Sizing

Activations are fp16. Cost per token per layer is `2 × d_model` bytes.

| Model | `d_model` | Bytes/token/layer | 10M tokens | 50M tokens | 191M tokens |
|---|---|---|---|---|---|
| **gemma-4-12B-it** | **3840** | **7.5 KB** | 75 GB | **375 GB** | 1.4 TB |
| Qwen3.5-9B | 4096 | 8.0 KB | 80 GB | 400 GB | 1.5 TB |
| Gemma-4-31B-it | 5376 | 10.5 KB | 105 GB | 525 GB | 2.0 TB |

Disk today: `/scratch` 2.9 TB free (node-local, fast). `/share/pierson` 32 TB
free (NFS, slow per file).

### Which layer — measured, not assumed

Probe P2 hooked all 48 blocks and read the mean residual norm. The profile is
**not** smooth:

| Layers | Residual norm | Note |
|---|---|---|
| 21–25 | 200–252 | the peak, and the flattest neighbourhood |
| 29–30 | 110 / 92 | **a trough** |
| 32–34 | 135–153 | the alternate plateau |
| 47 | 8.7 | collapses before the head — never hook it |

**This overturned the first choice.** Block 30 was picked because it follows the
`full_attention` block at 29. That heuristic is wrong for Gemma-4: full-attention
blocks systematically *lower* the residual norm — mean **91.5** across the eight
of them versus **125.2** across the forty sliding ones — so "just after a
full-attention block" lands in a trough every time.

**Block 25 is the default now**: relative SD 0.016 across its neighbours, the
flattest high-norm plateau in the stack, at 52% depth. Secondary layers for the
depth check are 13 and 33, both on plateaus.

Caveat: measured on 2 sequences × 256 tokens. The shape is driven by weights
rather than data so it should be stable, but re-measure at scale before the
final ladder.

**Recommended first configuration (A1, the 12B):**

- One primary layer: **block 25 of 48**, per the profile above.
- **50M tokens** of the fit corpus → a **375 GB** cache on `/scratch`.
- Widths 2×, 4×, 8×, 16×, 32× → `d_sae` 7,680 to 122,880, with k fixed.
- Two secondary layers (14 and 42) at 10M tokens, as a depth check only.

For A3 (31B) the matching layer is **block 36 of 60** (60% depth, follows the
`full_attention` block at 35).

**GPU cost.** With truncation the 12B needs only 26 of 48 blocks (~13 GB), so
activation caching fits a **24 GB A5000** — not just an A6000. Only A3 needs
two GPUs. SAE fitting reads the cache and never loads the model, so stages 4
and 5 stay on one GPU for every arm.

**Measured throughput** (2026-08-16, 12B at layer 25, one A5000, batch 4,
context 512): **~4,100–4,250 tokens/s**. So a 10M-token phase-B cache is about
**40 minutes** of forward, and a 50M-token production cache about **3.4 hours**
per arm. The stage reports `forward_tokens_per_second` in its stats.

The two placement strategies measured **equal** — 4,093 tok/s for
`truncate_then_place` against 4,246 for `auto`. `auto`'s overflow landed
entirely above the hook here, so it cost nothing. `truncate_then_place` remains
the default on a guarantee rather than on speed: it is the only one that keeps
every block *below* the hook GPU-resident, which `auto` does not promise for a
deeper hook.

**Operational rule: one arm at a time.** Build the cache, fit the whole ladder
off it, delete the cache, then move to the next arm. Two 375 GB caches will fit
on `/scratch` at once, but three will not, and A3's is 525 GB.

**Honest limit — and now a measured one.** Probe P3 trained real SAEs off a
209,920-token cache and swept the budget (BatchTopK, k=32, layer 25, A5000):

| `d_sae` | tokens | tokens/feature | explained variance | cosine(x, recon) |
|---|---|---|---|---|
| 15,360 | 40,000 | 2.6 | −21.4 | 0.205 |
| 15,360 | 100,000 | 6.5 | −17.7 | 0.437 |
| 15,360 | 200,000 | 13.0 | −5.4 | **0.855** |
| 3,840 | 200,000 | 52.1 | −6.0 | 0.838 |
| 960 | 200,000 | 208.3 | −5.8 | 0.849 |

**⚠️ Those numbers were measured on the TRAINING set** — the evaluated row was
in the cache the SAE trained on — and on a narrow 200-chunk slice. They are kept
only as a record of the P3 smoke test. The held-out study below supersedes them,
and it reverses the conclusion.

**Do not report explained variance for a residual stream.** It stays negative
even at cosine 0.855, because EV is measured against a per-dimension-mean
baseline and a residual stream has a large shared mean direction — so the
baseline is very strong and the metric is misleading. This holds at every scale
measured.

### ⚠️ The token budget is NOT the binding constraint

A 6.0M-token cache was built from the **fit** corpus (6,000 top1000 chunks,
11,721 windows, 4,204 tokens/s), split 5.40M train / 0.60M **held out**, and
swept. BatchTopK, k=32, layer 25, 1,318 steps, evaluated on held-out tokens
only:

| `d_sae` | tokens/feature | alive features | alive % | held-out cosine |
|---|---|---|---|---|
| 1,024 | 5,273 | 79 | 7.71% | 0.9878 |
| 2,048 | 2,637 | 114 | 5.57% | 0.9879 |
| 4,096 | 1,318 | 120 | 2.93% | 0.9879 |
| 8,192 | 659 | 149 | 1.82% | 0.9881 |
| 30,720 | 176 | 154 | 0.50% | 0.9882 |

**A 30× increase in width moves the live-feature count from 79 to 154, and
moves reconstruction not at all.** Tokens per feature varies 30× across those
rows with no effect on either column. A separate budget sweep at fixed width
(10 → 160 tokens/feature) moved the dead rate only 99.66% → 99.47%.

Two checks confirm this is real and not a measurement artifact:

- **Not a narrow eval set.** Scanning *all* 600,064 held-out tokens gives 106
  alive, against 96 for a 48-window sample. The top 100 features carry
  **100.0%** of all firings.
- **Not the normalisation.** `normalize_activations="expected_average_only_in"`
  changes alive from 95 to 97. It is not the cause.

**What this means for H1.** At k=32 the SAE reaches 0.988 cosine using ~100
features and then has no gradient pressure to recruit more. It is not
reconstruction-limited, so extra width is inert — and **feature splitting, the
entire premise of H1, cannot occur in this regime.** A 2×–32× ladder run here
would produce five SAEs that all use ~100–150 features and are indistinguishable.

**So sparsity, not width, is the first knob.** This settles open question 2 in
§10 empirically: `k` must be brought down until the SAE is reconstruction-limited
(cosine starts to fall and live features climb), and only then does a width
ladder measure anything. The next experiment is a `k` sweep (k = 16, 8, 4, 2) at
fixed width on this same cache, reading live-feature count and held-out cosine.
The token budget follows from whatever regime that finds; it cannot be set
first.

---

## 8. Preflight probes

Each is cheap. Each kills a specific assumption.

| ID | Probe | Kills |
|---|---|---|
| **P1** | ✅ **RUN 2026-08-16 — PASS.** `AutoModelForCausalLM` loads the 12B in 16 s as `Gemma4UnifiedForConditionalGeneration`; hook path `model.language_model.layers.<i>` resolves to `Gemma4UnifiedTextDecoderLayer`; `d_model` 3840, 48 layers. | the hook-path risk (§4.1, §4.3) |
| **P2** | ✅ **RUN 2026-08-16 — PASS, and it changed the default layer.** All 48 blocks emit `(batch, 256, 3840)`; sliding and full attention hook identically. The residual-norm profile moved the hook from block 30 (a trough) to block 25 (§7). | a silent shape difference, and a bad layer choice caused by `layer_scalar` (§4.1) |
| **P3** | ✅ **RUN 2026-08-16 — PASS, after two fixes.** `.venv-sae-cu129` built and mirrored to `/scratch` (7.9 GB, 202 s); the `slurm_sae_1x` wiring resolves the mirror and runs from node-local disk. SAELens trained a real SAE from a cache this dagspace wrote, no model loaded. The two fixes: pin `wandb==0.28.0` (§4.6) and pass `override_model` + `override_dataset` (§4.2b). | the cache-format coupling (§4.4) |
| **P4** | ✅ **RUN 2026-08-16 on top100 — PASS.** Match `norm_snippet` and `ci_flow_snippet` back to `article_text`, all 143,585 rows. | the whole labelling path — if snippets do not locate, stage 7 has no join |
| **P5** | ✅ **RUN 2026-08-16 on top100 — PASS.** Canonicalise `raz_context` and `ci_context`. Count the atoms. | the "3,813 vs 14,704 unique strings" problem (§2) |
| **P6** | Confirm all three A2 adapters load onto the stock 12B, and that each config's source run is the 2026-07-19 repair run. | the Gemma-3-template defect (`project_gemma4_sft_template_bug`) and the invalid bare `sft-canonical` alias |

**P4 was the one that could end the project.** Without token-level ground truth
the design falls back to chunk-level labels, which is much weaker. It passed on
the full top100 corpus. The one design change it forced is that the locator must
be canonical + fuzzy, not a substring search. **P5 also passed**, and set the L1
target size in §2. **P1 is half answered** from the weight index — only
the load test remains.

P2, P3 and P6 need a GPU node and the new venv. Run them in phase A.

---

## 9. Build order

| Phase | Content | Gate to pass |
|---|---|---|
| **A** | ✅ **DONE** 2026-08-16 — P1, P2, P3, P4, P5. Only P6 is left, and it only matters for the A2 arm. | the SAE venv trains on a fake cache |
| **B** | ✅ **DONE** 2026-08-16. Stages 1, 2, 2b, 3. **A1 only.** Layer 25. Cache, token index, label join and SAELens ingestion all verified. | ✅ a 12B cache loads in SAELens |
| **B2** | ✅ Built 2026-08-16. `ontology_cluster` (§2). Without it L2 sits at 1.0 mentions per label and cannot be matched. | L2 reaches >= 5 mentions per label |
| **B3** | ~~the `k` sweep~~ **VOID.** It ran at 1,318 steps against a `dead_feature_window` of 1000, so every arm was 98% dead and the sweep compared two absences. See 2026-08-16 §10. | — |
| **B4** | ⏳ **RUNNING 2026-08-17** — [2026-08-17_width_ladder.md](2026-08-17_width_ladder.md). ~15M unique tokens, a 10-book held-out split, four widths at a fixed 20,000 steps, a training-budget control, and the null machinery every count is now read against. | bound-feature excess over the null separates the widths at L1 vs L2 |
| **C** | Stages 4, 6, 7. Two widths only (4×, 16×), at the `k` phase B3 finds. | the level curve separates the two widths outside the seed band |
| **D** | Full ladder, stage 5, stages 8 and 9, all nulls | subsumption clears both nulls |
| **E** | A4 cross-family control, then A3 labeller check, then A2 trajectory, then the depth check | — |

Stop after C if the two-width curve sits inside the seed band. That is a clean
negative, and the repo has taken those before (`project_m2_wave_a_result`).

Order inside phase E matters. A4 comes first, because the cross-family control
decides whether the headline claim survives at all. A3 comes second, because it
restores the strong "labels are the subject's own" version of the claim (§1.2).
A2 comes last, because the prior says it will come back null.

---

## 10. Open questions for the author

1. **Which text do we read?** This design caches activations on **raw novel
   prose**. The other option is the model's **own CI-reasoning rollouts** on
   benchmark prompts. Prose asks "what does the model represent when it reads a
   norm?". Rollouts ask "what does the model use when it decides?". The second
   is closer to the paper's claim, and the harder build. Prose first is the
   recommendation. **Still open, and now the strongest of the remaining moves**:
   prose gave a null on H1, and reading a novel may simply not require
   representing its norms.
2. ~~**Is `d_sae` really the knob, or is it `k`?**~~ ~~**ANSWERED 2026-08-16 by
   measurement (§7): it is `k` first.**~~ **RETRACTED 2026-08-16.** That answer
   came from runs where `dead_feature_window` never engaged, so "the SAE
   saturates with ~100 features" was a dead dictionary, not a sparsity ceiling.
   At 9,765 steps with the window at 200, 97.3% of an 8,192-wide dictionary is
   alive. **Phase B4 answered the `d_sae` half on 2026-08-17: width is not the
   knob either** — it buys lexical features, not ontology descent
   ([2026-08-17_width_ladder.md](2026-08-17_width_ladder.md) §7). `k` has never
   been swept against a live dictionary; the whole B3 sweep is void and has to be
   rerun.
3. **Ladder or Matryoshka as the primary arm?** Matryoshka is the purpose-built
   instrument and needs no cross-model feature matching. The ladder is the
   familiar result format. This design runs both, and reads the ladder as
   primary.
4. **All three SFT checkpoints, or only 513?** Three checkpoints turn A2 from a
   before-and-after into a trajectory, at three times the fitting cost for an
   arm the prior expects to be null. Only 513 is the cheap option.

---

## 11. What is built (phase B, 2026-08-16)

```
research/dagspaces/sae_ontology/
├── cli.py, orchestrator.py, wandb_logger.py   # standard dagspace scaffold
├── keys.py            # the composite chunk key — read this before joining
├── locator.py         # canonical + fuzzy snippet locator (99.9% measured)
├── ontology.py        # atom split, L1-L3 label construction, the tree
├── clustering.py      # family planning, spherical k-means, quality
├── conf/
│   ├── config.yaml
│   ├── ontology/default.yaml   # coverage, ceiling and locator-floor knobs
│   ├── cluster/default.yaml    # embedder, target density, instructions
│   └── pipeline/phase_b.yaml   # stages 1, 2, 2b, 3
├── runners/           # merge_checkpoint, ontology_build, ontology_cluster,
└── stages/            #   activation_cache
cluster/conf/common/hydra/launcher/slurm_sae_1x.yaml     # the SAE venv launcher
tests/research/sae_ontology/    # 5 files, 112 tests
```

Run it:

```bash
python -m research.dagspaces.sae_ontology.cli pipeline=phase_b model=gemma-4-12b/instruct
# local, sampled:
python -m research.dagspaces.sae_ontology.cli pipeline=phase_b hydra/launcher=null \
    runtime.debug=true runtime.sample_n=2000
```

**Verified end to end on real data.**

- `ontology_build` — on a 10,000-row slice it locates 99.9% of both corpora and
  builds 110 / 3,989 / 5,047 labels across L1–L3 (it also built 13 L0
  spheres before that level was removed).
- `ontology_cluster` — L2 reaches 5.001 mentions per label at 0.885 mean
  intra-cluster cosine. The phase-B2 gate is met (§2).
- `activation_cache` — 79 rows × 512 tokens cached from the real 12B on an
  A5000. The output is a valid SAELens cache:
  `Array2D(shape=(512, 3840), dtype='float16')` keyed by hook name, plus
  `token_ids`.
- **The join works.** `token_index` → `label_spans` found **43,537 labelled
  (row, pos) positions** across 39 shared chunks. Worked example: chunk `84:0`
  carries a context (L1) span covering 23 cached tokens, first at row 0,
  position 217. A firing feature can reach a label.

- **SAELens ingests it.** `.venv-sae-cu129` is built, mirrored to `/scratch`,
  and wired into `slurm_sae_1x`. SAELens trained a `BatchTopKTrainingSAE`
  (`d_in` 3840, `d_sae` 15,360, 32 active features per token) from that cache
  **with no model loaded**. The phase-B gate is closed.

**Not verified.** `merge_checkpoint`'s merge path needs an A2 adapter and has
not run (probe P6). Nothing about SAE *feature quality* is established — the P3
runs are 3–4 orders of magnitude under-budget and prove only that the pipeline
trains (§7).

**What the build changed in the design**: the `chunk_key` trap (§5), the L2
sparsity finding that moved clustering onto the critical path (§2), the `floor`
vs `ceil` fix in the cluster planner (§2), and the hook layer moving from block
30 to block 25 on measured residual norms (§7).

## 12. Related pages

- [2026-08-17_width_ladder.md](2026-08-17_width_ladder.md) — **the H1 result**: the width ladder, the judge harness, and the linear-probe ceiling
- [2026-08-19_span_survival.md](2026-08-19_span_survival.md) — **phase B5**: the survival test, the span caches, and the correction to the 08-17 probe figure
- [2026-08-16_phase_a_b_findings.md](2026-08-16_phase_a_b_findings.md) — **the dated record**: every number phases A, B and B2 measured, including the held-out study that moved the binding constraint from tokens to sparsity
- [docs/architecture.md](https://github.com/pendulating/text-forward/blob/main/docs/architecture.md) — the dagspace pattern this follows
- [docs/add-a-dagspace.md](https://github.com/pendulating/text-forward/blob/main/docs/add-a-dagspace.md) — the scaffold
- [normative-simulacra.md](../normative-simulacra.md) — the ontology source
- [canonical-models.md](../canonical-models.md) — the arms, and why Gemma-4 is the gold-label family
- [slurm-and-env.md](../slurm-and-env.md) — launchers, `server.env`, the /scratch mirror
- [2026-08-05_distilled_grounding_plan.md](../2026-08-05_distilled_grounding_plan.md) — the contamination record
