# 2026-08-16 — `sae_ontology` phases A, B and B2: what the build measured

Dated record of one working session. It covers the preflight probes, the phase-B
scaffold, the phase-B2 clustering, and the held-out study that was supposed to
settle the phase-C token budget and instead reversed the question.

Design page: [README.md](README.md). Everything below is measured on this
cluster, on the real corpora, unless it says otherwise.

> ⚠️ **The ontology `L0` rows below are HISTORICAL.** The L0 "sphere" level was
> **removed 2026-08-20** — contextual integrity defines no stratum coarser than
> the context, so L1 is now the root of the ladder. The rows stay because this
> is a dated record of what was measured on the day. **The reading taken on this
> page does not rest on L0**. See [README.md](README.md) §2.

> ⚠️ **THE HEADLINE OF THIS PAGE WAS RETRACTED. Read §10.5 first.**
>
> ~~SAE features do map to contextual-integrity concepts — distinct features for
> `confidentiality`, `public record` and `discretion` — once the dictionary is
> trained long enough to stay alive.~~
>
> A rotation null added 2026-08-17 **reproduces the whole count** (observed
> 1993/108/1/80 at L0-L3, null 2089/103/0/77). The table was measuring how common
> a label is, not what a feature detects. A per-feature binomial leaves a real but
> weak 20-33% excess. The named features are still the strongest individuals and
> their text still reads correctly — they are a handful, not a population effect.
>
> **What stands from this page:** the `dead_feature_window` finding (§10), the
> hook-layer measurement (§1), the `chunk_id` trap (§2), the locator (§3), the
> clustering (§5), the venv constraints (§6), and every metric lesson.

Sections 7 and 8 record an earlier reading ("sparsity is the binding
constraint") that §10 **retracts**: the collapse behind it was a
`dead_feature_window` misconfiguration, not a property of the data. They are
kept because the metric lessons in them still hold.

---

## 1. Probes P1 and P2 — the model

`AutoModelForCausalLM` loads `gemma-4-12B-it` in 16 s (CPU) as
`Gemma4UnifiedForConditionalGeneration`. Children are `model` and `lm_head`;
`model`'s children are `language_model`, `embed_vision`, `embed_audio`.

- Hook path: **`model.language_model.layers.<i>`** → `Gemma4UnifiedTextDecoderLayer`
- Text tower: **`model.language_model`** — calling it directly skips the LM head
- All 48 blocks emit `(batch, seq, 3840)`; `sliding_attention` hooks like
  `full_attention`

### The hook layer moved from 30 to 25

Hooking all 48 blocks and reading the mean residual norm:

| Layers | Residual norm | |
|---|---|---|
| 21–25 | 200–252 | the peak, and the flattest neighbourhood |
| 29–30 | 110 / 92 | **a trough** |
| 32–34 | 135–153 | the alternate plateau |
| 47 | 8.7 | collapses before the head |

Block 30 had been chosen because it follows the `full_attention` block at 29.
**That heuristic is wrong for Gemma-4**: full-attention blocks systematically
*lower* the residual norm — mean **91.5** across the eight of them against
**125.2** across the forty sliding ones — so "just after a full-attention block"
lands in a trough every time.

Block 25 is the default now: relative SD 0.016 across its neighbours, the
flattest high-norm plateau, 52% depth.

Caveat: measured on 2 sequences × 256 tokens. The profile is weight-driven so it
should be stable, but re-measure at scale before the final ladder.

### Truncation is free

Nothing above the deepest hooked block can change what is cached. Truncating to
26 of 48 blocks and calling the text tower directly (skipping the
**1.0B-parameter** LM head — Gemma-4's vocabulary is 262,144 wide) gives
**bitwise identical** activations: max absolute difference **0.0**.

That is what lets the 12B cache on a 24 GB A5000 rather than needing a 48 GB
card.

---

## 2. ⚠️ `chunk_id` is not unique — it restarts per book

The top100 norms parquet holds 53,494 rows under only **705 distinct `chunk_id`
values**. 661 of them appear in more than one book; one appears in all 100. The
composite `(gutenberg_id, chunk_id)` gives 15,665 groups, each mapping to
exactly one `article_text`.

This is a silent failure and the build hit it. Grouping rows by `chunk_id` to
fold each chunk once mixed books together, so every snippet was matched against
the wrong book's text. **The locate rate fell from ~100% to 19.7% and nothing
raised.**

One definition now lives in `dagspaces/sae_ontology/keys.py`; both stages use
it, and it refuses to fall back to `chunk_id` when a column is missing.

**This applies to any code in this repo that joins fiction chunks**, not only
the SAE dagspace.

---

## 3. The snippet locator must be fuzzy

Probe P4, full top100 corpus (53,494 norm + 90,091 flow snippets):

| Locator | norms | flows |
|---|---|---|
| exact substring | ~6% | ~11% |
| canonical (NFKC + quotes + dashes + whitespace) | 81.5% | 67.1% |
| + fuzzy fallback, anchored window only | 97.0% | 91.8% |
| **+ widening retry on the whole chunk** | **99.9%** | **99.9%** |

The extractor reflows whitespace, so exact search finds almost nothing. The
widening retry matters because an anchored window can clip a snippet whose edits
pushed its span past the padding — worth 3 points on norms and 8 on flows.

---

## 4. The ontology ladder, and why L2 needed clustering

Probe P5, top100: `raz_context` has 3,813 unique strings over 1,829 atoms, with
11 atoms covering 80% of mentions; `ci_context` has 14,704 unique over 5,794
atoms, 64 covering 80%. So a lexical atom split plus an embedding pass on the
tail gives L0 ≈ 12 spheres and L1 ≈ 40–340 contexts.

The build then measured mentions per label and found the real problem:

| Level | Labels | Mentions/label |
|---|---|---|
| L0 | 13 | 768.4 |
| L1 | 110 | 90.8 |
| **L2** | **3,989** | **1.00** |
| L3 | 5,047 | 2.4 |

A label seen once cannot be matched to an SAE feature. **H1 was untestable at
L2**, which moved embedding clustering from a phase-D refinement to a gate for
phase C.

### Sparsity is a property of a label family, not a level

Measuring L3 as one level hid this. Split by slot, full corpus:

| Family | Distinct labels | Mentions/label | Singletons |
|---|---|---|---|
| `L2` | 53,381 | 1.00 | 99.8% |
| `L3:attr` (information type) | 70,605 | 1.28 | ~94% |
| **`L3:tp`** (transmission principle) | **123** | **732.4** | **0%** |

`ci_transmission_principle` is a **fixed extraction vocabulary**. Clustering it
would destroy resolution for no gain. A rule keyed on the level name would have
flattened it to 36,036 clusters.

---

## 5. Phase B2 — `ontology_cluster`

Global spherical k-means over embedded label names (Qwen3-Embedding-8B), per
family, with `k = floor(n_mentions / target)`.

| Family | Before | After | Verdict |
|---|---|---|---|
| L0 | 13 labels, 768.4/label | untouched | `skip_small` |
| L1 | 110 labels, 90.8/label | untouched | `skip_dense` |
| **L2** | 3,989 labels, **1.00**/label | **799 labels, 5.001/label** | clustered |
| **L3:attr** | 5,023 labels, 1.19/label | 1,198 labels | clustered |
| L3:tp | 24 labels, 249.7/label | untouched | `skip_small` |

Quality: L2 mean intra-cluster cosine **0.885** (median size 4, max 35, 138
singletons); L3:attr **0.879**. Parent modal agreement **81.2%**. 9,012 labels
merged, ~7 min on one A5000.

The merges are semantic. One L2 cluster of 35 members:

```
a chief mate  | enforce the captain's orders and maintain crew discipline …
a crew member | immediately obey the direct orders of the ship's captain …
a crew member | obey the captain's orders immediately and without question …
```

Three decisions worth keeping:

- **Clustering is global, never bucketed inside the L1 parent.** Bucketing would
  make the ladder nested by construction and the stage-8 subsumption test would
  measure its own assumption.
- **Spherical k-means, not HDBSCAN.** HDBSCAN leaves noise points unassigned and
  each stays a singleton — the exact condition B2 removes — and it cannot target
  a density.
- **`floor`, not `ceil`.** `ceil` guarantees `n/k <= target`, so the family lands
  just *under* the gate: 3,996 mentions at target 5 gave k=800 and **4.995**, and
  the stage printed `LOW`. `floor` gives k=799 and 5.001.

---

## 6. Phase A P3 — the SAELens venv

`.venv-sae-cu129`: sae-lens 6.49.1, transformer-lens 3.7.2, transformers 5.15.0,
datasets 5.0.1, torch 2.11.0+cu129. Mirrored to `/scratch` (7.9 GB, 202 s); the
`slurm_sae_1x` wiring resolves the mirror and runs from node-local disk. No
`torchcodec`, so this venv needs none of the FFmpeg `LD_LIBRARY_PATH` handling
the canonical one does.

Two blockers found:

**⚠️ Pin `wandb==0.28.0`.** sae-lens declares no wandb bound and
`sae_lens/config.py:362` calls `wandb.util.generate_id()`. That exists in 0.28.0
and was **removed by 0.28.2**, so a fresh install crashes in
`LanguageModelSAERunnerConfig.__init__` before training starts.

**⚠️ The SAELens LLM runner is model-coupled.**
`LanguageModelSAETrainingRunner.__init__` calls `load_model()` unconditionally —
`use_cached_activations=True` does not skip it — and `ActivationsStore.from_config`
raises on an empty `dataset_path`. `transformer_lens 3.7.2`'s registry carries
gemma-2, gemma-3 and medgemma but **no gemma-4 at any size, and no Qwen3.5**, so
that path is closed for every arm including the A4 control.

The fix is `override_model` (a `HookedRootModule` stub whose `forward` raises)
plus `override_dataset` (one row), with `exclude_special_tokens=False` and
`n_eval_batches=0`. Verified: SAELens trained a `BatchTopKTrainingSAE`
(`d_in` 3840, `d_sae` 15,360, 32 active features per token) from a cache this
dagspace wrote, **with no model loaded** — the stub never fired.

---

## 7. ⚠️ The token budget is not the binding constraint

A 6.0M-token cache was built from the **fit** corpus (6,000 top1000 chunks,
11,721 windows, **4,204 tokens/s**), split 5.40M train / 0.60M **held out**.
BatchTopK, k=32, layer 25, 1,318 steps, evaluated on held-out tokens only:

| `d_sae` | tokens/feature | alive features | alive % | held-out cosine |
|---|---|---|---|---|
| 1,024 | 5,273 | 79 | 7.71% | 0.9878 |
| 2,048 | 2,637 | 114 | 5.57% | 0.9879 |
| 4,096 | 1,318 | 120 | 2.93% | 0.9879 |
| 8,192 | 659 | 149 | 1.82% | 0.9881 |
| 30,720 | 176 | 154 | 0.50% | 0.9882 |

**A 30× width increase moves live features 79 → 154 and reconstruction not at
all.** Tokens per feature varies 30× across those rows with no effect on either
column. A separate fixed-width budget sweep (10 → 160 tokens/feature) moved the
dead rate only 99.66% → 99.47%.

Two checks confirm it is real:

- **Not a narrow eval set.** Scanning *all* 600,064 held-out tokens gives 106
  alive, against 96 on a 48-window sample. The top 100 features carry **100.0%**
  of all firings.
- **Not the normalisation.** `normalize_activations="expected_average_only_in"`
  changes alive from 95 to 97.

### What it means for H1

At k=32 the SAE reaches 0.988 cosine using ~100 features and then has no
gradient pressure to recruit more. It is **not reconstruction-limited**, so extra
width is inert — and **feature splitting, the entire premise of H1, cannot occur
in this regime.** A 2×–32× ladder would give five SAEs that all use ~100–150
features and are indistinguishable, and the level curve would be flat for
reasons having nothing to do with the ontology.

**So sparsity is the first knob.** That answers design open question 2 ("is it
`d_sae` or `k`?") empirically: it is `k`. Phase B3 sweeps it.

### A retraction

An earlier claim in this session — "tokens bind, width does not" — was measured
on the **training set**, on a narrow 200-chunk slice. The held-out study reverses
it. Neither tokens nor width binds at k=32.

### Never report explained variance for a residual stream

EV stays negative even at cosine 0.988, because it is measured against a
per-dimension-mean baseline and a residual stream has a large shared mean
direction, which makes that baseline very strong. Quote **held-out cosine and
the live-feature count**.

---

## 8. Corpus and cost, settled

- **Fit corpus ceiling is 148M cacheable tokens, not 191M.** Measured with the
  real tokenizer over 1,500 chunks: 1,394 tokens/chunk, 3.98 characters/token →
  190.6M raw; but only 2.11 whole 512-windows survive per chunk, so 1,082
  tokens/chunk are cacheable — **77.6%**, or 147.9M. A full single-layer cache
  of it is **1.11 TB**.
- **Throughput 4,204 tokens/s** (12B, layer 25, one A5000, batch 4, ctx 512),
  confirmed on a 6M-token run. So 50M tokens ≈ 3.3 h and 375 GB per arm.
- The two placement strategies measured **equal** — 4,093 tok/s for
  `truncate_then_place` against 4,246 for `auto`. An earlier "10×" claim was
  false and was corrected before shipping.

---

## 9. What is built

Stages `merge_checkpoint`, `ontology_build`, `ontology_cluster` and
`activation_cache`, plus `keys.py`, `locator.py`, `ontology.py`,
`clustering.py`, the `slurm_sae_1x` launcher, and `tests/sae_ontology/`
(5 files, 112 tests). Full suite green at 1785 passed / 6 skipped.

Verified end to end: chunk → label → character span → cached token position →
SAELens-trained SAE. The `token_index` → `label_spans` join found **43,537
labelled (row, pos) positions**; worked example, chunk `84:0` carries an
`L0:family` span covering 23 cached tokens, first at row 0 position 217.

Not verified: `merge_checkpoint`'s merge path (probe P6, needs an A2 adapter),
and anything about SAE **feature quality** — see §7.

---

## 10. First trained SAEs — a live dictionary, and counts that need a null

> ⚠️ **Read section 10.5 before quoting anything in this section.** The counts
> below were taken without a null control. When one was added on 2026-08-17 it
> reproduced most of them. The dead-feature finding stands; the
> "features detect CI concepts" reading does not, at population level.

### The collapse was a config bug, not a property of the data

Sections 7 and 8 concluded that the SAE saturates with ~100 live features and
that width is inert. **Both were artifacts of one setting.** SAELens counts a
feature dead only after `dead_feature_window` steps (default **1000**), and every
run in this session trained for **1,318 steps** — so the AuxK revival loss
essentially never engaged.

| run | steps | `dead_feature_window` | alive | alive % |
|---|---|---|---|---|
| baseline | 1,318 | 1000 | 136 | 1.66% |
| **long** | **9,765** | **200** | **7,971 / 8,192** | **97.3%** |

So the earlier "sparsity is the binding constraint" reading is **retracted**.
The binding constraint was training length relative to the dead-feature window.

### What the features detect

An 8,192-feature BatchTopK SAE (k=32, layer 25, 40M training tokens over the
5.4M-token fit cache) was applied to a 1.21M-token probe cache built from the
1,135 top100 chunks that carry ontology labels. Each feature's **top-64
activations** were read against the ontology — a feature's meaning lives at its
peak, not across its whole support.

| Level | Features with >= 50% of top activations on one label | Distinct labels covered |
|---|---|---|
| L0 sphere | 1,993 | 3 |
| L1 context | 108 | 4 |
| **L3 flow slot** | **80** | **9** |
| L2 norm | 1 | 1 |

**The strongest result is at the transmission-principle level** — the core CI
construct. Distinct features separate distinct principles:

| Feature | Principle | Share of top-64 | Base rate | Lift |
|---|---|---|---|---|
| 6337 | **confidentiality** | 74% | 3.2% | 23x |
| 7417 | **public record** | 71% | 1.0% | 69x |
| 6547 | **discretion** | 82% | 5.7% | 14x |
| 6491 | state mandate | 78% | 0.7% | 118x |

The text is checkable. Feature **6337 (confidentiality)** peaks on
*"she would no longer **conceal** from her his share in Lydia's marriage"* and
*"made her equally **avoid** the name of his friend"* — both are acts of
withholding. Feature **7417 (public record)** peaks on dates inside archival
citations: *"in the year 17**7**9 was disinterred"*, *"prior to the year of our
Lord 177**5**"*, *"in the year 180**7** totally lost off the Azores"*.

At the context level, 100 features concentrate on `social etiquette` (best 71%,
lift 12x) and their peaks are drawing-room scenes — calls, introductions,
invitations. `family` (5 features, lift 18x) and `social propriety` (3, lift 20x)
separate from it.

### 10.5 ⚠️ The null control, added 2026-08-17

Every count above answers "how many features concentrate on one label?" without
answering "how many would, anyway?". Two nulls now do that. Both keep the SAE,
the features and every label base rate exactly as they are, and break only the
link between a feature and the position it fires on:

- **global rotation** — move every top activation forward through the corpus by
  a constant offset.
- **within-book rotation** — move it to another window OF THE SAME BOOK. This is
  the sharper one, and it is the same shape of null the grounding and
  gold-validity analyses in this project already use.

Re-scoring the same 8,192-feature SAE, same probe cache, three offsets each:

| gate | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| share >= 0.5, lift >= 2 | 1993 (**2089**) | 108 (**103**) | 1 (**0**) | 80 (**77**) |
| share >= 0.7, lift >= 5 | 159 (**164**) | 1 (**4**) | 0 (**0**) | 7 (**4**) |
| share >= 0.8, lift >= 10 | 0 (**0**) | 0 (**2**) | 0 (**0**) | 2 (**2**) |

Null in bold, within-book, mean of three offsets. **At the loose gate the null
matches or beats the observed count at every level; at the strict gate both are
zero.** So the headline table above measures how common a label is, not what a
feature detects.

A per-feature binomial test with Benjamini-Hochberg at FDR 0.01 — much better
powered than a gate, because it can tell 8 hits out of 16 from 47 out of 64 —
gives a small but consistent excess instead:

| | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| bound features | 33 | 153 | 559 | 1036 |
| within-book null | 21 | 115 | 475 | 826 |

Observed exceeds the null at every level, by 20-33%. That is a real signal and
it is a weak one. Two things it is NOT explained by:

- **Passage detectors.** A feature's top-64 activations span a median of
  **10 distinct books**; 4,680 of 4,681 span at least three. These are not
  one-passage features.
- **Dead features.** 97.3% of the dictionary is alive.

The named examples (6337 confidentiality, 7417 public record, 6547 discretion)
are still the strongest individual features and their text still reads correctly.
What changed is the claim around them: they are a handful of features, not a
population effect, and a handful is what a null of this size can also produce.

**What this asks of the ladder.** The observed-minus-null excess at each level
is now the H1 readout, and the gate to quote it at is share >= 0.8, lift >= 10,
where the null is near zero. The tooling is
`scripts/sae_ontology/interpret_top_activations.py`.

> ⚠️ **Superseded 2026-08-17.** Measured across the ladder, that strict gate
> returns **zero at every width and every level**, so it ranks nothing. The
> headline statistic is the per-feature binomial at FDR 0.01, and
> `summarise_ladder.py` defaults to it. See
> [2026-08-17_width_ladder.md](2026-08-17_width_ladder.md) §7.2.

### What is NOT established

- **Individual norms (L2) are not detected.** One feature clears the bar and its
  peaks are whitespace runs inside *"MR. WILDE,     REPAIRER OF REPUTATIONS"* —
  an artifact, not a norm.
- **Severe label imbalance.** 1,965 of 1,993 L0 features map to `social`, and
  100 of 108 L1 features to `social etiquette`. Nineteenth-century fiction is
  overwhelmingly social, so most features look social because most text is.
- **Some peaks are function words or subword fragments** (` in`, `,`, `ley`),
  which is what an SAE trained on 40M tokens looks like — still one to two
  orders below published recipes.
- **`state mandate` is not supported by its own text** despite a 118x lift.
- **One width only.** H1's ladder is still untested: everything here is
  `d_sae` = 8,192.
- **The population-level mapping.** See section 10.5: against a null the counts
  in the table above are chance, and the per-feature test leaves an excess of
  only 20-33%.

### The metric lessons, both the hard way

- **Never score against raw activations.** `cos(x, dataset mean)` is **0.9804**
  on this residual stream, so any reconstruction scores ~0.98 for free. Explained
  variance stays negative at cosine 0.988 for the same reason.
- **F1 is wrong for sparse-feature-vs-span-label.** A norm span is ~30 tokens and
  a feature fires on one or two, so token-level precision caps at **0.23** and
  F1 ranks everything near zero. Use top-activation share and lift.
- **`save_inference_model` does not reproduce BatchTopK sparsity.** The loaded
  SAE returned every feature positive on every token (1.21M firings each); the
  training object gave exactly L0 = k. Impose top-k explicitly when scoring a
  loaded SAE.
- **A share and a lift are not a result without a null.** Section 10.5. This one
  cost a published-in-chat claim, and it was the fourth metric in a row on this
  dagspace that looked convincing and measured the corpus rather than the model.

## 11. Open

- ~~**The width ladder at a fixed step count**~~ — **DONE 2026-08-17, and H1 is
  NOT supported**: see [2026-08-17_width_ladder.md](2026-08-17_width_ladder.md)
  §7. Width buys lexical features, not ontology descent. Every width and `k`
  conclusion in sections 7-8 predates the dead-feature-window fix and stays void;
  the `k` question in particular has still never been swept against a live
  dictionary.
- **Phase B5** — [2026-08-19_span_survival.md](2026-08-19_span_survival.md).
  The normative signal survives the k=32 bottleneck but the dense residual
  carries more of it than any code. Span caches built; span SAEs not trained.
- **P6** — confirm the three A2 adapters load onto the stock 12B.
- The `L1:other` tail (2.8% of L1 spans) is still unassigned.
- Packing chunks end to end would recover the 22.4% of tokens dropped as partial
  windows. Not worth doing while the 148M ceiling is not binding.
