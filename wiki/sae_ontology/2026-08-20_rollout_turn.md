# 2026-08-20 — the corpus was the problem: turning to rollouts

Status: **MEASURED 2026-08-21.** ⚠️ The result is not the one the direction predicted: the deep-layer gain comes from the CI **task framing**, not from generating the argument (§6). Original status line:
the R1 smoke run PASSED (job 353252, §5b) and the full 1,135-chunk run is queued as **354627**; 351210 and 124792 both died on environment traps first (§5). Sections 1-4 are reasoning and design;
section 6 is the only place a number will go.

Companion change the same day: the **L0 "sphere" level was removed** from the
ontology. See [README.md](README.md) §2.

---

## 1. The challenge that started it

> "I am not convinced we should be using the original prose as the dataset. It
> seems like the idea is to use data you expect would induce activations across
> many neurons. The prose is not that data."

This is right, and it names the thing four separate measurements had been
circling without stating.

An SAE learns a dictionary over the activation distribution it is fed. A feature
exists for a direction only if that direction earns one of the `d_sae` slots
against the reconstruction loss. **The training corpus decides what the
dictionary can possibly contain.** So the criterion for a corpus is not "does
the concept appear" but "does the concept take a large enough share of the
variance to be worth a slot".

Prose fails that test, and this dagspace already measured it four times:

| measurement | what it said |
|---|---|
| width ladder §7.2 | L2 flat at 1.10-1.15x null at EVERY width |
| judge §7.3 | ~96% surface/lexical features, **zero** naming a rule |
| span survival | the k=32 code keeps the signal, but the dense residual keeps MORE |
| layer sweep | peak at layers 0-2, decaying with depth; layer 25 ties the bare token embeddings on `L3:tp` and is WORSE on `L1` |

The signal is present — every probe beats its shuffled refit — but it is weak
and it is not what the reconstruction loss cares about.

One correction to the framing, because it changes what to fix: the criterion is
**not** "induces activations across many neurons". Magnitude is not the issue.
Share of variance is.

---

## 2. ⚠️ The obvious fix is circular, and would have wasted the phase

The natural next step from that diagnosis is to build the corpus out of the
structured artefacts themselves — the contexts, the `norms_invoked` values, the
transmission principles, the extracted flow tuples. **Do not do this.** Four
reasons, in order of how badly each one bites:

1. **You would autoencode the strings, not the concepts.** What enters the SAE
   is the layer-25 activation *on the input*. Feed it
   `transmission principle: confidentiality` and you cache the model's
   representation of that short artificial string.
2. **It is circular.** The evaluation asks "does a feature fire on
   `confidentiality` spans?". If the label generated the activation, the answer
   is yes by construction — a token detector, dressed as a finding. That is a
   weaker version of the ~96%-lexical result, not a fix for it.
3. **The probe that defines H1 could not run.** H1 is a claim about the model's
   representation while it processes text. A dictionary fit only on ontology
   strings is out of distribution the moment it sees a novel passage.
4. **The scale is wrong by three orders of magnitude.** 110 contexts + 799 norm
   clusters + 1,221 flow slots + 24 principles is roughly **10^5 tokens**. The
   ladder used 16M and the SAE literature uses 10^8-10^9. A 2,048-wide
   dictionary on 10^5 tokens memorises.

---

## 3. The two versions that do work, and which one was chosen

**(a) Reweight the prose mix toward normative density.** Use the extractions to
choose *which prose* to train on. The labels never enter the input, so there is
no circularity. ⚠️ Temper the payoff first: from the `L3:tp` spans (5,988 spans,
mean 40.6 tokens, over 1,135 chunks ≈ 1.23M tokens) labelled spans are already
roughly **20% of tokens** in labelled chunks, so upsampling buys maybe 3-5x, not
100x. Measure the base rate before spending a run on it.

**(b) Change the TASK, not the text — rollouts. ← CHOSEN.** Reading a novel, the
model does next-token work over words; it never needs to represent a norm, and
the layer sweep shows depth *eroding* what the input embeddings already had.
Emitting an appropriateness verdict is different: the norm is causally required
for the output.

This **is** the structured-artefact idea, in the form that survives. The flow
tuples do go in. They go in as the **input to a decision**, not as strings to be
autoencoded.

> ⚠️ **The evaluated field must never appear in the prompt.** If the prompt said
> `transmission_principle: confidentiality`, a feature firing on it is a token
> detector again. The `ci_extraction` prompt asks the model to *produce* the
> principle and the verdict, and the gold label comes from the ontology's own
> extraction of the same chunk. Neither is given.

**What (b) costs.** It changes what H1 means — the claim becomes "an SAE on a
model *deciding* CI cases has features for individual norms", not "an SAE on a
model *reading fiction* has them". The paper's story is about extracting
normative structure from fiction, so this is a scope change made on purpose.

---

## 4. ⚠️ Why the prose control is mandatory

The tempting comparison is rollout macro-F1 against the span-level **0.174** from
[2026-08-19_span_survival.md](2026-08-19_span_survival.md). **That comparison is
invalid**, and it is the same error that cost this dagspace the 0.195 figure.

A gold `L3:tp` span is one principle over ~25 tokens. A rollout covers a whole
chunk, and a chunk carries a mean of **3.4 distinct principles** — only **47 of
1,063** chunks carry exactly one. A chunk-level label is a blurrier target, so
its macro-F1 is not on the same scale.

So `rollout_layer_probe.py` scores controls at the **same granularity**: same
modal label, same books, same leave-one-book-out folds, same classifier, same
records in the same order. `gather_records()` is shared by every mode so they
cannot drift.

### ⚠️ Two controls, because the obvious one is not tight enough

A first version compared `rollout` (pool the completion) against `prose` (pool
the raw chunk). That gap is **not purely reading-vs-deciding**. A completion
token attends to the whole chunk, because the chunk sits in its prompt. Under
causal masking an early `prose` token has seen almost nothing. So part of any
rollout advantage would be **context ACCESS**, not the task.

| mode | pooled slice | what it controls |
|---|---|---|
| `rollout` | the completion | the model **arguing** |
| **`prompt`** | the prompt of the **SAME sequence** | **TIGHT** — same forward pass, same chat template, same context length; only the pooled slice differs |
| `prose` | the raw chunk, no chat template | **LOOSE** — but it is what every earlier prose measurement used, so it ties the new numbers to the old |

`prompt` is the control the reading should rest on. `prose` is kept for
continuity with the ladder and the layer sweep.

⚠️ **The SLOPE is the signature, not the level.** Prose peaks at layers 0-2 at
both ontology levels, which is the shape of lexical semantics. A representation
that is *built* rather than read off should strengthen with depth. The probe
prints a `depth_trend` per mode for exactly this reason.

Class balance at 10 classes over 1,063 chunks: `social_obligation` 365,
`discretion` 326, `confidentiality` 103, then a tail down to `consent` 20.

### The second confound, reported not hidden

A prose record pools ~1,277 tokens; a rollout pools however many the model wrote.
Those are not equally noisy means. The probe prints the ratio and warns when it
leaves [0.5, 2.0]:

- a rollout **win** despite pooling fewer tokens is **conservative**;
- a rollout **loss** is **confounded** and needs a length-matched prose control
  before it means anything.

---

## 5. What is built

| stage | script | state |
|---|---|---|
| R1 generate | `rollout_generate.py` (+`.sub`) | written 08-17, **first real run queued as 353252** |
| R2 activation cache | `rollout_activation_cache.py` | written 08-17, never run |
| R3 labels | `rollout_labels.py` | written 08-17, never run |
| **the feasibility probe** | **`rollout_layer_probe.py`** | **new 08-20** |
| input staging | `stage_rollout_inputs.sh` | new 08-20 |

### ⚠️ Two environment traps R1 hit, in order

**1. `/scratch` is node-local** (job 124792, 08-17, died in 20 s).
`FileNotFoundError: /scratch/mwf62/sae_ontology/phase_b/probe_chunks_labelled.parquet`.
R1 needs a 48 GB card, which is a different node from the one the phase-B DAG
ran on. Fixed by staging the three phase-B inputs to
`/share/.../outputs/sae_rollouts/inputs/` and repointing the defaults;
`stage_rollout_inputs.sh` does the copy and fails loudly on the wrong node.

**2. flashinfer's JIT kernel needs `GLIBCXX_3.4.32`** (job 351210, 08-20, died
after ~4 min of engine startup):

```
Failed to load .../flashinfer/0.6.13/86/cached_ops/sampling/sampling.so
/share/apps/software/anaconda3/bin/../lib/libstdc++.so.6:
version `GLIBCXX_3.4.32' not found
```

The cu129 venv's **base interpreter is anaconda**
(`pyvenv.cfg: home=/share/apps/software/anaconda3/bin`), so the venv python's
RUNPATH resolves anaconda's `libstdc++`, which tops out at **3.4.29**. This is
the same GLIBCXX wall `server.env` records for torchcodec, reached by a
different road.

⚠️ **Why no earlier vLLM stage hit it:** flashinfer JIT-compiled that `.so`
*during* the failing job (file timestamp 23:22 the same evening). It did not
exist before, so no prior run could have tripped over it.

Fix, in `rollout_generate.sub`: `LD_PRELOAD` the **system** `libstdc++`
(3.4.33, backward compatible). ⚠️ Do **not** prepend `/usr/lib/x86_64-linux-gnu`
to `LD_LIBRARY_PATH` instead — `server.env` is explicit that a general lib dir
there can shadow CUDA/torch libs. Preloading one library shadows one library.
Same shape as the glib preload in `project_cu129_aux_package_build`.

⚠️ **This fix is scoped to one `.sub` on purpose.** It arguably belongs in
`scripts/ops/activate_stage_venv.sh`, since any stage that triggers a fresh
flashinfer JIT can hit it — but that file feeds 15 launchers and 34 run
scripts. Promote it there only when a second stage hits the same wall, and not
while unrelated jobs are running.

R2/R3 are for training an SAE on rollouts. **They are deliberately not the next
step** — `rollout_layer_probe.py` is, because it decides whether an SAE on
rollouts is worth fitting at all, for about one GPU-hour after generation.

```bash
V=/share/ju/matt/normative-simulacra/.venv-vllm025cu129/bin/python
P=scripts/sae_ontology/rollout_layer_probe.py
O=/scratch/$USER/sae_rollout_probe
$V $P build --mode rollout --layers "0,1,3,5,9,13,17,21,25" --out $O
$V $P build --mode prompt  --layers "0,1,3,5,9,13,17,21,25" --out $O
$V $P build --mode prose   --layers "0,1,3,5,9,13,17,21,25" --out $O
$V $P probe --out $O
```

---

## 5b. What R1 produced (smoke 353252, full run 354627)

**Full run (354627): 1,135 rollouts, 1,135 unique chunks, `finish_reason`
`stop` on ALL of them** — no truncation at `max_tokens=2048` — and **99.5%
(1,129/1,135) parsed a non-empty flow list**, for 5,092 flows. Median completion
3,279 chars, max 4,912.

The smoke (353252, 8 chunks) measured completions at 751-907 tokens against a
1,255-token median prose chunk, so the **pooled ratio is ~0.65** and the length
confound of §4 does not fire.

⚠️ **Two things the smoke exposed, both about R3 and NEITHER affecting the
feasibility probe** (which labels from the ontology's gold `L3:tp`, not from the
model's own output). Both are re-measured on the **full 1,135-rollout run**
below, and one of the smoke readings did not survive that.

### R3 blocker: the model's own principle is free text, and it names an ACT

Full run: **5,092 flows, 2,966 distinct `transmission_principle` strings,
1.72 mentions per label, 83.9% singletons.** Only **18 labels reach 20
mentions**, covering **19.6% of flows** — so `rollout_labels.py --min-mentions
20` would discard four fifths of the data. This is the same pathology that
forced clustering on L2 (1.00 mentions/label) and `L3:attr`.

⚠️ **Only 2.0% of the strings match a gold top-10 principle exactly.** The
reason is visible in the head of the distribution — 10 of the top 15 are
`<modifier> disclosure`:

| rank | label | n |
|---|---|---|
| 1 | disclosure | 236 |
| 2 | public disclosure | 139 |
| 3 | confidentiality | 90 |
| 4 | concealment | 67 |
| 5 | self-disclosure | 58 |
| 6 | direct disclosure | 58 |
| 7 | full disclosure | 48 |

**The model names the ACT; the ontology names the NORM.** Gold's vocabulary is
`social_obligation`, `discretion`, `confidentiality`, `propriety`,
`public_record` — rules that govern a flow. The model answers "what kind of
disclosure is this?" instead. That is a **construct difference, not noise**, and
it is the same shape as the gold-validity defect recorded for R-DIRECT
(`project_gold_validity_defect`: kappa 0.05 against the teacher, but a
within-book shuffle null says the disagreement is structured).

So `RTP:` needs an embedding cluster pass or a mapping onto the gold 24 before
it is a usable label family. **`GTP:` (the ontology's own label) is unaffected,
which is what the feasibility probe uses.**

### ⚠️ Correction: `appropriateness` is skewed, NOT degenerate

The smoke reported **0 `inappropriate`** over 36 flows and I recorded that as a
near-degenerate label family. **The full run refutes it**: 4,476 `appropriate`
(87.9%), **380 `inappropriate` (7.5%)**, 236 `ambiguous` (4.6%). Imbalanced, and
usable. The smoke reading was a 36-flow artifact — which is the whole reason the
smoke number was re-measured rather than carried forward.

---

## 6. Result — ⚠️ it is the TASK FRAMING, not the generation

**Measured 2026-08-21.** Three conditions, 1,063 records, identical labels,
books, folds and classifier. `L3:tp` chunk-modal, 10 classes.

| layer | `prose` (raw chunk) | `prompt` (chunk + CI instruction) | `rollout` (the model's argument) |
|---|---|---|---|
| 0 | 0.1479 | 0.1528 | 0.1845 |
| 1 | 0.1388 | 0.1412 | 0.1839 |
| 3 | 0.1510 | 0.1399 | 0.1720 |
| 5 | 0.1210 | 0.1406 | 0.1645 |
| 9 | 0.1407 | 0.1552 | 0.1955 |
| 13 | 0.1539 | 0.1599 | 0.2257 |
| 17 | 0.1417 | 0.1907 | **0.2354** |
| 21 | 0.1652 | 0.2201 | 0.2232 |
| 25 | 0.1543 | **0.2273** | 0.2338 |
| **depth trend 0 → 25** | **+0.006** | **+0.075** | **+0.049** |

All differences below are **paired bootstraps** (2,000 draws, records resampled
once per draw and both conditions scored on the same resample). Marginal
interval overlap is NOT the test — the conditions share records, so their errors
are correlated.

### 6.1 The headline

**Depth becomes informative when the model is put in the CI task. Generating the
argument adds almost nothing on top of that.**

| paired comparison | layers 0-13 | layer 17 | layer 21 | layer 25 |
|---|---|---|---|---|
| `rollout` − `prompt` | +0.03 to +0.07, mostly SIG | +0.045 SIG | **+0.003 ns** | **+0.007 ns** |
| `prompt` − `prose` | ns everywhere | +0.049 SIG | +0.055 SIG | **+0.073 SIG** |
| `prompt` − `prompt@0` | ns | +0.038 SIG | +0.067 SIG | **+0.075 SIG** |
| `rollout` − `rollout@0` | ns to layer 9 | +0.051 SIG | +0.039 SIG | +0.049 SIG |

At layers 21 and 25 a full generated argument is **statistically
indistinguishable** from simply reading the same chunk with the CI instruction
in context. The whole deep-layer gain is carried by `prompt` − `prose`.

⚠️ This is a **correction to the first reading of this run.** Comparing
`rollout` against `prose` alone showed rollout winning at 8 of 9 layers and
suggested "deciding builds the representation". It does not follow: `prompt`
also beats `prose` at depth, by about as much, without generating anything.

### 6.2 What the rollout advantage at SHALLOW layers actually is

`rollout` − `prompt` is significant at layer 0 (**+0.032**). Layer 0 is the
input embeddings, so at that layer the rollout representation is essentially a
bag of the **model's own words** — and the model wrote about the passage. That
is lexical leakage from the completion, exactly the confound §4 warned about,
and it is priced in at layer 0 by construction. It is not a representation.

### 6.3 ⚠️ This partly rehabilitates layer 25

[2026-08-20_layer_sweep.md](2026-08-20_layer_sweep.md) concluded "no layer is a
good one" — measured on **raw prose**. Under task framing the ordering flips:
`prompt` and `rollout` both peak at **21-25**, and `prose` stays flat. So the
sweep's verdict should be read as **conditional on the corpus, not a property of
the model**. The original hook choice was not wrong; the corpus it was measured
on was.

⚠️ The two are not on one scale — the sweep scored span-level `L3:tp`, this
scores chunk-modal — so compare SHAPES, not levels. The shapes are consistent:
`prose` here reproduces the sweep's flat/shallow profile (+0.006).

### 6.4 What this changes about the next build

**Do not fit the SAE on generated rollouts. Fit it on prompted forward passes.**

- Same deep-layer signal, no generation: a forward pass instead of ~820
  generated tokens per chunk.
- It **scales to the full 90-book fit corpus**, which rollouts do not — R1 cost
  a GPU-hour for 1,135 chunks.
- It sidesteps the R3 blocker in §5b entirely: no `RTP:` free-text labels to
  cluster, because gold `L3:tp` labels the source chunk directly.

⚠️ Keep a rollout arm, small, at layers 13-17, where `rollout` − `prompt` IS
significant (+0.066 at 13, +0.045 at 17). Something real happens there. But it
is not what the deep-layer story rests on.

---

## 6.5 The build that follows — `build_prompted_cache.py`

New 2026-08-21. One forward pass per chunk with the CI instruction in context,
hooking **layer 25**, caching **chunk positions only**.

**Why chunk positions only.** The instruction is a constant PREFIX, so under
causal masking its activations are bit-identical for every chunk in the corpus.
Caching them would hand the SAE a large block of exactly repeated vectors to
spend features on. The script **asserts** the rendered prefix is constant rather
than trusting the argument, and raises if it is not. Measured share: **~77-79%
of forwarded tokens are chunk positions**; the rest is the dropped instruction.

**Why the labels still join.** `token_index.parquet` records `char_start` /
`char_end` **into the chunk text**, not into the rendered prompt, and
`chunk_key` is the real composite key. Verified on 24 chunks: the fast
tokenizer's offsets round-trip against the chunk text with **0 / 1,371
mismatches** and full coverage (char 0 → 5,948 of 5,948), and phase-B
`label_spans` finds **30,993 labelled (row, pos) positions across 701 spans**.
So `interpret_top_activations.py` runs unmodified.

| split | sequences | cached positions | rows | forward | role |
|---|---|---|---|---|---|
| `probe` | 1,135 | 1,583,118 | 3,092 | 623 s | interpretation, against gold `L3:tp` |
| `hold` | 978 | 1,386,088 | 2,707 | 479 s | the held-out reconstruction number |
| `train` | 14,893 | **20,709,640** | ~40,450 | ~1.9 h | fits the SAEs |

At 20,000 steps x 4,096 tokens the train split is **4.0 epochs**, against the
prose ladder's 5.1 — comparable, so a fixed-step ladder stays a fair contrast.

**The join is verified at full scale.** All **1,135 of 1,135** labelled chunks
appear in the probe `token_index`, carrying **1,222,758 labelled (row, pos)
positions** — L1 456,140 / L2 145,662 / L3 620,956. Only **4** chunks were
dropped corpus-wide, all for exceeding `--max-len`; none failed to locate.

`train`/`hold` use the SAME `HOLDOUT_STRIDE = 10` book split as
`build_ladder_cache.py`, so a prompted arm is comparable to its prose
counterpart arm for arm.

**Boundary tokens.** A token can cover the end of the instruction and the start
of the chunk at once; it has no clean chunk-relative span, so it is dropped —
and **counted**, because this dagspace does not drop silently. Measured on the
train split with the real Gemma tokenizer: **`boundary_dropped: 0`**. The
concern is real in principle and empty in practice here, which is why it is a
counter rather than an assumption. ⚠️ The `probe` and `hold` stats predate the
counter, so it is absent from their JSON; the keep rule was unchanged, so their
cached data is identical.

### ⚠️ Two traps this build had to avoid

1. **Do not accumulate activations and pack afterwards.** The train split is
   ~18.6M cached positions; at 3,840 float16 dims that is **~143 GB** held in
   RAM on a 251 GB shared node. Positions now drain into fixed-width rows as
   soon as `ctx` exist and flush to a shard every `shard_rows`, so live
   activation memory is bounded by one shard. `token_index` is built
   **columnar** for the same reason — 18.6M dicts costs several GB by itself.
2. **The staged phase-B labels still carried L0.** `label_spans.parquet` and
   `ontology.parquet` on `/scratch` predate the sphere removal, and
   `interpret_top_activations.py` reads its levels **out of the ontology file**
   — so an unfiltered copy would have put spheres straight back into a results
   table. 9,989 L0 label spans and 13 L0 labels dropped;
   `stage_rollout_inputs.sh` now does this on every stage.

---

## 7. What this does not settle

- Only `L3:tp`. `L1` and `L2` are untouched, and **L2 is the level H1 is about**.
- Only the **instruct** arm. The SFT and GRPO checkpoints are the interesting
  comparison and the harness now makes them cheap.
- The **10-book labelled ceiling** is unchanged and still caps every conclusion
  this dagspace can reach ([2026-08-17_width_ladder.md](2026-08-17_width_ladder.md) §7.6).
- `k` (the still-void phase B3) is untouched.

---

Related: [2026-08-20_layer_sweep.md](2026-08-20_layer_sweep.md) (the evidence
that motivated this), [2026-08-19_span_survival.md](2026-08-19_span_survival.md)
(the 0.174 that must NOT be compared against),
[2026-08-17_width_ladder.md](2026-08-17_width_ladder.md), [README.md](README.md).
