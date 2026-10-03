# 2026-08-17 — phase B4: more tokens, and the width ladder at a fixed step count

Status: **DONE for three widths (512, 2,048, 8,192); the 32,768 arms were cut.**
Design and method were written down before the first arm trained; section 7 holds the results.

> ⚠️ **The ontology `L0` rows below are HISTORICAL.** The L0 "sphere" level was
> **removed 2026-08-20** — contextual integrity defines no stratum coarser than
> the context, so L1 is now the root of the ladder. The rows stay because this
> is a dated record of what was measured on the day. **The reading taken on this
> page does not rest on L0** — H1 is judged on L1 against L2. Note though that
> the sphere column carried the *largest* excess (2.09x at width 2,048), read at
> the time as spheres being coarse and easy to hit. That column is now gone.
>
> ⚠️ **`L0` on this page has a SECOND, unrelated meaning.** In §7.1 and §4 it
> is the SAE sparsity norm — the number of active features, fixed at 32 by
> `k`. That usage is standard and stays. See [README.md](README.md) §2.

> ⚠️ **One number in section 7.4 is superseded.** The span-pooled probe figure of
> 0.195 rests on 301 test spans; a leave-one-book-out refit puts it at **0.174**
> and reverses the ranking it implied. See 7.4 and
> [2026-08-19_span_survival.md](2026-08-19_span_survival.md) §3.

This is the first run that actually tests H1 of [README.md](README.md): a narrow
dictionary should bind features to **contexts** (L1), a wide one to individual
**norms** (L2). Nothing before it did. The ladder in
[2026-08-16_phase_a_b_findings.md](2026-08-16_phase_a_b_findings.md) sections 7-8
ran at 1,318 steps against a `dead_feature_window` of 1000, so 98% of every
dictionary was dead and the comparison was between two absences.

---

## 1. What changed against the 2026-08-16 run

| | 08-16 | 08-17 |
|---|---|---|
| unique training tokens | 5.4M | **16.0M** (90 books of top100) |
| held-out split | every 12th row | **10 whole books**, unseen |
| steps per arm | 1,318 (and one 9,765) | **20,000**, equal across widths |
| `dead_feature_window` | 1000 (never engaged) | **200** |
| widths | 1024-30720, all collapsed | 512 / 2,048 / 8,192 / 32,768 |
| budget control | none | 32,768 at 40,000 steps |
| null control | **none** | within-book rotation, 3 offsets |

Two of those matter more than the rest.

**A book-level held-out split.** Rows are 512-token windows of the same chunk, so
a row-level split puts neighbouring sentences of one passage on both sides and
the held-out number flatters itself. Ten whole books are held out instead.

Both caches were built on 2026-08-17, one A5000, at **4,100-4,256 tokens/s**:

| split | books | chunks | rows | tokens | on disk |
|---|---|---|---|---|---|
| train | 90 | 14,897 | 31,264 | **16,007,168** | 115 GB |
| hold | 10 | 978 | 2,131 | 1,091,072 | 3.8 GB |

At 20,000 steps that is 5.1 epochs over the train cache, against ~7 over a
5.4M-token cache before.

**A fixed step count.** H1 is about width, so width is the only thing allowed to
move. That does hand the wide arms fewer tokens per feature — 2,500 at 32,768
against 160,000 at 512 — which could read as "wide dictionaries are worse" when
they are only younger. The `w32768_x2` arm is the control for exactly that: same
width, twice the steps. If the wide arm's numbers move with the extra budget, the
ladder is measuring training budget, not width.

---

## 2. ⚠️ The null, and why the previous result needed one

Section 10.5 of the 08-16 note has the full account. In short: counting features
whose top activations concentrate on one ontology label produced 1,993 at L0 and
108 at L1 — and a rotation control produced 2,089 and 103. The count was
measuring how common a label is.

Two nulls are now standard for this dagspace. Both keep the SAE, its features,
and every label base rate exactly as they are, and break only the link between a
feature and the position it fires on:

- **global rotation** — move every top activation forward through the corpus by a
  constant offset.
- **within-book rotation** (default) — move it to another window of the SAME
  book. Sharper, because it also holds each feature's book distribution fixed, so
  a feature cannot score by living in a book whose labels happen to be uniform.
  It is the same shape of null as the grounding and gold-validity analyses.

Two more guards came with them:

- **A per-feature binomial test**, Benjamini-Hochberg at FDR 0.01, replacing the
  share/lift gate as the headline statistic. A gate cannot tell 8 hits out of 16
  labelled positions from 47 out of 64; the binomial tail can.
- **A book-spread floor.** A feature must appear in at least 3 distinct books
  among its top-64 to be counted. A feature confined to one passage detects a
  passage, not a concept. (On the 08-16 SAE the median was 10 books, so this
  filter costs almost nothing — but it has to be checked, not assumed.)

**The H1 readout is therefore observed-minus-null bound features per 1,000
dictionary entries, at each ontology level.** Dividing by `d_sae` is what stops a
wider dictionary winning by being wider.

---

## 3. The arms

`k` is fixed at 32 across every arm, so L0 is constant and a change in what
features detect cannot be a change in how many fire.

| tag | `d_sae` | steps | tokens | tokens/feature |
|---|---|---|---|---|
| `w00512` | 512 | 20,000 | 81.9M | 160,000 |
| `w02048` | 2,048 | 20,000 | 81.9M | 40,000 |
| `w08192` | 8,192 | 20,000 | 81.9M | 10,000 |
| `w32768` | 32,768 | 20,000 | 81.9M | 2,500 |
| `w32768_x2` | 32,768 | 40,000 | 163.8M | 5,000 |

Every arm is interpreted on the SAME 1.21M-token probe cache over the 1,135
labelled chunks, so the label side is identical and only the dictionary moves.

### What each outcome would mean

- **L2 excess rises with width while L1 excess falls** — H1 holds. The ontology
  descends as the dictionary widens.
- **Both rise together** — width buys resolution but not descent; the levels are
  not competing for the same features.
- **Neither moves above the null at any width** — the residual stream at layer 25
  does not carry the ontology in a form a BatchTopK SAE recovers, and the next
  move is the hook layer or the labels, not the width.
- **`w32768_x2` differs from `w32768`** — the ladder is confounded by training
  budget and the fixed-step design has to be reported as such.

---

## 4. ⚠️ Everything runs on one node

`/scratch` is node-local (`/dev/mapper/VG00-scratch`), so a SLURM job on another
node cannot see the cache. The whole run is serial on the node that holds
`/scratch/$USER/sae_ladder` — one A5000, ~17 hours end to end. Do not submit
these stages through `slurm_sae_1x` until the cache lives somewhere shared.

Two venvs, on purpose: Gemma-4 loads only in `.venv-vllm025cu129`, and SAELens
cannot co-exist with the vLLM stack there.

```bash
nohup scripts/sae_ontology/run_width_ladder.sh > logs/sae_width_ladder.log 2>&1 &
```

---

## 5. Where things live

Nothing that matters stays in a session scratchpad any more.

| what | path |
|---|---|
| ontology, label spans, cluster map (phase B2) | `/scratch/$USER/sae_ontology/phase_b/` |
| labelled probe chunks | `/scratch/$USER/sae_ontology/phase_b/probe_chunks_labelled.parquet` |
| probe activation cache, 1.21M tokens | `/scratch/$USER/sae_probe/` |
| ladder caches, train and hold | `/scratch/$USER/sae_ladder/{train,hold}/` |
| trained SAEs + `ladder.json` | `/scratch/$USER/sae_ladder/runs/` |
| per-arm interpretation | `/scratch/$USER/sae_ladder/interpret/<tag>/` |
| judge input + scored output | `/scratch/$USER/sae_ladder/judge/` |
| linear-probe results | `/scratch/$USER/sae_ladder/probe/` |
| span caches, train and probe (phase B5) | `/scratch/$USER/sae_span/{train,probe}/` |
| span survival result + pooled reps | `/scratch/$USER/sae_ladder/span/` |
| the 08-16 SAE (8,192, 40M tokens) | `/scratch/$USER/sae_budget/sweep/L1_long/sae` |

Scripts, all in `scripts/sae_ontology/`:

| script | venv | what |
|---|---|---|
| `build_ladder_cache.py` | vllm025cu129 | the train/hold activation caches |
| `train_width_ladder.py` | sae-cu129 | the arms in section 3 |
| `interpret_top_activations.py` | sae-cu129 | top activations, nulls, FDR |
| `summarise_ladder.py` | sae-cu129 | the one table that answers H1 |
| `probe_linear_decodability.py` | sae-cu129 | the ceiling control (section 6) |
| `export_feature_snippets.py` | sae-cu129 | judge input: marked snippets, no GPU |
| `judge_features.py` | vllm025cu129 | explain -> detect -> shuffle -> abstraction |
| `run_width_ladder.sh` | both | the three phases in order |
| `build_span_cache.py` | sae-cu129 | pool a token cache into spans, no GPU (B5) |
| `span_signal_survival.py` | sae-cu129 | does the signal survive the dictionary? (B5) |

`interpret_top_activations.py --reuse` re-scores from a previous run's saved
`top_val.npy` / `top_pos.npy` and needs no GPU, which is how the nulls above were
added to a finished run in seconds.

---

## 6. The ceiling control

A null ladder has two readings, and they call for opposite next moves:

1. the residual stream at layer 25 does not carry the ontology, or
2. it carries it and a BatchTopK SAE does not recover it.

`probe_linear_decodability.py` separates them. It fits a supervised linear probe
from the cached residual to the ontology label, book-split, macro-F1 against a
majority baseline. The probe is generous where the SAE is not — supervised,
dense, and it sees the label — so:

- **probe strong, ladder null** → reading 2. The information is there; the
  dictionary is the problem, and the next moves are `k`, the SAE family
  (Matryoshka), or the training budget.
- **probe weak** → reading 1. No width helps. The next moves are the hook layer,
  or the labels themselves.

Run it on `L3` first: transmission principle is a fixed extraction vocabulary
that clustering never touched, so it is the cleanest target in the ladder.

---

## 7. Results — H1 is not supported, and the reason is now known

Three widths ran. `w32768` and its `x2` control were **cut** before finishing:
the first attempt died at 3.2 h when its parent process exited, and by then the
three completed arms already answered the question. Nothing below depends on
them.

### 7.1 The dictionaries are healthy

| arm | `d_sae` | alive | L0 | centred cosine | train |
|---|---|---|---|---|---|
| `w00512` | 512 | 512 (100%) | 32.0 | 0.9912 | 17 min |
| `w02048` | 2,048 | 2,025 (98.9%) | 32.0 | 0.9917 | 22 min |
| `w08192` | 8,192 | 6,852 (83.6%) | 32.0 | 0.9920 | 63 min |

Floor 0.9795. So the `dead_feature_window` fix held at every width and none of
what follows is a dead-dictionary artefact.

### 7.2 Against the ontology: flat at L2, rising at L1

Bound features at FDR 0.01, observed / within-book null (ratio):

| | L0 sphere | L1 context | L2 norm | L3 flow slot |
|---|---|---|---|---|
| 512 | 2/2.0 (1.00) | 10/11.3 (0.88) | 39/35.0 (1.11) | 59/62.0 (0.95) |
| 2,048 | 23/11.0 (2.09) | 79/53.3 (1.48) | 185/160.3 (1.15) | 291/277.3 (1.05) |
| 8,192 | 72/40.7 (1.77) | 241/157.7 (1.53) | 605/549.7 (1.10) | 1010/883.3 (1.14) |

**H1 predicts L2 climbs as the dictionary widens. It does not** — 1.10-1.15x the
null at every width, the weakest level in the table at 8,192. What climbs is L1
context: 0.88 -> 1.48 -> 1.53. Per 1,000 dictionary entries the excess PEAKS at
2,048 and falls at 8,192 for both L1 (12.6 -> 10.2) and L2 (12.1 -> 6.8), so
wider is not even denser.

At 512 every level sits at or below the null. And the strict share/lift gate
returns **zero at every width and every level** — no feature anywhere is a clean
nameable detector of an ontology label. The whole signal is the small
distributional excess the binomial finds.

### 7.3 The judge says why: the features are real, and they are LEXICAL

150 features per width (127 at 8,192 after the book-spread floor), explained from
ranks 0-15, scored on held-out ranks 16-63 against random negatives, then rerun
with deranged descriptions.

| arm | detect balanced acc. | shuffled null | beats own null | validated >= 0.75 |
|---|---|---|---|---|
| `w00512` | **0.683** | 0.488 | 105/150 | 66 |
| `w02048` | **0.705** | 0.515 | 107/149 | 74 |
| `w08192` | **0.695** | 0.519 | 90/127 | 58 |

**The null lands at chance (0.49-0.52), which is what says the harness works.**
And the gap is large: these features predict where they fire on text the judge
never saw while explaining. They are genuinely interpretable.

What they are interpretable AS is the finding. Abstraction class of the
validated descriptions:

| arm | surface | entity | situation | rule |
|---|---|---|---|---|
| `w00512` | 64 | 2 | 0 | **0** |
| `w02048` | 73 | 1 | 0 | **0** |
| `w08192` | 53 | 4 | 1 | **0** |

~96% surface at every width, and **not one feature at any width names a norm,
obligation, permission or prohibition.** The best validated features read:

> *"English modal verbs (could, able, might) used to express ability or possibility."*
> *"The token is always the word 'now'."*
> *"Adverbs ending in '-ly' that modify a verb or adjective."*
> *"Nouns that are the object of a possessive ('s)."*
> *"Tokens that are the word 'thank' or its derivatives."*

The single `situation` at 8,192 is *"pronouns acting as the direct object of a
verb involving physical manipulation"* — syntax under a generous label.

This explains section 7.2 completely. The ontology scoring found nothing
normative because **there is nothing normative in the dictionary to find**, and
the small L1 excess is what lexical features pick up incidentally from contexts
with distinctive vocabulary. Widening 16x does not move features up the ladder;
it buys more lexical features.

### 7.4 The ceiling: the layer does carry it, weakly

Supervised linear probe on `L3:tp`, 10 principles, book-split, against a
shuffled-label refit of the same probe:

| pooling | split | macro-F1 | shuffled | n test |
|---|---|---|---|---|
| per token | 2 held-out books | 0.115 | 0.091 | 9,054 |
| per span, mean-pooled | 2 held-out books | ~~0.195~~ | ~~0.098~~ | ~~301~~ |
| **per span, mean-pooled** | **leave-one-book-out** | **0.174** | **0.106** | **4,493** |

⚠️ The per-token probe is weakly powered BY CONSTRUCTION — a principle labels a
~30-token span and most of those tokens carry none of it, so its low ceiling is
partly an artefact of the unit. Pooling over the span is the fair test, and it
doubles the null.

⚠️ **CORRECTED 2026-08-19. Quote 0.174, not 0.195.** The 0.195 rests on 301 test
spans from 2 held-out books. A leave-one-book-out refit over all 10 labelled
books — 4,493 out-of-fold predictions, interval ±0.011 — puts the same
representation at **0.174 against a shuffled null of 0.106**. The direction of
this section is unchanged; the ranking it implied is not. Full table and the two
claims it kills:
[2026-08-19_span_survival.md](2026-08-19_span_survival.md) §2-3.
**Any book-split number on this corpus needs `--cv book`, not a single split** —
10 labelled books means a 2-book holdout is ~300 spans over 10 classes.

So the information IS there at layer 25, linearly, at the span level — and it is
weak (0.174 macro-F1 over 10 classes). Reading: **not "the layer lacks the
ontology" and not "the SAE is broken", but "a BatchTopK SAE at k=32 spends its
capacity on lexical structure while the normative signal is weak, distributed,
and span-level."**

### 7.5 What this rules in and out

Ruled out as the explanation: dead dictionaries (97-100% alive), passage
detectors (features span a median of 9-10 books), an unfalsifiable judge (null at
chance), and "the labels are absent from the layer" (7.4).

Ruled in as the next moves, in order:

1. **A span-level or pooled SAE.** ✅ **STARTED — see
   [2026-08-19_span_survival.md](2026-08-19_span_survival.md).** Every result
   here scores single token positions, and the one probe that pooled over spans
   doubled its null. Before training a span dictionary, B5 asked whether the
   token dictionary DESTROYS the normative signal or merely blurs it. Answer: it
   survives — every learned code beats its shuffled refit — but the dense
   residual carries more of it (0.174) than any code, and **8,192 carries the
   least** (0.134), disjoint from the dense interval. So a span SAE is a
   refinement, not a rescue, and the reading that a transmission principle is a
   distributed pattern over lexical features rather than a feature is now the one
   to beat. Both span caches are built; the arms are not trained.
2. **`k`.** At k=32 the reconstruction is essentially saturated (0.991-0.992
   against a 0.9795 floor) and lexical features are the cheapest way to get
   there. The question the void B3 sweep was meant to answer is still open, and
   it now has the right instrument.
3. **The hook layer.** ✅ **MEASURED 2026-08-20 —
   [2026-08-20_layer_sweep.md](2026-08-20_layer_sweep.md).** 7.4's probe was
   turned on 25 layers. Layer 25 decodes `L3:tp` **no better than the bare token
   embeddings** (0.179 vs 0.182); the peak is layers 0-2 (0.217 at layer 1) and
   the curve declines with depth from there. So the hook was badly chosen — but
   ⚠️ this is NOT a licence to refit the ladder shallower: a shallow dictionary
   would be MORE lexical, not less, and 7.3 already found zero `rule` features.
   The probe ceiling and H1 point in opposite directions.
4. **Rollouts instead of prose.** Open question 1 in the README. Reading a novel
   may simply not require representing its norms; deciding a CI case does.

### 7.6 ⚠️ Caveats on this section

- **The labelled corpus is 10 books**, not 100 — phase B2 built the ontology on a
  10k-row slice. So the >= 3-book spread floor was nearly free (median 9-10 of a
  possible 10), and it is a much weaker guard than it looks.
- **Judge and subject are both Gemma-4**, and the abstraction pass has no null of
  its own. The surface dominance is lopsided enough (~96%) that a judging
  artefact is unlikely, and the descriptions above are checkable by eye — but a
  cross-family rerun is owed before this is reported anywhere.
- **127-150 features sampled per width**, not the whole dictionary.
- ⚠️ **The dictionaries trained on 9 of the 10 books they are scored on**
  (verified 2026-08-20). The probe cache is the 10 labelled books; the ladder's
  train split holds 9 of them and its held-out split holds 1. Interpreting an
  SAE on its training distribution is normal, and the within-book null and the
  3-book spread floor absorb part of it — but every count in 7.2 and 7.3 is an
  in-distribution count and should be reported as one.
- The `w32768` arms never finished, so the ladder spans 16x, not 64x.
