# 2026-08-19 — phase B5: does the normative signal survive the dictionary?

Status: **the survival test is DONE. The span-level SAEs are NOT trained — their
caches are built and waiting.**

[2026-08-17_width_ladder.md](2026-08-17_width_ladder.md) §7.5 named a span-level
or pooled SAE as the first next move. This page is the measurement that was owed
*before* training one, plus the caches that phase needs. It also **corrects a
number in that page** — see section 3.

> ⚠️ **CORRECTION 2026-08-22 — an earlier reading of this survival probe had the
> ranking backwards.** The first pass read only **2 held-out books (301
> spans)** and reported the 2,048 dictionary strongest-firing score at
> **0.195**, above the raw residual. The leave-one-book-out rerun below —
> **4,493 out-of-fold predictions across ten classes** — reverses that ranking:
> **`w02048_max` (strongest-firing) 0.167 vs dense 0.174**, and only the 8,192
> rows sit disjoint from dense. The corrected table lives in §2 of this page,
> mirrored with the same warning in
> [2026-08-17_width_ladder.md](2026-08-17_width_ladder.md) §7.4. Quote the
> leave-one-book-out numbers.

---

## 1. The question a span SAE must not be started without

§7.4 of the ladder note showed the normative signal is span-level: the same probe
scores 0.115 per token and 0.195 per span. Two very different things can follow,
and they call for opposite builds:

- **(a) the token dictionary already CARRIES the signal**, and we were reading it
  at the wrong granularity. Then a span SAE is a refinement, and the features
  that matter can be named today.
- **(b) the token dictionary DESTROYS it.** 3,840 dense dimensions go in, a k=32
  sparse code comes out, and the normative direction is not among the 32. Then no
  amount of re-reading fixes it and a span-level dictionary is the only route.

`scripts/sae_ontology/span_signal_survival.py` separates them. Same spans, same
split, same classifier; **only the representation changes**.

### The three controls

- **Shuffled labels, refitted, for every representation.** Macro-F1 against a
  majority baseline is not a null — a majority classifier predicts one class, so
  its macro-F1 is near zero by construction and everything beats it.
- **A random dictionary** — a random projection to the same width, with the same
  top-k and the same pooling. Without it, "the SAE code scores X" is
  uninterpretable: X could be about width and sparsity rather than about anything
  the dictionary learned.
- **Bootstrap intervals**, and then leave-one-book-out, because the 2-book
  holdout is ~300 spans and a point estimate on 300 examples over 10 classes
  moves. This is what caught the error in section 3.

---

## 2. Result: it survives, and the wider the dictionary the less of it survives

Leave-one-book-out over the 10 labelled books. `L3:tp`, 10 principles, **4,493
out-of-fold predictions**. `_mean` / `_max` pool the SAE code over the span;
`_random` is the random-projection control at the same width and k.

| representation | dim | macro-F1 | 95% CI | shuffled | excess |
|---|---|---|---|---|---|
| **`resid_mean`** (dense) | 3,840 | **0.1739** | [0.163, 0.185] | 0.1059 | **+0.0680** |
| `w02048_max` | 2,048 | 0.1673 | [0.156, 0.181] | 0.1016 | +0.0657 |
| `w02048_mean` | 2,048 | 0.1593 | [0.147, 0.171] | 0.0953 | +0.0640 |
| `w00512_mean` | 512 | 0.1565 | [0.144, 0.168] | 0.0988 | +0.0577 |
| `w00512_max` | 512 | 0.1552 | [0.143, 0.166] | 0.0979 | +0.0573 |
| `w08192_max` | 8,192 | 0.1449 | [0.135, 0.157] | 0.1021 | +0.0428 |
| `w08192_mean` | 8,192 | 0.1337 | [0.124, 0.143] | 0.0979 | +0.0358 |
| *`w00512_random`* | 512 | *0.1233* | [0.114, 0.132] | 0.0894 | *+0.0339* |
| *`w02048_random`* | 2,048 | *0.1146* | [0.106, 0.123] | 0.0958 | *+0.0188* |
| *`w08192_random`* | 8,192 | *0.1114* | [0.103, 0.119] | 0.0995 | *+0.0120* |

Three readings, in order of how much they constrain the next build.

**The answer is (a), not (b) — but only just.** Every learned representation
beats its own shuffled refit, so the k=32 bottleneck does not destroy the
normative signal. A span SAE is therefore a refinement, not a rescue.

**The dictionary loses information, and loses MORE as it widens.** Dense 0.174 →
2,048 code 0.167 → 8,192 code 0.145/0.134, and the 8,192 interval is **disjoint**
from the dense one. This is the same finding as ladder §7.3 seen from the other
side: a wider dictionary spends its fixed 32-entry budget on lexical structure,
so proportionally less of a span's normative content survives the squeeze. It is
also the second independent result in which **2,048 is the best width and 8,192
is worse** — the ladder's per-1,000 excess peaks there too.

**The dictionaries are doing real work.** Every learned dictionary beats its
random-projection control at the same width and sparsity, with disjoint
intervals: 0.157 vs 0.123, 0.167 vs 0.115, 0.145 vs 0.111. So "the SAE is broken"
stays ruled out. It is not broken. It is not spending itself on norms.

Taken with ladder §7.3 (zero `rule` features at any width), the reading is that
**a transmission principle is a distributed pattern over lexical features, not a
feature.** That is a claim a span-level dictionary can test directly.

---

## 3. ⚠️ Correction to the ladder note, §7.4

The ladder note reports the span-pooled probe at **macro-F1 0.195**, above what
the SAE codes reach, on **301 test spans from 2 held-out books**. The
leave-one-book-out refit above puts the same representation at **0.174** with a
±0.011 interval.

Two things in the earlier reading do not survive:

- **"`w02048_mean` matches or exceeds the dense residual"** — it does not. 0.159
  against 0.174. The 0.191 measured for it on the 2-book holdout was noise.
- **"The 2,048 random control sits at zero excess"** — it does not. Its excess is
  **+0.019**, small but clearly positive.

What survives unchanged: the signal is span-level, it is present at layer 25, and
it is weak.

**Quote 0.174, not 0.195.** The 08-17 page carries a pointer to this section.

The cause is the one §7.6 of that page already flagged: the labelled corpus is 10
books, so a 2-book holdout leaves ~300 spans across 10 classes. Any book-split
number on this corpus needs leave-one-book-out, not a single split. Use
`--cv book`.

---

## 4. The span caches — built, and free

A span representation is a mean over consecutive token vectors inside one chunk,
so building it is arithmetic over bytes already paid for. **No Gemma forward
pass, no GPU.** `scripts/sae_ontology/build_span_cache.py`.

| cache | source | spans | window / stride |
|---|---|---|---|
| train | `sae_ladder/train/cache` (16.0M tokens, 90 books) | **1,281,536** | 24 / 12 |
| probe | `sae_probe/cache` (1.21M tokens, 1,135 labelled chunks) | **96,768** | 24 / 12 |

**Window geometry is set by the labels, not by taste.** The labelled `L3:tp`
spans have a median of 25 tokens (n=5,988, mean 40.6, p90 68), so a 24-token
window is the size of the thing the ontology actually labels. Stride 12 gives 50%
overlap, so a normative span is unlikely to be split across two windows with
neither containing it. Windows never cross a chunk boundary — each cache row is
already 512 tokens from one chunk.

### The packing trick

SAELens reads rows of shape `(context_size, d_in)` and flattens them into
training examples. **It never uses the fact that positions inside a row are
consecutive tokens.** So the builder packs 512 span vectors into each row and the
whole existing pipeline — `train_width_ladder.py`,
`interpret_top_activations.py` — works unchanged, with "token" now meaning
"span". `token_ids` is filled with the span index, which nothing reads.

### ⚠️ Interpreting a span cache needs `--match overlap`

`interpret_top_activations.py` defaults to **containment** — a cached position
counts toward a label only if it falls entirely inside the labelled character
span. A 24-token window is usually wider than the label, so containment matches
**nothing** and the run reports no labels without erroring. Pass
`--match overlap --min-overlap <frac>` against a span cache, with
`--token-index .../span_index.parquet`.

---

## 5. Where things live

| what | path |
|---|---|
| span train cache + `span_index.parquet` | `/scratch/$USER/sae_span/train/` |
| span probe cache + `span_index.parquet` | `/scratch/$USER/sae_span/probe/` |
| survival result + cached pooled reps | `/scratch/$USER/sae_ladder/span/` |

| script | venv | what |
|---|---|---|
| `build_span_cache.py` | sae-cu129 | pool a token cache into spans, no GPU |
| `span_signal_survival.py` | sae-cu129 | section 2 — the survival test and its controls |

`pooled_reps.pt` caches the pooled representations (620 MB), so re-running the
survival test with a different classifier or split costs seconds.

---

## 6. Open — what phase B5 still owes

1. **Train the span SAEs.** The train cache is built. A **span hold cache still
   has to be built** from `sae_ladder/hold/cache` before the arms run, or the
   held-out numbers in `ladder.json` will be meaningless for these arms.
   Widths 512 / 2,048 / 8,192 at k=32 keeps them comparable to the token ladder.
   ⚠️ 20,000 steps over 1.28M spans is **64 epochs** — far more than the token
   ladder's 5.1. Either cut the step count or report the epoch count as a caveat;
   the book-split hold cache is what detects the overfitting if it happens.
2. ~~**Check book overlap before trusting the interpretation.**~~ ✅ **CHECKED
   2026-08-20, and it is 9 of 10.** Of the 10 labelled books, **9 are in the
   ladder's 90-book TRAIN split and only 1 is in its held-out split**
   (labelled ids: 11, 43, 64317, 768, 84, 8492, 1260, 1342, 2641, 2701). So
   every feature-level result scores a dictionary on text it trained on. This is
   standard practice for SAEs — they are normally interpreted on their training
   distribution — and the within-book rotation null plus the >= 3-book spread
   floor absorb part of it. But it was never verified, and it must be stated
   wherever feature counts are reported. **The layer sweep is NOT affected**: it
   reads a frozen pretrained model and involves no SAE
   ([2026-08-20_layer_sweep.md](2026-08-20_layer_sweep.md)).
3. The guards the ladder note already owes are unchanged: a cross-family judge
   rerun, and the `w32768` arms.

---

Related: [2026-08-17_width_ladder.md](2026-08-17_width_ladder.md),
[README.md](README.md).
