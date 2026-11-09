# 2026-08-21 — the width ladder, refit on PROMPTED activations

Status: **DONE — all three arms, plus the judge on all three widths.**
⚠️ **Two things are true at once and both must be reported:** prompting lifts
ontology binding far above the null at EVERY level and width (§2), and the
judge says the features are **still ~95% surface/lexical at EVERY width, with
zero validated rule features anywhere** (§4). **H1 remains unsupported** (§3).

Motivated by [2026-08-20_rollout_turn.md](2026-08-20_rollout_turn.md) §6: the
deep-layer signal appears when the model has the contextual-integrity
instruction in context, and a prompted forward pass matches a generated rollout
at layers 21-25. So the ladder was refit on prompted activations.

---

## 1. What changed, and what did not

**Changed:** one thing. The activations come from the model reading each chunk
with the CI instruction in context, layer 25, chunk positions only
(`build_prompted_cache.py`, [2026-08-20_rollout_turn.md](2026-08-20_rollout_turn.md) §6.5).

**Unchanged, on purpose:** widths 512 / 2,048 / 8,192, `k`=32, 20,000 steps,
the `HOLDOUT_STRIDE = 10` book split, the 1,135-chunk probe set, the gold
labels, the within-book rotation null, the >= 3-book spread floor, FDR 0.01.
So this is arm-for-arm against
[2026-08-17_width_ladder.md](2026-08-17_width_ladder.md).

### The dictionaries are healthy, and healthier than the prose ones

| arm | alive (prose) | alive (prompted) | `cos_centred` − floor |
|---|---|---|---|
| w00512 | 512 (100%) | 512 (100%) | 0.0117 → 0.0123 |
| w02048 | 2,025 (98.9%) | 2,043 (99.8%) | 0.0122 → 0.0139 |
| w08192 | 6,852 (83.6%) | **7,881 (96.2%)** | 0.0125 → 0.0148 |

`L0` (the sparsity norm) is exactly 32.0 on every arm. ⚠️ The free
`cos(x, dataset mean)` floor differs between the two ladders — 0.9795 prose,
0.9754 prompted — because the activation distributions differ, so compare the
EXCESS over floor, not the raw cosine. Reconstruction is matched or slightly
better, which rules out "the prompted numbers are a reconstruction artefact".

At 8,192 the prompted activations keep **1,029 more features alive**. More of
the dictionary finds something worth encoding.

---

## 2. Result: every level moves well off its null

Features bound to a label at FDR 0.01 spanning >= 3 books, observed / within-book
null (ratio).

| arm | level | prose | **prompted** |
|---|---|---|---|
| w00512 | L1 context | 10 / 11.3 (0.88) | 52 / 12.3 (**4.23**) |
| w00512 | **L2 norm** | 39 / 35.0 (1.11) | 87 / 38.0 (**2.29**) |
| w00512 | L3 flow slot | 59 / 62.0 (0.95) | 123 / 63.3 (**1.94**) |
| w02048 | L1 context | 79 / 53.3 (1.48) | 277 / 98.7 (**2.81**) |
| w02048 | **L2 norm** | 185 / 160.3 (1.15) | 461 / 276.7 (**1.67**) |
| w02048 | L3 flow slot | 291 / 277.3 (1.05) | 598 / 415.3 (**1.44**) |
| w08192 | L1 context | 241 / 157.7 (1.53) | 1410 / 641.7 (**2.20**) |
| w08192 | **L2 norm** | 605 / 549.7 (1.10) | 2162 / 1483.0 (**1.46**) |
| w08192 | L3 flow slot | 1010 / 883.3 (1.14) | 2768 / 2142.3 (**1.29**) |

**L2 is the H1 column and it leaves the null.** On prose it sat at 1.10-1.15x at
every width, which is what made H1 unsupported. Prompted, it reaches 2.29x and
1.67x.

### ⚠️ The power check, which this could easily have failed

The prompted probe cache holds **1,583,104** tokens against prose's
**1,213,440** — 30% more, because the prose builder drops each chunk's partial
512-token window while the prompted builder packs across chunks. More labelled
positions means more statistical power, which would inflate discovery counts on
its own.

It is not that. **The nulls barely moved**: L1 11.3 → 12.3, L2 35.0 → 38.0,
L3 62.0 → 63.3 (5-9%), while observed counts multiplied 3-5x. Feature-label
pairs actually went DOWN at w00512 (12,183 → 11,292). So this is not "more
data, more of everything".

### ⚠️ The strict gates still give zero

At `share>=0.8, lift>=10` the count is **0 at every level**, exactly as on
prose. The result lives in the FDR-bound counts, not in the share-and-lift
grid — and the share-and-lift grid is the one this dagspace already had a
retraction over. Quote the FDR column.

---

## 3. ⚠️ H1 is NOT supported — the ratios fall MONOTONICALLY with width

| level | w00512 | w02048 | w08192 | direction |
|---|---|---|---|---|
| L1 | 4.23 | 2.81 | 2.20 | falling |
| **L2** | **2.29** | **1.67** | **1.46** | **falling** |
| L3 | 1.94 | 1.44 | 1.29 | falling |

H1 predicts a WIDER dictionary walks features DOWN the ontology — less L1, more
L2. The opposite happens. The narrow dictionary has the highest ratio at every
level, the fall is monotonic, and **L1 > L2 > L3 at every width**, which is the
same ordering prose gave.

So width still buys no ontology descent. What changed is the LEVEL of the whole
curve, not its shape.

⚠️ The L2/L1 ratio does creep up — 0.54, 0.59, 0.66 across the three widths,
where prose went 1.26, 0.78, 0.72. That was the only quantity moving in H1's
direction. **§4 tested it directly and it does not survive**: the judge finds
surface dominance FLAT across the same three widths, so the creep has no
mechanism behind it. Read it as noise.

---

## 4. ⚠️ The judge: the features are STILL vocabulary

`judge_features.py` on w00512, against the prose run of the same harness. The
abstraction pass asks what KIND of thing a description names — surface, entity,
situation, or **rule** — which is a claim about abstraction level, the thing H1
is actually about.

| w00512 | prose | prompted |
|---|---|---|
| features scored | 150 | 150 |
| detect balanced accuracy | 0.6828 | **0.7022** |
| shuffled null | 0.4883 | 0.4956 |
| beats own null | 105 | **114** |
| validated at 0.75 | 66 | **75** |
| abstraction **surface** | 145 (96.7%) | **144 (96.0%)** |
| abstraction **rule** | **0** | **1** |
| **validated rule** | **0** | **0** |

**Prompting did not change what the features ARE.** Surface dominance is
unmoved, 96.7% → 96.0%. Exactly one description was classed as a rule, and it
**failed to validate** — its description did not predict the feature's held-out
firing. The validated set is `surface` 72, `entity` 2, `situation` 1.

Features ARE slightly more interpretable: detect accuracy 0.68 → 0.70 against a
null at chance, and 75 rather than 66 descriptions validate. That is a real but
small gain in legibility, not a change in kind.

### And surface dominance does NOT fall with width

The judge ran on all three prompted arms. This was the one open test that could
have given §3's L2/L1 creep a second leg.

| prompted | w00512 | w02048 | w08192 | direction |
|---|---|---|---|---|
| features scored | 150 | 150 | 145 | — |
| detect balanced accuracy | 0.7022 | 0.7267 | 0.7431 | rising |
| shuffled null | 0.4956 | 0.4950 | 0.5063 | at chance |
| beats own null | 114 | 119 | 124 | rising |
| validated at 0.75 | 75 | 75 | 84 | rising |
| abstraction **surface** | 144 (96.0%) | 142 (94.7%) | 138 (95.2%) | **flat** |
| abstraction `situation` | 1 | 4 | 2 | flat |
| abstraction `entity` | 3 | 3 | 5 | flat |
| abstraction **rule** | **1** | **0** | **0** | **flat at ~0** |
| **validated rule** | **0** | **0** | **0** | **zero everywhere** |

**Surface dominance is flat: 96.0%, 94.7%, 95.2%.** A 16x wider dictionary
buys no abstraction. Not one `rule` description validates at any width, and the
single `rule` candidate is in the NARROWEST arm — the opposite end from where
H1 puts its prediction.

⚠️ **So §3's L2/L1 creep (0.54, 0.59, 0.66) has no second leg and should be
read as noise.** It was the only quantity moving in H1's direction, and the
mechanism it would need — features becoming more norm-like as width grows — is
measured here and absent.

Width does buy legibility: detect accuracy climbs 0.702 → 0.727 → 0.743 against
a null pinned at chance, and validated features go 75 → 75 → 84. The wide
dictionary gives **better-described detectors of the same kind of thing**, which
is what a width ladder should do to a lexical code and is not what H1 asked for.

### 4.5 What the features actually ARE — the normative ones, read one by one

The histogram in §4 says "surface" and stops. That hides the useful finding, so
here are the descriptions themselves. The judge writes each description from
top-activating snippets, then a SEPARATE call scores it by predicting held-out
firing, so a description below is only load-bearing if it validates.

**Normatively-loaded features DO exist.** Across the three widths the judge
named these, all VALIDATED (detect >= 0.75):

| width | detect/null | description |
|---|---|---|
| w00512 | 1.00/0.50 | Adjectives or verbs describing utility, necessity, benefit, or **moral obligation** ('necessary', 'ought', 'benefit') |
| w00512 | 0.92/0.25 | Tokens referring to a **written correspondence** ('letter', 'note') |
| w02048 | 0.92/0.42 | 'thought' as a speech verb introducing a character's **private reflection** |
| w02048 | 0.92/0.50 | '**shame**' and derivatives — social disgrace, humiliation, loss of dignity |
| w02048 | 0.83/0.50 | The act of **writing** or the physical object of a letter |
| w02048 | 0.75/0.58 | Tokens that introduce the content of a message **being conveyed to a third party** (often after 'tell') |
| w02048 | 0.75/0.50 | Receiving information via **hearsay or indirect report** ('heard', 'told', 'accounts') |
| w08192 | 1.00/0.50 | Tokens indicating **necessity or compulsion** ('obliged', 'forced', 'had to') |
| w08192 | 0.92/0.50 | Verbs meaning to **stay away from, escape, or evade** a person, place, or obligation |
| w08192 | 0.75/0.50 | Plural nouns for abstract **information** ('facts', 'notions', 'details') |

That list is not nothing. It contains a channel (letter, writing), a
transmission mode (hearsay, told, conveyed to a third party), deontic modality
(obliged, ought, necessity), the consequence of a violation (shame), and the
subject matter (facts, notions, details).

**But every one is a LEXICAL FIELD, not a norm.** The decisive case is the
w08192 `obliged` feature, which scores a perfect 1.00. Its top activations:
```
' obliged'   insane as to encourage that worthless suitor, it would dissolve all bonds of relationship between herself and him. CHAPT
' to'         entertain her for a solid hour. Cecil and Lucy turned up at four o’clock, and these, with little Minnie Beebe, made a s
' obliged'   t, as was the case this week, I establish a table and chair at one corner of the house fire, and never mind how Mr. Earn
' obliged'   the day; and this was of very little use, as it left no mark on the slate. “Herald, read the accusation!” said the King.
```

The third fires on Alice in Wonderland — the White Rabbit "obliged to write with
one finger" — which is a PHYSICAL constraint, not a normative one. The feature
tracks the word `obliged`, not the deontic relation the word usually carries.
The same holds for the hearsay feature, which also fires on commas in Moby-Dick
passages containing no report at all.

### The one `rule` feature, and why it fails

The single description the judge ever classed as a rule is w00512 feature 158:

> Tokens related to agreements, obligations, or commitments (e.g., promise,
> compact, terms, pledge, injunction, orders).

That is a **vocabulary of obligation words**, not a rule — it names no actor, no
recipient, no information type, no condition. And it does not validate: 0.58
against its own shuffled null at 0.50, which is approximately chance. Even the
best candidate for a normative feature in three dictionaries is a word list that
cannot predict its own firing.

### The parts of a CI tuple are present; the RELATION is not

A contextual-integrity norm is a conditional over a 5-tuple — this sender sends
this attribute to this recipient under this transmission principle, and that is
(in)appropriate. The dictionary holds FRAGMENTS of that tuple as independent
detectors:

| CI tuple slot | is there a feature? |
|---|---|
| actor / role | yes — "social role, profession, or identity (lawyer, master, gentleman)" |
| attribute | yes — "abstract information (facts, notions, details)" |
| transmission principle | **partly** — hearsay, conveyed-to-a-third-party, written correspondence |
| deontic force | **partly** — obliged / forced / ought / necessary |
| the CONDITIONAL binding them | **NO — no feature at any width** |

Nothing fires on "this actor told this recipient this kind of thing under these
conditions". The slots are lexical detectors that fire independently of each
other and of context. **This is the concrete form of "H1 is not supported":** the
SAE recovers the vocabulary a norm is written in, and never the norm.

### ⚠️ The junk floor

Some of the dictionary is pure tokenizer artefact — descriptions like "tokens
containing the letter sequence 'le'" or "the first few letters of words that
start with a consonant followed by a vowel".

| arm | orthographic descriptions (all) | (validated) |
|---|---|---|
| w00512 | 17/150 | 2/75 |
| w02048 | 16/150 | 4/75 |
| w08192 | 15/145 | **8/84** |

⚠️ These mostly fail to validate at narrow width but **increase in the validated
set as width grows** (2 → 4 → 8). So part of what §4 calls "width buys
legibility" is width buying cleaner SUBWORD detectors. That reinforces §3: width
moves the dictionary toward the orthography, away from the ontology.

### This reconciles §2 with §3

A lexical detector can bind to an ontology label without encoding it, because
scenes that share a label share vocabulary. The CI instruction makes
CI-relevant vocabulary more salient, so the SAME KIND of feature lands in
`confidentiality` chunks far more often. That raises every binding ratio
(§2) without moving the abstraction mix (§4) and without producing ontology
descent (§3). It is the reading
[2026-08-17_width_ladder.md](2026-08-17_width_ladder.md) §7.3 already gave for
prose, and it survives here.

⚠️ **Do not read §2 as H1 support.** The binding counts went up; the thing being
bound did not change.

### Still owed

- A **cross-family** judge. Judge and subject are both Gemma-4, which is mild
  circularity wherever the result is compared back to a Gemma-written ontology.
- The labelled corpus is **10 books**, 9 of them inside the SAE's training
  split, so every count here is in-distribution.

⚠️ **`judge_features.py` had a silent-failure defect, fixed 2026-08-21.** The
server registers its model under the full checkout path via
`--served-model-name`, so the script's `--judge-model default` 404'd on every
request; the run then reported `n_features: 0, abstraction_all: {}` and exited
**0**. That output reads exactly like the real finding "no rule features". It
now ABORTS when fewer than half the descriptions come back, naming the model
mismatch as the likely cause. **Pass `--judge-model` explicitly.**

---

## 5. Where things live

| what | path |
|---|---|
| prompted caches | `/scratch/$USER/sae_prompted/{probe,hold,train}` |
| SAEs + `ladder.json` | `/scratch/$USER/sae_prompted/runs/` |
| interpretation | `/scratch/$USER/sae_prompted/interpret/<tag>/` |
| the prose ladder it contrasts with | `/scratch/$USER/sae_ladder/` |

```bash
SAE_LADDER_OUT=/scratch/$USER/sae_prompted \
SAE_PROBE=/scratch/$USER/sae_prompted/probe \
SAE_PHASE_B=/share/ju/matt/normative-simulacra/outputs/sae_rollouts/inputs \
SAE_LADDER_ONLY=w00512,w02048,w08192 \
bash scripts/sae_ontology/run_width_ladder.sh

python scripts/sae_ontology/compare_ladders.py \
    --a /scratch/$USER/sae_ladder    --a-name prose \
    --b /scratch/$USER/sae_prompted  --b-name prompted
```

⚠️ `run_width_ladder.sh` previously ignored any arm restriction; it now honours
`SAE_LADDER_ONLY`. Without it the ladder starts the two 32,768 arms that the
2026-08-17 run had to abandon after 3.2 h.

---

Related: [2026-08-20_rollout_turn.md](2026-08-20_rollout_turn.md) (why prompted),
[2026-08-17_width_ladder.md](2026-08-17_width_ladder.md) (the prose ladder this
contrasts with), [README.md](README.md).
