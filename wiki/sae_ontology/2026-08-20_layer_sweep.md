# 2026-08-20 — which layer carries it? Neither level survives depth

Status: **DONE. Two levels (`L3:tp`, `L1`), 25 layers each, three model-free
controls. Layers 41-47 not built (section 7).**

Layer 25 was chosen on **residual norm** (2026-08-16 probe P2: layers 21-25 are
the flattest high-norm plateau). Residual norm is a magnitude criterion and says
nothing about where contextual-integrity information lives. Every result in this
dagspace inherits that one choice, and it was the last major design decision
never validated against the thing being measured.

It is now measured. **Layer 25 is a poor hook, and no other layer is a good one.**

---

## 1. Method, and why it cost ~1 GPU-hour instead of a day

No activation cache is needed. `span_signal_survival.py` pools over the tokens
of each **labelled span**, so the only thing a probe reads is ~4,500-5,600
pooled vectors per layer — 69-86 MB, against the 9.1 GB a full token cache costs
per layer. One forward pass hooks every requested layer at once, pools on the
GPU, and keeps only the pooled result. Rows carrying no labelled span are never
forwarded (1,985 of 2,370 do).

`scripts/sae_ontology/probe_layer_sweep.py`, three subcommands (`build`,
`baseline`, `probe`). Six passes total:

| level | layers | blocks kept | forward |
|---|---|---|---|
| `L3:tp` | 1-25 step 2 | 26 | 211 s |
| `L3:tp` | 27-39 step 2 | 40 | 302 s |
| `L3:tp` | 0-8 step 2 | 9 | 79 s |
| `L1` | 0-9, 11-25 step 2 | 26 | 218 s |
| `L1` | 27-39 step 2 | 40 | 305 s |

Three guards are built in rather than added afterwards.

**The probe is IMPORTED, not reimplemented.** `lobo`, `macro_f1` and
`collect_spans` come from `span_signal_survival.py`, so a layer-25 row is
comparable to the 0.1739 there by construction — and `probe` checks exactly
that. **It reproduces: 0.1788 against 0.1739, delta +0.005**, inside the
bootstrap interval; the residue is the old cache storing float16 against bf16
pooling here. ⚠️ The check is skipped automatically on any level other than
`L3:tp`, where it would compare two different tasks.

**The windows are re-planned and asserted.** If `plan_windows` returns a
different row count than `token_index`, every flat position points at the wrong
tokens — the `chunk_id` failure mode again. It raises instead of drifting.

**Plateaus are ranked, not the argmax.** With ±0.011 intervals over 25
candidates the single best layer is biased upward. The script scores every
window of 3 adjacent built layers and prints those first.

⚠️ `truncate_to_hooked_layer` drops every block above the deepest hook, which is
what lets the 12B fit a 24 GB A5000. **40 blocks fit; 48 do not** — a sweep
reaching layer 47 needs `--placement auto` and CPU offload.

---

## 2. The two curves

Leave-one-book-out over the 10 labelled books, against a shuffled-label refit.
`L3:tp` = 10 transmission principles, 4,493 spans. `L1` = 10 contexts, 5,607
spans. Same layer grid, same probe, same books.

| representation | L3:tp | L1 context |
|---|---|---|
| *`tfidf`* — words only, no model | *0.1141* | *0.1186* |
| *`bow_binary`* — word presence, no model | *0.1130* | *0.1279* |
| **`embed_mean`** — word MEANINGS, no blocks | **0.1815** | **0.2094** |
| layer 0 | 0.2059 | 0.2068 |
| layer 1 | **0.2166** | 0.2030 |
| layer 2 | 0.1992 | 0.2049 |
| layer 3 | 0.2066 | 0.1959 |
| layer 5 | 0.1880 | 0.1866 |
| layer 9 | 0.1930 | 0.1955 |
| layer 13 | 0.1851 | 0.1772 |
| layer 17 | 0.1701 | 0.1752 |
| layer 21 | 0.1868 | 0.1779 |
| **layer 25 — the hook** | **0.1788** | **0.1675** |
| layer 29 | 0.1678 | 0.1705 |
| layer 33 | 0.1793 | 0.1772 |
| layer 39 | 0.1704 | 0.1897 |
| best 3-layer plateau | **[0,1,2] +0.1030** | **[0,1,2] +0.1048** |

**Both levels peak at layers 0-2 and decay with depth.** The pattern is a
property of the model reading prose, not of the target.

---

## 3. The controls, and a suspicion that did not survive them

A curve peaking two blocks above the token embedding looks like a probe reading
**vocabulary** — and these classes are the kind words give away
(`confidentiality` ← conceal/secret, `public record` ← register/annals,
`maritime` ← ship/deck/captain). So the curve is uninterpretable until a
model-free representation of the same spans is scored. `baseline` does it on
identical spans: `build` and `baseline` share one `gather_records()` so they
cannot drift.

Three controls, all leave-one-book-out like the layers:

- **`bow_binary`** — which of the 4,096 commonest tokens the span contains.
- **`tfidf`** — TF-IDF over every token at df >= 3 (6,515 / 6,764 tokens),
  L2-normalised. This is the FAIR version: `bow_binary` loses counts and its cap
  on the *commonest* tokens keeps function words while discarding the
  informative rare ones.
- **`embed_mean`** — mean of the model's own input embeddings. Same 3,840
  dimensions and same probe as a layer, but ZERO contextualisation. This is the
  "layer 0" the hook template cannot reach, because the template points at block
  *outputs*.

⚠️ **The "it is just vocabulary" reading was tested and is FALSE.** Giving
vocabulary its best shot changes nothing: `tfidf` reaches 0.114 / 0.119, barely
above `bow_binary` and far below every layer. What the curve measures is not
which words are present.

What it measures instead is visible in the ladder the controls produce:

| what the representation knows | L3:tp | L1 |
|---|---|---|
| word **identity** | 0.114 | 0.119 |
| word **meaning** (embedding geometry, averaged) | 0.182 | 0.209 |
| + one transformer block | **0.217** | 0.207 (no gain) |
| + twenty-five blocks | 0.179 | 0.168 |

**Most of what is decodable is distributional lexical semantics.**

---

## 4. What it means

**Layer 25 is indistinguishable from doing no contextualisation at all — and on
L1 it is WORSE.** On `L3:tp`, 0.1788 against `embed_mean`'s 0.1815, intervals
almost entirely overlapping. On `L1`, 0.1675 against 0.2094, intervals
**[0.159, 0.176] and [0.198, 0.219] — disjoint**. Twenty-five blocks actively
destroy context information the input embeddings already had.

**One block adds something real, on `L3:tp` only.** Layer 1 at 0.2166 against
`embed_mean` at 0.1815 is a clear gain. It does **not** replicate on `L1`, where
layers 0-2 sit level with the embeddings (0.207 / 0.203 / 0.205 vs 0.209). So
the single contextual increment in this whole study is one block, on one level.

**The "wrong layer" hypothesis is closed, in a stronger form than a null.** The
problem is not that a better deep layer was missed. Depth does not carry this at
all when the model reads prose, at either level.

**⚠️ The hoped-for alignment with the width ladder did NOT happen.** A deep L1
peak would have lined up with the ladder's one positive signal — L1 bound-feature
excess climbing 0.88 → 1.48 → 1.53 with width
([2026-08-17_width_ladder.md](2026-08-17_width_ladder.md) §7.2) — and given the
project a live target. L1 peaks shallow instead. So **the ladder's rising L1
excess is not explained by context information concentrating at depth**, and the
economical reading stays the one the judge gave: lexical features incidentally
picking up scenes with distinctive vocabulary. `embed_mean` 0.209 against
`tfidf` 0.119 says word *meanings* carry context almost entirely.

**⚠️ The probe ceiling and H1 point in OPPOSITE directions.** The layer that best
decodes a label is the layer least likely to hold an abstract norm
representation — an SAE at layer 1 would learn token identity even harder than
the layer-25 dictionaries did (~96% surface, zero `rule` features). **So this
page is NOT a licence to refit the ladder shallower.**

**This is the strongest evidence yet for rollouts** (open question 1 in
[README.md](README.md)). If reading a novel built a normative representation,
depth would build it. Depth erodes it instead — which is what you expect if the
model, while reading fiction, does next-token work over words and never needs to
represent the norms. Deciding a CI case would. **The prose-based design rested on
the premise that this representation exists in the reading model, and that
premise now has direct evidence against it.**

---

## 5. The combined picture, across four measurements

| measurement | says |
|---|---|
| width ladder §7.2 | L2 flat at 1.10-1.15x null at every width; L1 climbs |
| judge §7.3 | features ARE interpretable and are ~96% surface; ZERO name a rule |
| span survival | the k=32 code keeps the signal but the dense residual keeps more, and 8,192 keeps least |
| **this page** | **word meanings carry most of it; 1 block adds a little on L3 and nothing on L1; 25-39 blocks give it back** |

Consistent, and jointly: **no width fixes H1 and no hook layer does either.**
The two live moves left are `k` (the still-void B3) and rollouts.

---

## 6. Where things live

| what | path |
|---|---|
| `L3:tp` pooled vectors, curve, controls | `/scratch/$USER/sae_layers/` |
| `L1` pooled vectors, curve, controls | `/scratch/$USER/sae_layers_L1/` |
| per-layer vectors | `<out>/pooled/layer<NN>.npy` |
| curve + plateaus + the layer-25 check | `<out>/layer_sweep.json` |
| the three model-free controls | `<out>/layer_baselines.json` |
| span labels and books, shared by both | `<out>/spans_meta.parquet` |

```bash
V=/share/ju/matt/normative-simulacra/.venv-vllm025cu129/bin/python
S=scripts/sae_ontology/probe_layer_sweep.py
O=/scratch/$USER/sae_layers          # or sae_layers_L1 with the L1 flags below
$V $S build    --layers "0-9,11-25:2" --out $O
$V $S build    --layers "27-39:2"     --out $O
$V $S baseline --out $O
$V $S probe    --out $O
# L1: add  --level L1 --family "L1:" --max-classes 11
#     (11 because the top 10 include `other`, which is dropped — this keeps
#      10 real classes so macro-F1 is comparable to L3:tp)
```

Rebuilding is only needed when the SPANS change (a different `--level` or
`--family`); `probe` re-scores whatever is already in `pooled/`.

---

## 7. ⚠️ What is still owed

- **Layers 41-47** were not built; 48 blocks do not fit a 24 GB card, so they
  need `--placement auto`. The 25 → 39 behaviour makes them low-value, though
  note L1 *rises* from 0.163 at 31 to 0.190 at 39, so the very top is not
  measured.
- **No layer is confirmed on books held back from the layer selection itself.**
  The peak is a plateau ([0,1,2] at both levels) rather than a boundary spike,
  which is far stronger than a single point — but the argmax caveat stands.
- **L2 is untested.** It is the level H1 is actually about, and it is also the
  level with the weakest labels (clustered from 1.00 mentions/label). (L0 was
  on this list too until the sphere level was removed on 2026-08-20.)
- Only the **instruct** arm. A2 (SFT checkpoints) might move the curve; that is
  the training question, and it is cheap now that the harness exists.

---

Related: [2026-08-17_width_ladder.md](2026-08-17_width_ladder.md) §7.4 (the
ceiling this generalises), [2026-08-19_span_survival.md](2026-08-19_span_survival.md)
(the 0.174 reference), [README.md](README.md).
