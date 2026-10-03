# 2026-08-22 — Frozen analysis plan (pre-registration)

Status: **RATIFIED 2026-08-23 by the project owner** (drafted from the
2026-08-22 rigour review; frozen before the next GPU run).

> ⚠️ **Frozen 2026-08-22, BEFORE the next GPU run.** Any later change is an
> amendment logged in the [Amendments](#amendments) section with a date and a
> reason — never an in-place edit.

This page fixes the readout before the next arms train, so that no result gets
to choose its own statistic after the fact. Everything below was decided from
the record that already exists ([README.md](README.md) and the 08-17 / 08-19 /
08-21 pages); no new data was collected to write it.

---

## 1. Primary endpoint — out-of-distribution binding

**Excess-over-null features per 1,000 dictionary entries** — the per-feature
binomial at **Benjamini-Hochberg FDR 0.01** against the **within-book null** —
measured on the **10 labelled books treated as pure OOD**, using ladders fit on
caches that exclude all labelled books:
`build_ladder_cache.py --exclude-labelled-books`.

In-distribution counts become secondary diagnostics. They stay in the tables,
under the OOD number, and nothing is claimed from them alone.

---

## 2. Null machinery

A minimum of **100 random per-feature offset shifts** per quoted count:
`interpret_top_activations.py --null-shifts 100 --null-seed 0`.

Every quoted ratio carries the **null mean, the null SD and an empirical p**.
No post-hoc statistic substitution: if a statistic changes, the old one is
reported alongside it.

---

## 3. Placebo gate

The claim "**CI-specific task framing**" requires the target-instruction arm
minus placebo-instruction arm contrast to be **positive, with non-overlapping
many-draw null bands, at matched width**. Otherwise the prompted-ladder lift is
reported as **instruction-topic salience, not normative representation**.

---

## 4. Budget control

No width-ordering conclusion — including the monotone ratio decline — may be
quoted without the **`w08192` ×2-steps arm** completed on the same corpus and
activation state. Until it lands, a width ordering is a budget ordering.

---

## 5. Seeds

Headline tables require **2 seeds at `w02048` on both corpora**, and the **seed
delta is reported next to every headline number**.

---

## 6. Hypotheses

### H1, reformulated (primary): the frequency-matched prediction

At matched label-frequency histograms, binding excess shifts toward **rarer
labels** as width grows. Operationalised: **L2 per-1k excess at width 8,192
exceeds L2 per-1k excess at width 512, with non-overlapping null bands**.

### Secondary: continuous specificity

Regress per-label binding excess on **label granularity (mention rank / cluster
size) within level**, and test the **slope × width interaction**.

### The original H1 is retired to exploratory analysis

The level-descent form — on granularities set by the **L1 coverage 0.90** and
**L2 k-means 5-mentions** knobs — is exploratory from here on. It generated the
hypothesis; it can no longer confirm it.

---

## 7. Mandatory scope qualifiers

Every H1-negative statement carries all of these, every time:

- `k`=32
- layer 25
- `d_sae` ≤ 8,192
- 20,000 steps
- BatchTopK
- L2 targets defined by k-means at 5 mentions/label
- budget and seed caveats, until the controls land

---

## Amendments

| date | change | reason |
|---|---|---|
| 2026-08-23 | §1's OOD caches are built in the **prompted** state via `build_prompted_cache.py --exclude-labelled-books` (flag mirrored from `build_ladder_cache.py`), not via `build_ladder_cache.py` as written | the prompted state is the operative instrument (08-20 turn §6, 08-21 ladder); a prose-state OOD ladder would re-introduce the wrong-state problem the OOD endpoint exists to escape |
| 2026-08-23 | §4's `w08192` ×2-steps arm was added to `train_width_ladder.py` LADDER (`w08192_x2`, 40k steps); only `w32768_x2` existed | the frozen gate names w08192, which was not a coded arm |

---

Related: [README.md](README.md),
[2026-08-21_prompted_ladder.md](2026-08-21_prompted_ladder.md),
[2026-08-19_span_survival.md](2026-08-19_span_survival.md).
