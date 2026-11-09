"""Helpers surviving from the v-era SFT-policy variance prescreen.

The prescreen itself (``prescreen_dataset`` and its cache / selection helpers)
was removed with the v9 stack; the m-series screens in :mod:`.prescreen_m1`.
Two helpers remain: ``_std`` (re-exported by :mod:`.prescreen_m1`) and
``_vignette_gold_counts`` (vignette gold-mix accounting in
:mod:`.grpo_training`).
"""

from __future__ import annotations


def _std(values: list[float]) -> float:
    """Population standard deviation."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5


def _vignette_gold_counts(rows) -> dict[str, int]:
    """Count judgment vignettes by gold verdict ("yes"/"no").

    The vignette force balance is the v11 steering variable
    (wiki/grpo_training_field_notes/2026-06-27_v11_plan.md): the variance
    screen is force-blind and empirically keeps "no" vignettes at roughly
    half the rate of "yes" ones (v10: pool 3.07:1 → realised 5.2:1), so the
    realised ratio must be recorded, never assumed from the candidate pool.
    Accepts any iterable of row mappings (HF Dataset or list of dicts).
    """
    counts = {"yes": 0, "no": 0}
    for row in rows:
        if row.get("task_type") != "norm_judgment":
            continue
        gold = str(row.get("gold_judgment") or "").lower()
        if gold in counts:
            counts[gold] += 1
    return counts
