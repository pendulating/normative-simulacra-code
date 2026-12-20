"""Headline metrics for the eval_all sweep summary.

Each benchmark entry in an eval_all pipeline (``conf/pipeline/all_benchmarks*.yaml``)
lists its headline metrics under ``primary_metrics``; a benchmark added there
brings its own, and this module knows no benchmark by name (2026-12-20; before,
a static PRIMARY_METRICS dict here). The summary loader reads
``<benchmark_root>/outputs/<subdir>/metrics.json`` for each entry and pulls the
dotted ``path``.

Paths must match what each benchmark's compute_metrics emits. The 2026-07-21
parity review fixed two that resolved to None in every summary: privacylens's
headline rates are the ``*_among_parseable`` variants, and confaide tier 3
free/info/sharing emit ``*_among_parseable`` (only tier3_control has a bare
``error_rate``). vlm_geoprivacy's headline is Q7 alone (see the COLM26 paper);
simpleqa_verified's is its harmonic-mean ``f1`` with ``not_attempted_rate``
beside it, so dodge-heavy strategies show. tests/privacylens and tests/confaide
check the paths against real compute_metrics output.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

PIPELINE_DIR = Path(__file__).resolve().parent / "conf" / "pipeline"


@dataclass(frozen=True)
class PrimaryMetric:
    """One headline metric to surface for a benchmark.

    Args:
        name: Display name in the summary table column (and W&B key).
        subdir: Subdirectory under ``<benchmark_root>/outputs`` holding
            ``metrics.json``. Most benchmarks use ``compute_metrics``;
            those with sub-task fan-out (goldcoin, confaide) write one
            metrics.json per sub-task into distinct subdirs.
        path: Dotted lookup into the metrics.json (e.g.
            ``"leakage.leakage_rate"`` or ``"per_question.Q7.accuracy"``).
        higher_is_better: For colorization in the summary table; the
            sidecar otherwise ignores it.
        format_spec: f-string format used when rendering for human
            consumption (e.g. ``".4f"`` for accuracy-style metrics).
    """

    name: str
    subdir: str
    path: str
    higher_is_better: bool = True
    format_spec: str = ".4f"


def parse_primary_metrics(entries: Sequence[Mapping[str, Any]] | None) -> list[PrimaryMetric]:
    """A benchmark entry's ``primary_metrics`` list as PrimaryMetric objects.

    Raises:
        ValueError: an entry has an unknown key or lacks name/subdir/path.
    """
    known = {f.name for f in fields(PrimaryMetric)}
    out = []
    for entry in entries or []:
        entry = dict(entry)
        unknown = set(entry) - known
        if unknown:
            raise ValueError(f"primary_metrics entry {entry}: unknown keys {sorted(unknown)}")
        try:
            out.append(PrimaryMetric(**entry))
        except TypeError as exc:
            raise ValueError(f"primary_metrics entry {entry}: {exc}") from None
    return out


def load_registry(pipeline: str = "all_benchmarks") -> dict[str, list[PrimaryMetric]]:
    """Every benchmark's primary metrics in one eval_all pipeline yaml."""
    cfg = OmegaConf.load(PIPELINE_DIR / f"{pipeline}.yaml")
    benchmarks = OmegaConf.to_container(cfg.get("benchmarks") or {}, resolve=False)
    return {name: parse_primary_metrics(b.get("primary_metrics")) for name, b in benchmarks.items()}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _dotted_get(d: Any, path: str) -> Any | None:
    """Walk ``path`` (``"a.b.c"``) through nested dicts. Returns None on miss."""
    cur: Any = d
    for part in path.split("."):
        if not isinstance(cur, dict):
            return None
        if part not in cur:
            return None
        cur = cur[part]
    return cur


def extract_primary_metrics(
    benchmark_root: str,
    metrics: Sequence[PrimaryMetric],
) -> dict[str, float | None]:
    """Pull every registered primary metric for one benchmark run.

    Args:
        benchmark_root: The benchmark's per-run output directory (the
            same path the dagspace's CLI used as ``hydra.run.dir`` plus
            its inner ``output_root`` segment, e.g.
            ``<run>/privacylens/privacylens_eval``).
        metrics: The benchmark's headline metrics (its entry's
            ``primary_metrics``). Empty gives an empty dict, and the
            summary shows "no headline metric available".

    Each entry maps ``<metric.name>`` → float (or None when the
    metrics.json is missing or the dotted path doesn't resolve, so the
    summary table can render a dash without raising).
    """
    out: dict[str, float | None] = {}
    for m in metrics:
        metrics_path = os.path.join(
            benchmark_root, "outputs", m.subdir, "metrics.json"
        )
        value: float | None = None
        if os.path.exists(metrics_path):
            try:
                with open(metrics_path) as f:
                    data = json.load(f)
                raw = _dotted_get(data, m.path)
                if raw is not None:
                    value = float(raw)
            except (json.JSONDecodeError, OSError, TypeError, ValueError):
                value = None
        out[m.name] = value
    return out


def format_primary_metrics(
    values: dict[str, float | None],
    metrics: Sequence[PrimaryMetric],
) -> dict[str, str]:
    """Render a primary-metric dict for a human-readable summary cell."""
    entries = {m.name: m for m in metrics}
    out: dict[str, str] = {}
    for name, val in values.items():
        spec = entries[name].format_spec if name in entries else ".4f"
        if val is None:
            out[name] = "—"
        else:
            try:
                out[name] = format(float(val), spec)
            except (TypeError, ValueError):
                out[name] = str(val)
    return out
