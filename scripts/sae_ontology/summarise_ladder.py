"""Collect the ladder into the one table that answers H1.

H1 says the ontology should descend as the dictionary widens: a narrow SAE binds
features to CONTEXTS (L1), a wide one to individual NORMS (L2). The test is the
share of the dictionary that is SPECIFIC to a label at each level — count over
d_sae, so a wider dictionary does not win by being wider — read against the
rotation null from the interpreter.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

LEVELS = ("L1", "L2", "L3")

# The gate the reading is taken at. Looser gates do not survive the rotation
# null: at share >= 0.5 / lift >= 2 the null reaches 87% of the observed
# top-level count, so that gate mostly measures how common a label is.
GATE = "share>=0.8,lift>=10.0"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate", default=GATE)
    ap.add_argument("--stat", default="fdr", choices=("fdr", "gate"))
    args = ap.parse_args()

    ladder_path = os.path.join(args.out, "runs", "ladder.json")
    ladder = json.load(open(ladder_path)) if os.path.exists(ladder_path) else []
    by_tag = {r["tag"]: r for r in ladder}

    rows = []
    for path in sorted(glob.glob(os.path.join(args.out, "interpret", "*", "interpret_summary.json"))):
        tag = os.path.basename(os.path.dirname(path))
        summary = json.load(open(path))
        train = by_tag.get(tag, {})
        row = {"tag": tag, "d_sae": summary["d_sae"], **{
            k: train.get(k) for k in ("steps", "alive", "alive_pct", "cos_centred", "cos_floor")
        }}
        # The FDR test, not the share/lift gate. Measured across the ladder the
        # strict gate returns zero at every width and every level, so it ranks
        # nothing; the per-feature binomial is the statistic with power here.
        if args.stat == "fdr":
            observed = summary.get("bound_features", {})
            nulls = summary.get("bound_features_null", {})
        else:
            cell = summary.get("gate_grid", {}).get(args.gate)
            observed = cell["observed"] if cell else summary["specific_features"]
            nulls = cell["null"] if cell else summary.get("specific_features_null", {})
        for level in LEVELS:
            n = observed.get(level, 0)
            null = nulls.get(level, 0)
            row[f"{level}_n"] = n
            row[f"{level}_null"] = null
            # Excess over the null, per 1000 features. Dividing by d_sae is what
            # stops a wide dictionary winning merely by holding more features.
            row[f"{level}_per_1k"] = round(1000 * (n - null) / summary["d_sae"], 2)
            row[f"{level}_ratio"] = round(n / null, 2) if null else None
        rows.append(row)

    rows.sort(key=lambda r: (r["d_sae"], r.get("steps") or 0))
    header = (
        f"{'tag':12}{'d_sae':>7}{'steps':>8}{'alive%':>8}{'cosC':>8}"
        + "".join(f"{level + '/1k':>10}" for level in LEVELS)
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['tag']:12}{r['d_sae']:7d}{r.get('steps') or 0:8d}"
            f"{r.get('alive_pct') or 0:8.1f}{r.get('cos_centred') or 0:8.4f}"
            + "".join(f"{r[level + '_per_1k']:10.2f}" for level in LEVELS)
        )
    label = "FDR 0.01 bound features" if args.stat == "fdr" else f"gate {args.gate}"
    print(f"\n{label}; the columns above are EXCESS over the null, per 1000 features.")
    print("observed / null (ratio):")
    for r in rows:
        print(
            f"  {r['tag']:12}"
            + "".join(
                f"  {level}={r[level + '_n']}/{r[level + '_null']}"
                f"({r[level + '_ratio']})" for level in LEVELS
            )
        )
    with open(os.path.join(args.out, "ladder_summary.json"), "w") as fh:
        json.dump(rows, fh, indent=2)
    print(f"\nwrote {os.path.join(args.out, 'ladder_summary.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
