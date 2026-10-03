"""Arm-for-arm contrast between two width ladders.

The prose ladder (2026-08-17) and the prompted ladder (2026-08-21) share
everything except one thing: whether the model had the contextual-integrity
instruction in context while it read the chunk. Same widths, same `k`, same
step count, same book split, same probe labels, same rotation nulls. So the
difference between them is attributable, and this prints it.

⚠️ Read the RATIO, never the raw count. A wider dictionary binds more features
at every level simply because it has more features, and a more common label is
easier to bind. `ratio = observed / within-book-null` is what holds both fixed,
and it is the number the 08-17 read was taken on.

⚠️ H1 lives in the L2 column. H1 says a WIDE dictionary should bind features to
individual NORMS. On prose L2 was flat at 1.10-1.15x null at every width, which
is what made H1 unsupported. If task framing changes anything it has to change
that column, and a rising L1 alone does not rescue it.

    python scripts/sae_ontology/compare_ladders.py \\
        --a /scratch/$USER/sae_ladder --a-name prose \\
        --b /scratch/$USER/sae_prompted --b-name prompted
"""

from __future__ import annotations

import argparse
import json
import os

LEVELS = ("L1", "L2", "L3")


def load(path: str) -> dict:
    summary = os.path.join(path, "ladder_summary.json")
    if not os.path.exists(summary):
        raise SystemExit(f"no ladder_summary.json under {path} — run summarise_ladder.py")
    return {row["tag"]: row for row in json.load(open(summary))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--a-name", default="A")
    ap.add_argument("--b-name", default="B")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    a, b = load(args.a), load(args.b)
    tags = [t for t in sorted(set(a) & set(b))]
    if not tags:
        raise SystemExit(f"no shared arms between {args.a} and {args.b}")
    missing = sorted((set(a) | set(b)) - set(tags))
    if missing:
        # Never let a partial ladder read as a complete comparison.
        print(f"⚠️ arms present in only one ladder, EXCLUDED: {missing}")

    rows = []
    print(f"\nbound-feature ratio (observed / within-book null), {args.a_name} -> {args.b_name}")
    header = "  arm       alive%          " + "".join(f"{l:>22}" for l in LEVELS)
    print(header)
    for tag in tags:
        ra, rb = a[tag], b[tag]
        cells = []
        row = {"tag": tag, "d_sae": ra.get("d_sae")}
        for level in LEVELS:
            va, vb = ra.get(f"{level}_ratio"), rb.get(f"{level}_ratio")
            if va is None or vb is None:
                cells.append(f"{'n/a':>22}")
                continue
            cells.append(f"{va:>8.2f} ->{vb:>6.2f} ({vb - va:+.2f})")
            row[f"{level}_a"] = va
            row[f"{level}_b"] = vb
            row[f"{level}_delta"] = round(vb - va, 3)
        print(
            f"  {tag:9s} {ra.get('alive_pct', 0):5.1f}->{rb.get('alive_pct', 0):5.1f}  "
            + "".join(cells)
        )
        rows.append(row)

    print("\n⚠️ H1 is the L2 column. On prose it was flat at 1.10-1.15x at every")
    print("   width, which is why H1 was unsupported. A rising L1 does not rescue it.")
    l2 = [r for r in rows if "L2_delta" in r]
    if l2:
        best = max(l2, key=lambda r: r["L2_delta"])
        print(
            f"   largest L2 move: {best['tag']} {best['L2_a']:.2f} -> "
            f"{best['L2_b']:.2f} ({best['L2_delta']:+.2f})"
        )
    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"a": args.a_name, "b": args.b_name, "arms": rows}, fh, indent=2)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
