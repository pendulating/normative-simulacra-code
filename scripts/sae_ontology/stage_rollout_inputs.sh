#!/bin/bash
# Copy the phase-B outputs off node-local /scratch onto /share, so the rollout
# stages can run on a node with a 48 GB card.
#
# ⚠️ Run this ON the node that holds /scratch/$USER/sae_ontology (the node the
# phase-B DAG ran on). It is a no-op anywhere else and will fail loudly.
set -euo pipefail
SRC="/scratch/${USER}/sae_ontology/phase_b"
DST="${TEXT_FORWARD_PROJECT_ROOT:-${TRAWLER_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}/outputs/sae_rollouts/inputs"
[ -d "$SRC" ] || { echo "no $SRC on $(hostname) — wrong node" >&2; exit 1; }
mkdir -p "$DST"
for f in probe_chunks_labelled.parquet label_spans.parquet ontology.parquet; do
    cp -v "$SRC/$f" "$DST/$f"
done

# ⚠️ Drop the dead L0 ("sphere") level. The phase-B outputs on /scratch predate
# its removal on 2026-08-20, and `interpret_top_activations.py` reads the levels
# out of the ontology file — so an un-filtered copy would put spheres back into
# a results table. L1 is the root, so its parent_id is cleared too.
python - "$DST" <<'PYEOF'
import sys, pandas as pd
d = sys.argv[1]
for name in ("label_spans", "ontology"):
    path = f"{d}/{name}.parquet"
    df = pd.read_parquet(path)
    n0 = int((df["level"] == "L0").sum())
    if not n0:
        continue
    df = df[df["level"] != "L0"].copy()
    if "parent_id" in df.columns:
        df.loc[df["level"] == "L1", "parent_id"] = ""
    df.to_parquet(path, index=False)
    print(f"[stage] {name}: dropped {n0} L0 rows")
PYEOF
