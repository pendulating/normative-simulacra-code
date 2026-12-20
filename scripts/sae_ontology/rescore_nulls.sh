#!/usr/bin/env bash
# Prereg §2 (2026-08-22, ratified 2026-08-23): rescore every existing interpret
# summary under the many-draw null — 100 random per-feature offsets, seed 0 —
# replacing the 3-deterministic-rotation denominators the ladders were born with.
#
# CPU-only: --reuse reads each arm's saved top_val/top_pos arrays, so no SAE
# forward and no GPU. Safe to run beside other work, but keep it off the GPU
# while the judge server holds VRAM.
#
# The old 3-shift summaries are preserved as interpret_summary_3shifts.json.
#
#   nohup scripts/sae_ontology/rescore_nulls.sh > logs/rescore_nulls.log 2>&1 &

set -uo pipefail

PROJECT_ROOT="${TEXT_FORWARD_PROJECT_ROOT:-${TRAWLER_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
SAE_PY=$PROJECT_ROOT/.venv-sae-cu129/bin/python
PHASE_B=/scratch/$USER/sae_ontology/phase_b

cd "$PROJECT_ROOT" || exit 1
mkdir -p logs

rescore () {  # root tag probe_dir
  local root=$1 tag=$2 probe=$3
  local out="$root/interpret/$tag"
  if [ ! -f "$out/top_val.npy" ]; then
    echo "[rescore] SKIP $out (no top_val.npy)"
    return 0
  fi
  if [ ! -f "$out/interpret_summary_3shifts.json" ]; then
    cp "$out/interpret_summary.json" "$out/interpret_summary_3shifts.json"
  fi
  echo "[rescore] $root/interpret/$tag (null-shifts=100 seed=0)"
  "$SAE_PY" scripts/sae_ontology/interpret_top_activations.py \
      --sae "$root/runs/$tag/sae" \
      --cache "$probe/cache" --token-index "$probe/token_index.parquet" \
      --label-spans "$PHASE_B/label_spans.parquet" \
      --ontology "$PHASE_B/ontology.parquet" \
      --chunks "$PHASE_B/probe_chunks_labelled.parquet" \
      --out "$out" --k 32 --topn 64 --show 8 --reuse \
      > "logs/rescore_$(basename "$root")_$tag.log" 2>&1
  echo "[rescore]   exit=$? -> $out/interpret_summary.json"
}

for tag in w00512 w02048 w08192; do
  rescore /scratch/$USER/sae_ladder   "$tag" /scratch/$USER/sae_probe
  rescore /scratch/$USER/sae_prompted "$tag" /scratch/$USER/sae_prompted/probe
done

echo "[rescore] DONE at $(date)"
