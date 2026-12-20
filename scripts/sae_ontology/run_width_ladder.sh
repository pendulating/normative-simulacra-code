#!/usr/bin/env bash
# Phase B4: more training tokens, then the SAE width ladder at a fixed step count.
#
# What this answers
# -----------------
# H1 of wiki/sae_ontology/README.md: a narrow dictionary should bind features to
# CONTEXTS (L1), a wide one to individual NORMS (L2). Every earlier width and
# `k` reading predates the dead-feature-window fix of 2026-08-16 and was taken on
# a dictionary that was 98% dead, so none of them tested H1 at all.
#
# Two changes over that run:
#   1. More UNIQUE tokens. The old cache held 5.4M, so a 40M-token fit was
#      ~7 epochs. The ladder cache is the whole top100 corpus (~15M train).
#   2. A FIXED step count across widths. Width is then the only thing that
#      moves. It does hand the wide arms fewer tokens per feature, which is
#      why the largest width also runs at 2x steps as a budget control.
#
# ⚠️ Everything here runs on ONE node. /scratch is node-local (VG00-scratch),
# so a SLURM job on another node cannot see the cache. Run this on the node
# that holds /scratch/$USER/sae_ladder.
#
#   nohup scripts/sae_ontology/run_width_ladder.sh > logs/sae_width_ladder.log 2>&1 &

set -uo pipefail

PROJECT_ROOT="${TEXT_FORWARD_PROJECT_ROOT:-${TRAWLER_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
OUT=${SAE_LADDER_OUT:-/scratch/$USER/sae_ladder}
PHASE_B=${SAE_PHASE_B:-/scratch/$USER/sae_ontology/phase_b}
PROBE=${SAE_PROBE:-/scratch/$USER/sae_probe}

# Two venvs, on purpose. Gemma-4 loads only in the canonical one; SAELens
# cannot co-exist with the vLLM stack there. See slurm_sae_1x.yaml.
CACHE_PY=$PROJECT_ROOT/.venv-vllm025cu129/bin/python
SAE_PY=$PROJECT_ROOT/.venv-sae-cu129/bin/python

export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
# torchcodec in the canonical venv needs the pinned FFmpeg runtime
# (project_cu129_aux_package_build); without it the transformers import dies.
export LD_LIBRARY_PATH="/share/ju/matt/zoo/ffmpeg-libs/n7.1/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$PROJECT_ROOT"
mkdir -p "$OUT" logs

# ── Phase 1: the caches ───────────────────────────────────────────────────
# Held out first. It is 10% of the work and fails for every reason the train
# build would, so a bad path or a missing library costs 7 minutes, not 70.
for split in hold train; do
  if [ -d "$OUT/$split/cache" ]; then
    echo "[ladder] $split cache exists, skipping"
    continue
  fi
  echo "[ladder] building the $split cache at $(date)"
  "$CACHE_PY" scripts/sae_ontology/build_ladder_cache.py \
      --out "$OUT" --split "$split" --shard-rows 1024 || exit 1
done

# ── Phase 2: the ladder ───────────────────────────────────────────────────
echo "[ladder] training at $(date)"
# SAE_LADDER_ONLY restricts which arms run, e.g. "w00512,w02048,w08192" to
# match the three the prose ladder actually completed. Empty = every arm,
# which is the original behaviour and includes the two 32,768 arms that the
# 2026-08-17 run had to cut after 3.2 h.
ONLY_ARG=()
if [ -n "${SAE_LADDER_ONLY:-}" ]; then
  ONLY_ARG=(--only "$SAE_LADDER_ONLY")
  echo "[ladder] restricted to arms: $SAE_LADDER_ONLY"
fi
"$SAE_PY" scripts/sae_ontology/train_width_ladder.py \
    --train "$OUT/train/cache" --hold "$OUT/hold/cache" --out "$OUT/runs" \
    "${ONLY_ARG[@]}" || exit 1

# ── Phase 3: what each dictionary detects ─────────────────────────────────
for run in "$OUT"/runs/*/sae; do
  [ -d "$run" ] || continue
  tag=$(basename "$(dirname "$run")")
  echo "[ladder] interpreting $tag at $(date)"
  "$SAE_PY" scripts/sae_ontology/interpret_top_activations.py \
      --sae "$run" \
      --cache "$PROBE/cache" --token-index "$PROBE/token_index.parquet" \
      --label-spans "$PHASE_B/label_spans.parquet" \
      --ontology "$PHASE_B/ontology.parquet" \
      --chunks "$PHASE_B/probe_chunks_labelled.parquet" \
      --out "$OUT/interpret/$tag" --k 32 --topn 64 --show 8 \
      > "$OUT/interpret_$tag.log" 2>&1
  echo "[ladder]   exit=$? -> $OUT/interpret/$tag"
done

"$SAE_PY" scripts/sae_ontology/summarise_ladder.py --out "$OUT" || true
echo "[ladder] DONE at $(date)"
