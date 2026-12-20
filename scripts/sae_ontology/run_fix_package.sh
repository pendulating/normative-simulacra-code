#!/usr/bin/env bash
# Frozen-plan experiment chain (prereg 2026-08-22, ratified 2026-08-23).
#
# Single-GPU SERIAL chain on the node that holds /scratch/$USER (node-local,
# invisible to SLURM — same constraint as run_width_ladder.sh):
#
#   D  cross-family judge: Qwen3.5-9B via vLLM over the six exported snippet
#      JSONs (prose + prompted × three widths)          ~30–60 min
#   C  placebo caches (probe/train/hold) + ladder fits  ~1.3 h + ~1.7 h
#   B  prompted w08192_x2 budget control (prereg §4)    ~2.1 h
#   E  OOD-book ladder, PROMPTED state, labelled books
#      excluded from train (prereg §1 + amendment)      ~1.3 h + ~1.7 h
#      then interpretation of every new arm against the labelled probe
#
# Idempotent: finished caches / fits / judgements are skipped, so rerunning
# the script resumes where it stopped.
#
#   nohup scripts/sae_ontology/run_fix_package.sh > logs/fix_package.log 2>&1 &

set -uo pipefail

PROJECT_ROOT="${TEXT_FORWARD_PROJECT_ROOT:-${TRAWLER_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
CACHE_PY=$PROJECT_ROOT/.venv-vllm025cu129/bin/python
VLLM=$PROJECT_ROOT/.venv-vllm025cu129/bin/vllm
SAE_PY=$PROJECT_ROOT/.venv-sae-cu129/bin/python

SCRATCH=/scratch/$USER
PROSE=$SCRATCH/sae_ladder
PROMPTED=$SCRATCH/sae_prompted
PLACEBO=$SCRATCH/sae_placebo
OOD=$SCRATCH/sae_ood
PHASE_B=$SCRATCH/sae_ontology/phase_b

PLACEBO_YAML=research/dagspaces/sae_ontology/conf/prompt/placebo_style_analysis.yaml
QWEN=/share/ju/matt/zoo/models/Qwen3.5-9B
PORT=8002
ARMS=w00512,w02048,w08192

export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
# torchcodec in the canonical venv needs the pinned FFmpeg runtime
export LD_LIBRARY_PATH="/share/ju/matt/zoo/ffmpeg-libs/n7.1/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$PROJECT_ROOT" || exit 1
mkdir -p logs

stage() { echo ""; echo "[chain] === $1 at $(date)"; }

interpret () {  # runs_root tag probe_dir
  local runs_root=$1 tag=$2 probe=$3
  local root out
  root="$(dirname "$runs_root")"
  out="$root/interpret/$tag"
  if [ -f "$out/interpret_summary.json" ]; then
    echo "[chain] interpret $root/interpret/$tag exists, skip"
    return 0
  fi
  "$SAE_PY" scripts/sae_ontology/interpret_top_activations.py \
      --sae "$runs_root/$tag/sae" \
      --cache "$probe/cache" --token-index "$probe/token_index.parquet" \
      --label-spans "$PHASE_B/label_spans.parquet" \
      --ontology "$PHASE_B/ontology.parquet" \
      --chunks "$PHASE_B/probe_chunks_labelled.parquet" \
      --out "$out" --k 32 --topn 64 --show 8 \
      > "$root/interpret_$tag.log" 2>&1
  echo "[chain] interpret $(basename "$root")/$tag exit=$?"
}

# ── D: cross-family judge ──────────────────────────────────────────────────
JUDGE_TODO=0
for root in "$PROMPTED" "$PROSE"; do for tag in w00512 w02048 w08192; do
  [ -f "$root/judge/${tag}_scored_qwen.json" ] || JUDGE_TODO=1
done; done

if [ "$JUDGE_TODO" -eq 1 ]; then
  stage "D: serving Qwen3.5-9B on :$PORT (cross-family judge)"
  "$VLLM" serve "$QWEN" --port "$PORT" \
      --gpu-memory-utilization 0.92 --max-model-len 8192 \
      > logs/judge_server.log 2>&1 &
  SERVER_PID=$!
  UP=0
  for _ in $(seq 1 120); do
    if curl -sf "http://localhost:$PORT/health" >/dev/null; then UP=1; break; fi
    sleep 5
  done
  if [ "$UP" -eq 1 ]; then
    for root in "$PROMPTED" "$PROSE"; do for tag in w00512 w02048 w08192; do
      [ -f "$root/judge/${tag}_scored_qwen.json" ] && continue
      "$SAE_PY" scripts/sae_ontology/judge_features.py \
          --input "$root/judge/$tag.json" \
          --out "$root/judge/${tag}_scored_qwen.json" \
          --base-url "http://localhost:$PORT" --judge-model "$QWEN" \
          > "logs/judge_$(basename "$root")_$tag.log" 2>&1
      echo "[chain] judge $(basename "$root")/$tag exit=$?"
    done; done
  else
    echo "[chain] judge server FAILED to come up — see logs/judge_server.log"
  fi
  kill "$SERVER_PID" 2>/dev/null
  wait "$SERVER_PID" 2>/dev/null
  sleep 15   # let VRAM drain before the training stages
else
  stage "D: cross-family judge already complete, skip"
fi

# ── C: placebo caches + fits (prereg §3) ───────────────────────────────────
stage "C: placebo caches (style-analysis instruction, orthogonal topic)"
for split in probe train hold; do
  if [ -d "$PLACEBO/$split/cache" ]; then
    echo "[chain] placebo $split cache exists, skip"
    continue
  fi
  "$CACHE_PY" scripts/sae_ontology/build_prompted_cache.py \
      --split "$split" --out "$PLACEBO" --prompt "$PLACEBO_YAML" || exit 1
done

stage "C: placebo ladder fits"
if [ ! -d "$PLACEBO/runs/w08192/sae" ]; then
  "$SAE_PY" scripts/sae_ontology/train_width_ladder.py \
      --train "$PLACEBO/train/cache" --hold "$PLACEBO/hold/cache" \
      --out "$PLACEBO/runs" --only "$ARMS" || exit 1
fi

# ── B: budget control on the prompted ladder (prereg §4) ───────────────────
stage "B: prompted w08192_x2 (40k steps)"
if [ ! -d "$PROMPTED/runs/w08192_x2/sae" ]; then
  "$SAE_PY" scripts/sae_ontology/train_width_ladder.py \
      --train "$PROMPTED/train/cache" --hold "$PROMPTED/hold/cache" \
      --out "$PROMPTED/runs" --only w08192_x2 || exit 1
fi

# ── E: OOD-book ladder, prompted state (prereg §1 + amendment 2026-08-23) ──
stage "E: OOD caches (CI prompt, labelled books excluded from train)"
for split in hold train; do
  if [ -d "$OOD/$split/cache" ]; then
    echo "[chain] ood $split cache exists, skip"
    continue
  fi
  "$CACHE_PY" scripts/sae_ontology/build_prompted_cache.py \
      --split "$split" --out "$OOD" --exclude-labelled-books || exit 1
done

stage "E: OOD ladder fits"
if [ ! -d "$OOD/runs/w08192/sae" ]; then
  "$SAE_PY" scripts/sae_ontology/train_width_ladder.py \
      --train "$OOD/train/cache" --hold "$OOD/hold/cache" \
      --out "$OOD/runs" --only "$ARMS" || exit 1
fi

# ── Interpretations + summaries ────────────────────────────────────────────
stage "interpret: placebo arms (vs its own probe cache)"
for t in w00512 w02048 w08192; do
  interpret "$PLACEBO/runs" "$t" "$PLACEBO/probe"
done

stage "interpret: prompted x2 arm"
interpret "$PROMPTED/runs" w08192_x2 "$PROMPTED/probe"

stage "interpret: OOD arms (labelled books are pure OOD here)"
for t in w00512 w02048 w08192; do
  interpret "$OOD/runs" "$t" "$PROMPTED/probe"
done

"$SAE_PY" scripts/sae_ontology/summarise_ladder.py --out "$PLACEBO" || true
"$SAE_PY" scripts/sae_ontology/summarise_ladder.py --out "$PROMPTED" || true
"$SAE_PY" scripts/sae_ontology/summarise_ladder.py --out "$OOD" || true

echo ""
echo "[chain] DONE at $(date)"
