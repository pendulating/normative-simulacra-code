#!/usr/bin/env bash
# Stage-D retry: cross-family judge only (Qwen3.5-9B via vLLM).
#
# Split out of run_fix_package.sh after the first attempt's 10-minute health
# window expired during vLLM/torch.compile warmup on the A5000. This variant
# waits up to 45 minutes and boots with --enforce-eager (skip CUDA graph
# capture): judging six snippet JSONs is light, eager mode is plenty.
#
# Idempotent: skips arms whose *_scored_qwen.json already exists.
#
#   setsid nohup scripts/sae_ontology/run_judge_stage.sh \
#       < /dev/null > logs/judge_stage.log 2>&1 &

set -uo pipefail

PROJECT_ROOT="${TEXT_FORWARD_PROJECT_ROOT:-${TRAWLER_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
VLLM=$PROJECT_ROOT/.venv-vllm025cu129/bin/vllm
SAE_PY=$PROJECT_ROOT/.venv-sae-cu129/bin/python

SCRATCH=/scratch/$USER
PROSE=$SCRATCH/sae_ladder
PROMPTED=$SCRATCH/sae_prompted
QWEN=/share/ju/matt/zoo/models/Qwen3.5-9B
PORT=8002

export PYTHONUNBUFFERED=1
cd "$PROJECT_ROOT" || exit 1
mkdir -p logs

TODO=0
for root in "$PROMPTED" "$PROSE"; do for tag in w00512 w02048 w08192; do
  [ -f "$root/judge/${tag}_scored_qwen.json" ] || TODO=1
done; done
if [ "$TODO" -eq 0 ]; then
  echo "[judge] all six scored_qwen.json exist, nothing to do"
  exit 0
fi

echo "[judge] serving $QWEN on :$PORT at $(date)"
"$VLLM" serve "$QWEN" --port "$PORT" \
    --gpu-memory-utilization 0.92 --max-model-len 8192 \
    --enforce-eager \
    > logs/judge_server.log 2>&1 &
SERVER_PID=$!

UP=0
for _ in $(seq 1 540); do   # 45 minutes
  if curl -sf "http://localhost:$PORT/health" >/dev/null; then UP=1; break; fi
  # bail early if the launcher itself died
  kill -0 "$SERVER_PID" 2>/dev/null || break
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
    echo "[judge] $(basename "$root")/$tag exit=$?"
  done; done
else
  echo "[judge] server FAILED to come up within 45 min — see logs/judge_server.log"
fi

kill "$SERVER_PID" 2>/dev/null
# EngineCore is a separate child; make sure VRAM actually drains before returning
sleep 10
pkill -f "vllm serve $QWEN" 2>/dev/null
for _ in $(seq 1 24); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "${used%% *}" -lt 1000 ] && break
  sleep 5
done
echo "[judge] DONE at $(date)"
