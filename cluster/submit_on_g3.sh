#!/usr/bin/env bash
# Run a dagspace driver on the g3 cluster, as a small CPU job there.
#
#   cluster/submit_on_g3.sh <module> [hydra overrides...]
#   cluster/submit_on_g3.sh dagspaces.goldcoin_hipaa.cli pipeline=full_eval model=qwen3.5-9b/instruct
#   cluster/submit_on_g3.sh dagspaces.eval_all.cli --multirun +sweep=<name>
#
# Why: this login node's default SLURM cluster is unicorn. The driver submits
# the stage jobs with submitit, and submitit follows them with a plain
# `sacct -j <id>`, which ignores SLURM_CLUSTERS and here returns a unicorn job
# with the same id. Inside a g3 job the default cluster is g3, so the stage jobs
# land on g3 and are tracked correctly. The driver uses g3's own slurm client
# (not the ~/.local/bin shims, which ssh to unicorn-login-04).
#
# The driver job takes no GPU, so it does not use the nissenbaum 1-GPU cap.
# Settings (env): G3_ACCOUNT (nissenbaum), G3_QOS (nissenbaum), G3_TIME
# (1-00:00:00, the QOS limit), G3_MEM (32G), G3_CPUS (4). G3_DRY_RUN=1 prints
# the job script instead of submitting it.
set -euo pipefail

if [ $# -lt 1 ]; then
    sed -n '2,7p' "$0" >&2
    exit 2
fi

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${TEXT_FORWARD_DRIVER_PYTHON:-$REPO/.venv-vllm025cu129/bin/python}"
MODULE="$1"; shift
LOGS="$REPO/outputs/drivers"
mkdir -p "$LOGS"
PREFIX="${TEXT_FORWARD_JOB_PREFIX:-$(sed -n 's/^TEXT_FORWARD_JOB_PREFIX=//p' "$REPO/server.env" 2>/dev/null | tail -1)}"
NAME="${PREFIX:-$USER}-driver-${MODULE//./_}"

ARGS=""
for a in "$@"; do ARGS+=" $(printf '%q' "$a")"; done

SCRIPT="$LOGS/.submit-$(date +%Y%m%d-%H%M%S)-$$.sbatch"
cat > "$SCRIPT" <<EOF
#!/bin/bash
#SBATCH --job-name=$NAME
#SBATCH --account=${G3_ACCOUNT:-nissenbaum}
#SBATCH --qos=${G3_QOS:-nissenbaum}
#SBATCH --cpus-per-task=${G3_CPUS:-4}
#SBATCH --mem=${G3_MEM:-32G}
#SBATCH --time=${G3_TIME:-1-00:00:00}
#SBATCH --output=$LOGS/%x-%j.out
set -euo pipefail
cd $(printf '%q' "$REPO")
export PATH=/usr/local/slurm/current/bin:\$PATH
export HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
echo "HOST=\$(hostname) CLUSTER=\${SLURM_CLUSTER_NAME:-?} sbatch=\$(command -v sbatch)"
exec $(printf '%q' "$PYTHON") -m $(printf '%q' "$MODULE")$ARGS
EOF

if [ -n "${G3_DRY_RUN:-}" ]; then cat "$SCRIPT"; rm -f "$SCRIPT"; exit 0; fi

# sbatch reads the script here and sends it to g3; the native client, not a shim.
SBATCH="$(command -v /usr/local/slurm/current/bin/sbatch || command -v sbatch)"
"$SBATCH" -M g3 "$SCRIPT"
echo "log: $LOGS/$NAME-<jobid>.out"
