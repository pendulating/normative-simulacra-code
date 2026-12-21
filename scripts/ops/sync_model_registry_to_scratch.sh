#!/usr/bin/env bash
# Mirror canonical zoo models to node-local /scratch (the model "registry").
#
# Same marker convention as sync_venv_to_scratch.sh / activate_stage_venv.sh:
# each mirror carries <mirror>/.sync_complete with a `src=<zoo path>` line,
# and dagspaces.common.model_registry redirects model loads to the mirror
# only when that marker matches. No marker (or a mismatched one) → stages
# fall back to the NFS zoo path, so a partial or interrupted sync is safe.
#
# Usage:
#   scripts/ops/sync_model_registry_to_scratch.sh              # the models of TEXT_FORWARD_MIRROR_MODELS
#   scripts/ops/sync_model_registry_to_scratch.sh NAME [...]   # specific zoo dirs
#
# The keys come from server.env (same as image-forward's script):
#   TEXT_FORWARD_MODEL_ZOO       the zoo folder (necessary)
#   TEXT_FORWARD_MODEL_REGISTRY  the mirror folder (default /scratch/$USER/registry/models)
#   TEXT_FORWARD_MIRROR_MODELS   the zoo folder names to mirror, with a space between them
#
# Run once per node, from the project root:
#   sbatch -p <partition> -w <node> -c 4 --mem=8G \
#     --wrap "bash $PWD/scripts/ops/sync_model_registry_to_scratch.sh"
#
# Zoo models are immutable once downloaded; if one IS ever replaced in place,
# re-run this script on every node (mirrors do not check freshness).
set -euo pipefail

# The site keys of server.env (a key the shell already sets wins). Old
# TRAWLER_/UAIR_ names still work (dagspaces/common/env_names.py).
source "$(dirname "${BASH_SOURCE[0]}")/load_server_env.sh"
ZOO="${TEXT_FORWARD_MODEL_ZOO:?set TEXT_FORWARD_MODEL_ZOO in server.env}"
REG="${TEXT_FORWARD_MODEL_REGISTRY:-/scratch/$USER/registry/models}"

if [ "$#" -gt 0 ]; then
  MODELS=("$@")
else
  read -r -a MODELS <<< "${TEXT_FORWARD_MIRROR_MODELS:-}"
fi
if [ "${#MODELS[@]}" -eq 0 ]; then
  echo "sync_model_registry: no models. Give the names, or set TEXT_FORWARD_MIRROR_MODELS in server.env." >&2
  exit 2
fi

mkdir -p "$REG"
for name in "${MODELS[@]}"; do
  SRC="$ZOO/$name"
  DST="$REG/$name"
  if [ ! -d "$SRC" ]; then
    echo "sync_model_registry: skip $name — $SRC not found" >&2
    continue
  fi
  mkdir -p "$DST"
  if [ -f "$DST/.sync_complete" ] && ! grep -q "src=$SRC\$" "$DST/.sync_complete"; then
    echo "sync_model_registry: refusing $name — $DST mirrors a different source:" >&2
    sed 's/^/  /' "$DST/.sync_complete" >&2
    continue
  fi
  (
    flock -n 9 || { echo "sync_model_registry: skip $name — another sync holds the lock"; exit 0; }
    rm -f "$DST/.sync_complete"
    echo "sync_model_registry: syncing $name ..."
    rsync -a --delete --exclude=/.sync_complete --exclude=/.sync_lock "$SRC/" "$DST/"
    files=$(find "$DST" -type f ! -name '.sync_lock' | wc -l)
    bytes=$(du -sb "$DST" | cut -f1)
    {
      echo "src=$SRC"
      echo "host=$(hostname -s)"
      echo "date=$(date -Is)"
      echo "files=$files bytes=$bytes"
    } > "$DST/.sync_complete"
    echo "sync_model_registry: done $name ($files files, $bytes bytes)"
  ) 9>"$DST/.sync_lock"
done
echo "sync_model_registry: complete on $(hostname -s) → $REG"
