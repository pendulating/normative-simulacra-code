# Sourced (not executed). Export the keys of server.env into this shell.
# Ported from image-forward (scripts/load_server_env.sh).
#
# A SLURM job does not always get the environment of the process that
# submitted it. For example, an sbatch call through ssh, or a cluster that sets
# --export=NONE. This script gives the job the site keys again.
#
# The rules are the same as ensure_dotenv() in dagspaces/common/stage_utils.py:
#   - The project root is $TEXT_FORWARD_PROJECT_ROOT, or else the first folder
#     at or above the current folder with server.env or with a pyproject.toml
#     that has [tool.text-forward], or else the framework checkout.
#   - The file is $TEXT_FORWARD_SERVER_ENV, or else <project root>/server.env.
#   - A key that the shell already sets is not overwritten.
#   - Lines are KEY=value, with an optional "export " and optional quotes.
#   - The script does not expand $VAR in a value.

_tfe_home="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
_tfe_root="${TEXT_FORWARD_PROJECT_ROOT:-}"
if [ -z "$_tfe_root" ]; then
  _tfe_dir="$PWD"
  while :; do
    if [ -f "$_tfe_dir/server.env" ] || { [ -f "$_tfe_dir/pyproject.toml" ] \
         && grep -q '^\[tool\.text-forward\]' "$_tfe_dir/pyproject.toml"; }; then
      _tfe_root="$_tfe_dir"; break
    fi
    [ "$_tfe_dir" = "/" ] && break
    _tfe_dir="$(dirname "$_tfe_dir")"
  done
  _tfe_root="${_tfe_root:-$_tfe_home}"
fi
_tfe_file="${TEXT_FORWARD_SERVER_ENV:-$_tfe_root/server.env}"
if [ -f "$_tfe_file" ]; then
  while IFS= read -r _tfe_line || [ -n "$_tfe_line" ]; do
    _tfe_line="${_tfe_line#export }"
    case "$_tfe_line" in ''|'#'*) continue ;; esac
    _tfe_key="${_tfe_line%%=*}"
    _tfe_val="${_tfe_line#*=}"
    [[ "$_tfe_key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    [ -n "${!_tfe_key+x}" ] && continue
    # Remove 1 pair of quotes around the value.
    if [[ "$_tfe_val" =~ ^\"(.*)\"$ ]] || [[ "$_tfe_val" =~ ^\'(.*)\'$ ]]; then
      _tfe_val="${BASH_REMATCH[1]}"
    fi
    export "$_tfe_key=$_tfe_val"
  done < "$_tfe_file"
fi
if [ -z "${TEXT_FORWARD_PROJECT_ROOT:-}" ]; then
  export TEXT_FORWARD_PROJECT_ROOT="$_tfe_root"
fi
if [ -z "${TEXT_FORWARD_HOME:-}" ]; then
  export TEXT_FORWARD_HOME="$_tfe_home"
fi
# The old TRAWLER_/UAIR_ names in an older server.env still work.
source "$_tfe_home/scripts/ops/env_aliases.sh"
unset _tfe_home _tfe_root _tfe_dir _tfe_file _tfe_line _tfe_key _tfe_val
