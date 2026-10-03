set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN="$ROOT/run_training.sh"
PY="$ROOT/.venv/bin/python"

say()  { printf '\n\033[1;34m%s\033[0m\n' "$*"; }
fail() { printf '\033[1;31m%s\033[0m\n' "$*" >&2; exit 1; }

need_venv() {
  [[ -x "$PY" ]] || fail "No virtualenv yet. Run scripts/setup.sh first."
}

need_data() {
  local d="${DATA_DIR:-$HOME/data/SEN12MSCRTS}"
  compgen -G "$d/ROIs*" >/dev/null || fail "No dataset under $d. Run scripts/download.sh first."
}

keep_awake() {
  if [[ "$(uname)" == Darwin ]] && command -v caffeinate >/dev/null; then
    exec caffeinate -i "$@"
  else
    exec "$@"
  fi
}
