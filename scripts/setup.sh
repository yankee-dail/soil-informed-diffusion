#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

REPO_DIR="${REPO:-$HOME/UnCRtainTS}"

say "Python environment"
[[ -x "$PY" ]] || python3 -m venv "$ROOT/.venv"
"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q -r "$ROOT/diffusion/requirements.txt" "numpy<2"

say "UnCRtainTS"
if [[ -d "$REPO_DIR/.git" ]]; then
  echo "already at $REPO_DIR"
else
  git clone https://github.com/PatrickTUM/UnCRtainTS "$REPO_DIR"
fi

say "Checks"
"$PY" - <<'PYEOF'
import torch
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print(f"torch {torch.__version__}, device {dev}")
import numpy, rasterio, pyproj, natsort
print(f"numpy {numpy.__version__}")
try:
    import s2cloudless
    print("s2cloudless ok")
except Exception as e:
    print(f"s2cloudless unavailable ({type(e).__name__}); use CLOUD_MASKS=cloud_cloudshadow_mask")
PYEOF

say "Smoke test"
STAGES="smoke" "$RUN"
