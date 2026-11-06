#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

usage() {
  cat <<'USAGE'
Usage: scripts/variants.sh [base|v2|v3|reg|regb|regbn|regbs|mixb ...]

Trains and evaluates each variant end to end, one after another. Nothing is shared
between them: separate run directories, separate band statistics and separate result
files, so one cannot influence the other.

  base   target as published, uniform loss weighting
  v2     residual target (difference from the least cloudy input), min-SNR weighting
  v3     v2 with v-prediction (the model must estimate the clear image even at high noise)
  reg    the same UNet as a one-pass L1 regression on the residual target (no diffusion)

With no argument it runs both. Settings such as EPOCHS or BATCH_SIZE apply to each.

  EPOCHS=100 BATCH_SIZE=16 scripts/variants.sh
  scripts/variants.sh v2
USAGE
}
[[ "${1:-}" == -h || "${1:-}" == --help ]] && { usage; exit 0; }

LIST="${*:-base v2}"
for v in $LIST; do
  case "$v" in base|v2|v3|reg|regb|regbn|regbs|mixb) ;; *) fail "Unknown variant '$v' (expected base, v2, v3, reg, regb, regbn, regbs or mixb)" ;; esac
done

for v in $LIST; do
  say "=== variant $v ==="
  VARIANT="$v" "$ROOT/scripts/train.sh" --fresh
  VARIANT="$v" "$ROOT/scripts/report.sh"
done

say "Side by side"
ROOT="$ROOT" "$PY" - <<'PYEOF'
import glob, json, os

root = os.environ["ROOT"]
rows = sorted(glob.glob(os.path.join(root, "results_diffusion", "*.json")))
print(f"{'result':<28} {'RMSE':>8} {'PSNR':>7} {'SSIM':>7} {'SAM':>7}")
for f in rows:
    d = json.load(open(f))
    m = d["metrics"]
    print(f"{os.path.basename(f)[:-5]:<28} {m['RMSE']:8.4f} {m['PSNR']:7.2f} "
          f"{m['SSIM']:7.4f} {m['SAM']:7.2f}")
PYEOF
