#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv; need_data

D="$ROOT/diffusion"
export PYTHONPATH="$D:$ROOT/sen12mscrts:$ROOT"
DATA="${DATA_DIR:-$HOME/data/SEN12MSCRTS}"
OUT="${OUT:-$D/figure.png}"

args=()
for name in exp_terrain exp_noterrain; do
  ck="$D/runs/$name/last.pt"
  [[ -f "$ck" ]] || continue
  label="with terrain"; [[ "$name" == exp_noterrain ]] && label="no terrain"
  args+=(--ckpt "$ck" --label "$label")
done
[[ ${#args[@]} -gt 0 ]] || fail "No checkpoints under $D/runs. Train first."

say "Train vs test epsilon error"
for name in exp_terrain exp_noterrain; do
  ck="$D/runs/$name/last.pt"
  [[ -f "$ck" ]] && "$PY" "$D/check_overfit.py" --root "$DATA" --ckpt "$ck"
done

say "Metrics"
ROOT="$ROOT" "$PY" - <<'PYEOF'
import json, glob, os
rows = sorted(glob.glob(os.path.join(os.environ["ROOT"], "results_diffusion", "*.json")))
if not rows:
    print("no results yet - run scripts/eval.sh")
for f in rows:
    d = json.load(open(f)); m = d["metrics"]
    print(f"{os.path.basename(f):<28} n={d['n_samples']:<5} RMSE {m['RMSE']:.4f}  "
          f"PSNR {m['PSNR']:6.2f}  SSIM {m['SSIM']:.4f}  SAM {m['SAM']:.2f}")
PYEOF

say "Figure"
"$PY" "$D/make_figure.py" --root "$DATA" "${args[@]}" --n "${N:-4}" --out "$OUT"
