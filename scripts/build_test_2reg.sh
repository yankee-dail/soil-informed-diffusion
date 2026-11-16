#!/usr/bin/env bash
# Test caches for asiaWest and europa (official protocol) + UnCRtainTS predictions, then the
# 5-region official evaluation of least_cloudy and UnCRtainTS. Run from diffusion/.
# Terrain covariates (SRTM download) are NOT built here.
set -u
PY=../.venv/Scripts/python.exe
R=../results_diffusion/official
REGS=asiaWest,europa
step() { echo "== $(date '+%F %T') $*"; }

step "patch caches (cloud_cloudshadow_mask) for $REGS"
PYTHONPATH=. "$PY" ../sen12mscrts/eval_sen12mscrts.py --repo "../~/UnCRtainTS" --root2 D:/data/SEN12MSCRTS \
  --region "$REGS" --cloud_masks cloud_cloudshadow_mask --cache_dir ../patch_cache --batch_size 8 \
  --model least_cloudy --out ../results_diffusion/least_cloudy_cache_2reg.json > ../logs/cache_test_2reg.log 2>&1 \
  || { echo "cache build failed"; exit 1; }

for r in asiaWest europa; do
  step "official protocol $r"
  "$PY" official_protocol.py --region "$r" --split test > "../logs/official_protocol_$r.log" 2>&1 \
    || { echo "official_protocol $r failed"; exit 1; }
  tail -3 "../logs/official_protocol_$r.log"
done

step "UnCRtainTS predictions"
"$PY" unc_headroom.py --regions "$REGS" --split test --out "$R/unc_headroom_2reg" > ../logs/unc_headroom_2reg.log 2>&1 \
  || { echo "unc_headroom failed"; exit 1; }
for r in asiaWest europa; do
  c=$(ls -d ../patch_cache/test_${r}_t3_cloud_cloudshadow_mask_n*)
  mv "$R/unc_headroom_2reg_${r}_pred.npy" "$c/unc_pred.npy" && echo "  $c/unc_pred.npy"
done
cat "$R/unc_headroom_2reg.txt"

ALL=america,africa,asiaEast,asiaWest,europa
common=(--region "$ALL" --cloud_masks cloud_cloudshadow_mask --cache_dir ../patch_cache --protocol official --batch_size 8)
step "least_cloudy, 5 regions"
PYTHONPATH=. "$PY" ../sen12mscrts/eval_sen12mscrts.py "${common[@]}" --model least_cloudy \
  --out "$R/least_cloudy_5reg.json" > ../logs/official_least_cloudy_5reg.log 2>&1; echo "   exit $?"
step "UnCRtainTS (model 1), 5 regions"
PYTHONPATH=. UNC_COPY_CLEAR=-1 "$PY" ../sen12mscrts/eval_sen12mscrts.py "${common[@]}" --base_pred 1 \
  --model uncrtaints_adapter:predict_cached --out "$R/unc_cached_5reg.json" > ../logs/official_unc_cached_5reg.log 2>&1
echo "   exit $?"

"$PY" - <<'EOF' | tee "$R/table_5reg.md"
import json, os
R = "../results_diffusion/official/"
regs = ["america", "africa", "asiaEast", "asiaWest", "europa"]
print("Official protocol, 5 test regions\n")
print("| Method | n | RMSE | SSIM | SAM | RMSE excl. | " + " | ".join(regs) + " |")
print("|---|---|---|---|---|---|" + "---|" * len(regs))
for name, f in [("least_cloudy", "least_cloudy_5reg"), ("UnCRtainTS (model 1)", "unc_cached_5reg")]:
    p = R + f + ".json"
    if not os.path.exists(p):
        print(f"| {name} | (missing) |"); continue
    d = json.load(open(p)); m, e = d["metrics"], d["metrics_excl_identical"]
    print(f"| {name} | {d['n_samples']} | {m['RMSE']:.4f} | {m['SSIM']:.3f} | {m['SAM']:.2f} | {e['RMSE']:.4f} | "
          + " | ".join(f"{d['per_region'][r]['RMSE']:.4f}" for r in regs) + " |")
EOF
step "done"
