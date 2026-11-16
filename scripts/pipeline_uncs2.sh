#!/usr/bin/env bash
# The UnCRtainTS correction head, second version (uncs2): our own s2cloudless masks as input, the
# official target rule in training (an input with s2cloudless coverage 0 is the target), checkpoints
# selected on the official val protocol. Waits for s2cloudless_cache.py, trains, then evaluates on the
# 3 test regions that have terrain. Run from diffusion/.
set -u
PY=../.venv/Scripts/python.exe
C=../patch_cache
R=../results_diffusion/official
OUT=runs/uncs2_terrain_america-africa-asiaEast
step() { echo "== $(date '+%F %T') $*"; }
wait_s2c() {  # wait_s2c <glob>...
  for g in "$@"; do for d in $C/$g; do
    until [ -f "$d/coverage_s2c.npy" ]; do sleep 60; done
  done; done
}

step "waiting for train/val s2cloudless masks"
wait_s2c "train_*" "val_*"

if [ ! -f "$OUT/best.pt" ]; then
  step "training $OUT"
  "$PY" train.py --repo "../~/UnCRtainTS" --root D:/data/SEN12MSCRTS --region america,africa,asiaEast \
    --epochs 15 --batch_size 16 --patch 128 --base_ch 48 --num_workers 4 --cloud_masks cloud_cloudshadow_mask \
    --log_every 20 --augment 1 --seed 0 --snapshot_every 0 --ema 0.999 --val_batches 16 --patience 0 \
    --target residual --loss_weight uniform --objective regression --pred v --blend 1 --mix 0 --shift 1 \
    --base 1 --mask_noise 0.5 --grad_loss 1.0 --mask_dilate 2 --val_every 1 --val_sample_batches 0 \
    --s2c 1 --target_rule s2c_clear --val_protocol official \
    --stats_cache band_stats_uncs2_3reg.pt --cache_dir ../patch_cache --terrain_cache terrain_cache \
    --out "$OUT" > ../logs/uncs2_terrain_america-africa-asiaEast.log 2>&1
  echo "   exit $?"
  grep -E "^epoch .*val_rmse|new best|done\." ../logs/uncs2_terrain_america-africa-asiaEast.log | tail -20
fi
[ -f "$OUT/best.pt" ] || { echo "no $OUT/best.pt"; exit 1; }

step "waiting for test s2cloudless masks"
wait_s2c "test_america_*" "test_africa_*" "test_asiaEast_*"

common=(--region america,africa,asiaEast --cloud_masks cloud_cloudshadow_mask --cache_dir ../patch_cache
        --protocol official --batch_size 8 --base_pred 1 --s2c 1)
run() {  # run <name> <model> <ckpt> [VAR=value ...]
  local name=$1 model=$2 ck=$3; shift 3
  echo "== $(date '+%T') $name ($model $ck $*)"
  env PYTHONPATH=. DIFF_TERRAIN=terrain_cache DIFF_CKPT="$ck" "$@" \
    "$PY" ../sen12mscrts/eval_sen12mscrts.py "${common[@]}" --model "$model" --out "$R/$name.json" \
    > "../logs/official_$name.log" 2>&1
  echo "   exit $?"
}
OLD=runs/uncs_terrain_america-africa-asiaEast/best.pt
run unc_copy_s2c        uncrtaints_adapter:predict_cached "$OLD" UNC_COPY_CLEAR=0
run uncs_head_copy_s2c  my_adapter:predict "$OLD" DIFF_COPY_CLEAR=0
run uncs2_head          my_adapter:predict "$OUT/best.pt" DIFF_COPY_CLEAR=-1
run uncs2_head_copy     my_adapter:predict "$OUT/best.pt" DIFF_COPY_CLEAR=0

"$PY" - <<'EOF' | tee "$R/table_uncs2_3reg.md"
import json, os
R = "../results_diffusion/official/"
rows = [("least_cloudy", "least_cloudy_3reg"),
        ("UnCRtainTS (released, model 1)", "unc_cached"),
        ("UnCRtainTS + copy rule (official s2cloudless stats)", "unc_copy"),
        ("UnCRtainTS + copy rule (our s2cloudless)", "unc_copy_s2c"),
        ("+ head v1", "uncs_head"),
        ("+ head v1 + copy rule (official stats)", "uncs_head_copy"),
        ("+ head v1 + copy rule (our s2cloudless)", "uncs_head_copy_s2c"),
        ("+ head v2 (s2cloudless input, official target rule)", "uncs2_head"),
        ("+ head v2 + copy rule (our s2cloudless)", "uncs2_head_copy")]
print("Official protocol, 3 test regions, n=1826 (excl. = the 1233 patches whose target is not an input;"
      " ident. = the 593 whose target is an input)\n")
print("| Method | RMSE | SSIM | SAM | RMSE excl. | SSIM excl. | RMSE ident. | america | africa | asiaEast |")
print("|---|---|---|---|---|---|---|---|---|---|")
for name, f in rows:
    p = R + f + ".json"
    if not os.path.exists(p):
        print(f"| {name} | (missing) |"); continue
    d = json.load(open(p)); m, e = d["metrics"], d["metrics_excl_identical"]
    n, ne = d["n_samples"], d["n_samples"] - d["n_identical"]
    ident = (m["RMSE"] * n - e["RMSE"] * ne) / max(d["n_identical"], 1)
    print(f"| {name} | {m['RMSE']:.4f} | {m['SSIM']:.3f} | {m['SAM']:.2f} | {e['RMSE']:.4f} | {e['SSIM']:.3f} | "
          f"{ident:.4f} | " + " | ".join(f"{d['per_region'][r]['RMSE']:.4f}" for r in ["america", "africa", "asiaEast"]) + " |")
EOF
step "done"
