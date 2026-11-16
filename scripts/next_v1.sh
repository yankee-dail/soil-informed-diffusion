#!/usr/bin/env bash
# Replaces next_uncs2.sh and next_ens_tta.sh. The method is head v1 (runs/uncs_terrain_*: UnCRtainTS
# model 1 base, cache target, cache val protocol, full 256 px patches, batch 8) + the copy rule with our
# own s2cloudless masks: on 3 regions it beats head v2 (0.0284 vs 0.0304). So seeds, ablations, the
# ensemble base and TTA are all done on the head v1 recipe. One GPU job at a time. Run from diffusion/.
# Seeds use the v1 recipe exactly (40 epochs, validation every 5) with patience 3, which stops at
# epoch 20 when the best is epoch 5 (as in seed 0) and otherwise selects the same checkpoint.
set -u
PY=../.venv/Scripts/python.exe
R=../results_diffusion/official
step() { echo "== $(date '+%F %T') $*"; }

step "waiting for any running evaluation (left over from next_uncs2.sh)"
busy() {  # a python eval or training is running (any GPU job of ours)
  powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | ? { \$_.Name -eq 'python.exe' -and \$_.CommandLine -match 'eval_sen12mscrts|train\.py|unc_ensemble' }) { exit 0 } else { exit 1 }"
}
while busy; do
  sleep 60
done

ALL=america,africa,asiaEast,asiaWest,europa
run() {  # run <name> <model> <ckpt> <base file> <terrain dir or ""> [VAR=value ...]
  local name=$1 model=$2 ck=$3 bf=$4 terr=$5; shift 5
  [ -f "$R/$name.json" ] && { echo "   $name exists"; return; }
  echo "== $(date '+%T') $name ($model $ck base=$bf terrain=${terr:-off} $*)"
  env PYTHONPATH=. DIFF_CKPT="$ck" ${terr:+DIFF_TERRAIN=$terr} "$@" \
    "$PY" ../sen12mscrts/eval_sen12mscrts.py --region "$ALL" --cloud_masks cloud_cloudshadow_mask \
    --cache_dir ../patch_cache --protocol official --batch_size 8 --base_pred 1 --base_file "$bf" --s2c 1 \
    --model "$model" --out "$R/$name.json" > "../logs/official_$name.log" 2>&1
  echo "   exit $?"
}
train() {  # train <out> <seed> [extra train.py args...]: the head v1 recipe
  local out=$1 seed=$2; shift 2
  if [ -f "$out/best.pt" ] && grep -q "^done\.\|^stopping" "../logs/$(basename "$out").log" 2>/dev/null; then
    echo "   $out exists, not retrained"; return
  fi
  step "training $out (seed $seed $*)"
  "$PY" train.py --repo "../~/UnCRtainTS" --root D:/data/SEN12MSCRTS --region america,africa,asiaEast \
    --epochs 40 --batch_size 8 --patch 0 --base_ch 48 --num_workers 6 --cloud_masks cloud_cloudshadow_mask \
    --log_every 20 --augment 1 --seed "$seed" --snapshot_every 0 --ema 0.999 --val_batches 16 --patience 3 \
    --target residual --loss_weight uniform --objective regression --pred v --blend 1 --mix 0 --shift 1 \
    --base 1 --mask_noise 0.5 --grad_loss 1.0 --mask_dilate 2 --val_every 5 --val_sample_batches 0 \
    --cache_dir ../patch_cache --out "$out" "$@" > "../logs/$(basename "$out").log" 2>&1
  echo "   exit $?"
  grep -E "val_rmse|new best|stopping|done\." "../logs/$(basename "$out").log" | tail -6
}

UNC=uncrtaints_adapter:predict_cached
H=my_adapter:predict
V1=runs/uncs_terrain_america-africa-asiaEast
V2=runs/uncs2_terrain_america-africa-asiaEast/best.pt
E=runs/uncs_ens_terrain_america-africa-asiaEast
M1=unc_pred.npy; ENS=unc_pred_ens.npy

step "1. 5-region evaluation of what exists"
run unc_copy_s2c_5reg      $UNC "$V1/best.pt" $M1 ""            UNC_COPY_CLEAR=0
run uncs_head_5reg         $H "$V1/best.pt" $M1 terrain_cache   DIFF_COPY_CLEAR=-1
run uncs_head_copy_5reg    $H "$V1/best.pt" $M1 terrain_cache   DIFF_COPY_CLEAR=0
run uncs2_head_5reg        $H "$V2" $M1 terrain_cache           DIFF_COPY_CLEAR=-1
run uncs2_head_copy_5reg   $H "$V2" $M1 terrain_cache           DIFF_COPY_CLEAR=0
run uncs_tta8_copy_5reg    $H "$V1/best.pt" $M1 terrain_cache   DIFF_COPY_CLEAR=0 DIFF_TTA=8

step "2. ensemble base predictions"
"$PY" unc_ensemble.py ../patch_cache > ../logs/unc_ensemble.log 2>&1
echo "   exit $?"
grep -E "model 1 vs|Error|Traceback" ../logs/unc_ensemble.log
ens_ok=1
for d in ../patch_cache/*/; do
  [ -f "$d/unc_pred.npy" ] && [ ! -f "$d/unc_pred_ens.npy" ] && { echo "no unc_pred_ens.npy in $d"; ens_ok=0; }
done
if [ $ens_ok = 1 ]; then
  run unc_ens_5reg            $UNC "$V1/best.pt" $ENS ""           UNC_COPY_CLEAR=-1
  run unc_ens_copy_5reg       $UNC "$V1/best.pt" $ENS ""           UNC_COPY_CLEAR=0
  run uncs_on_ens_copy_5reg   $H "$V1/best.pt" $ENS terrain_cache  DIFF_COPY_CLEAR=0
fi

step "3. seeds 1, 2 of head v1"
for s in 1 2; do
  train "${V1}_seed$s" "$s" --stats_cache band_stats_uncs_3reg.pt --terrain_cache terrain_cache
  run "uncs_seed${s}_head_5reg"      $H "${V1}_seed$s/best.pt" $M1 terrain_cache DIFF_COPY_CLEAR=-1
  run "uncs_seed${s}_head_copy_5reg" $H "${V1}_seed$s/best.pt" $M1 terrain_cache DIFF_COPY_CLEAR=0
done

if [ $ens_ok = 1 ]; then
  step "4. head v1 recipe on the ensemble base"
  train "$E" 0 --base_file $ENS --stats_cache band_stats_uncs_ens_3reg.pt --terrain_cache terrain_cache
  run uncs_ens_head_5reg       $H "$E/best.pt" $ENS terrain_cache DIFF_COPY_CLEAR=-1
  run uncs_ens_head_copy_5reg  $H "$E/best.pt" $ENS terrain_cache DIFF_COPY_CLEAR=0
  run uncs_ens_tta8_copy_5reg  $H "$E/best.pt" $ENS terrain_cache DIFF_COPY_CLEAR=0 DIFF_TTA=8
fi

step "5. ablation: head v1 without terrain"
train runs/uncs_noterrain_america-africa-asiaEast 0 --stats_cache band_stats_uncs_3reg.pt
run uncs_noterrain_head_copy_5reg $H runs/uncs_noterrain_america-africa-asiaEast/best.pt $M1 "" DIFF_COPY_CLEAR=0

"$PY" - <<'EOF' | tee "$R/table_v1_5reg.md"
import json, os
import numpy as np
R = "../results_diffusion/official/"
regs = ["america", "africa", "asiaEast", "asiaWest", "europa"]
def load(f):
    p = R + f + ".json"
    return json.load(open(p)) if os.path.exists(p) else None
def cols(d):
    m, e = d["metrics"], d["metrics_excl_identical"]
    n, ni = d["n_samples"], d["n_identical"]
    ident = (m["RMSE"] * n - e["RMSE"] * (n - ni)) / max(ni, 1)
    return [m["RMSE"], m["PSNR"], m["SSIM"], m["SAM"], e["RMSE"], ident] + [d["per_region"][r]["RMSE"] for r in regs]
fmt = [".4f", ".2f", ".3f", ".2f", ".4f", ".4f"] + [".4f"] * len(regs)
print("Official protocol, all 5 test regions (n=3716). excl. = target not an input; ident. = target is an input;"
      " copy rule = output an input whose s2cloudless coverage (our masks) is 0; TTA = mean over 8 flips/transposes\n")
print("| Method | RMSE | PSNR | SSIM | SAM | RMSE excl. | RMSE ident. | " + " | ".join(regs) + " |")
print("|---" * (7 + len(regs)) + "|")
rows = [("least_cloudy", ["least_cloudy_5reg"]),
        ("UnCRtainTS model 1", ["unc_cached_5reg"]),
        ("UnCRtainTS model 1 + copy rule", ["unc_copy_s2c_5reg"]),
        ("UnCRtainTS 5-model ensemble", ["unc_ens_5reg"]),
        ("UnCRtainTS ensemble + copy rule", ["unc_ens_copy_5reg"]),
        ("head v1, no copy rule", ["uncs_head_5reg", "uncs_seed1_head_5reg", "uncs_seed2_head_5reg"]),
        ("head v1 + copy rule", ["uncs_head_copy_5reg", "uncs_seed1_head_copy_5reg", "uncs_seed2_head_copy_5reg"]),
        ("head v1 + copy rule + TTA", ["uncs_tta8_copy_5reg"]),
        ("head v1 + copy rule, without terrain", ["uncs_noterrain_head_copy_5reg"]),
        ("head v2 (s2cloudless input/target rule, 128 px crops), no copy rule", ["uncs2_head_5reg"]),
        ("head v2 + copy rule", ["uncs2_head_copy_5reg"]),
        ("head v1 (trained on model 1) on the ensemble base + copy rule", ["uncs_on_ens_copy_5reg"]),
        ("head v1 recipe trained on the ensemble base", ["uncs_ens_head_5reg"]),
        ("  + copy rule", ["uncs_ens_head_copy_5reg"]),
        ("  + copy rule + TTA", ["uncs_ens_tta8_copy_5reg"])]
for name, fs in rows:
    ds = [d for d in map(load, fs) if d]
    if not ds:
        print(f"| {name} | (missing) |"); continue
    v = np.array([cols(d) for d in ds])
    cells = [f"{mu:{f}} ± {sd:{f}}" if len(ds) > 1 else f"{mu:{f}}" for mu, sd, f in zip(v.mean(0), v.std(0), fmt)]
    print(f"| {name}{f' ({len(ds)} seeds)' if len(ds) > 1 else ''} | " + " | ".join(cells) + " |")
EOF
step "done"
