#!/usr/bin/env bash
# After next_uncs2.sh: the UnCRtainTS 5-model ensemble as base, and flip/transpose test-time
# averaging (DIFF_TTA=8) of the head. One GPU job at a time. Run from diffusion/.
#   1. unc_pred_ens.npy in every cache (unc_ensemble.py)
#   2. 5-region evals: the ensemble alone (+ copy rule), head v2 with TTA, head v2 on the ensemble base
#   3. head v2 trained on the ensemble base (seed 0), evals with and without TTA
#   4. if it beats head v2 on model 1: seeds 1 and 2 of it
set -u
PY=../.venv/Scripts/python.exe
R=../results_diffusion/official
step() { echo "== $(date '+%F %T') $*"; }

step "waiting for next_uncs2.sh"
until grep -q "^== .* done$" ../logs/next_uncs2.log 2>/dev/null; do sleep 120; done

step "ensemble base predictions"
"$PY" unc_ensemble.py ../patch_cache > ../logs/unc_ensemble.log 2>&1
echo "   exit $?"
grep -E "^==|model 1 vs|Error|Traceback" ../logs/unc_ensemble.log
for d in ../patch_cache/*/; do
  [ -f "$d/unc_pred.npy" ] && [ ! -f "$d/unc_pred_ens.npy" ] && { echo "no unc_pred_ens.npy in $d"; exit 1; }
done

ALL=america,africa,asiaEast,asiaWest,europa
run() {  # run <name> <model> <ckpt> <base file> [VAR=value ...]
  local name=$1 model=$2 ck=$3 bf=$4; shift 4
  [ -f "$R/$name.json" ] && { echo "   $name exists"; return; }
  echo "== $(date '+%T') $name ($model $ck base=$bf $*)"
  env PYTHONPATH=. DIFF_CKPT="$ck" DIFF_TERRAIN=terrain_cache "$@" \
    "$PY" ../sen12mscrts/eval_sen12mscrts.py --region "$ALL" --cloud_masks cloud_cloudshadow_mask \
    --cache_dir ../patch_cache --protocol official --batch_size 8 --base_pred 1 --base_file "$bf" --s2c 1 \
    --model "$model" --out "$R/$name.json" > "../logs/official_$name.log" 2>&1
  echo "   exit $?"
}
train() {  # train <out> <seed> [extra train.py args...]
  local out=$1 seed=$2; shift 2
  if [ -f "$out/best.pt" ]; then echo "   $out exists, not retrained"; return; fi
  step "training $out (seed $seed $*)"
  "$PY" train.py --repo "../~/UnCRtainTS" --root D:/data/SEN12MSCRTS --region america,africa,asiaEast \
    --epochs 15 --batch_size 16 --patch 128 --base_ch 48 --num_workers 4 --cloud_masks cloud_cloudshadow_mask \
    --log_every 20 --augment 1 --seed "$seed" --snapshot_every 0 --ema 0.999 --val_batches 16 --patience 0 \
    --target residual --loss_weight uniform --objective regression --pred v --blend 1 --mix 0 --shift 1 \
    --base 1 --mask_noise 0.5 --grad_loss 1.0 --mask_dilate 2 --val_every 1 --val_sample_batches 0 \
    --s2c 1 --target_rule s2c_clear --val_protocol official --terrain_cache terrain_cache \
    --cache_dir ../patch_cache --out "$out" "$@" > "../logs/$(basename "$out").log" 2>&1
  echo "   exit $?"
  grep -E "new best|done\." "../logs/$(basename "$out").log" | tail -3
}

UNC=uncrtaints_adapter:predict_cached
H=my_adapter:predict
V1=runs/uncs_terrain_america-africa-asiaEast/best.pt   # only read for its device; predict_cached ignores it
V2=runs/uncs2_terrain_america-africa-asiaEast/best.pt
E=runs/uncs2ens_terrain_america-africa-asiaEast
ENSARGS=(--base_file unc_pred_ens.npy --stats_cache band_stats_uncs2ens_3reg.pt)

step "5-region evaluation: ensemble, TTA"
run unc_ens_5reg          $UNC "$V1" unc_pred_ens.npy UNC_COPY_CLEAR=-1
run unc_ens_copy_5reg     $UNC "$V1" unc_pred_ens.npy UNC_COPY_CLEAR=0
run uncs2_tta8_5reg       $H "$V2" unc_pred.npy DIFF_COPY_CLEAR=-1 DIFF_TTA=8
run uncs2_tta8_copy_5reg  $H "$V2" unc_pred.npy DIFF_COPY_CLEAR=0 DIFF_TTA=8
run uncs2_on_ens_5reg     $H "$V2" unc_pred_ens.npy DIFF_COPY_CLEAR=-1

train "$E" 0 "${ENSARGS[@]}"
run uncs2ens_head_5reg       $H "$E/best.pt" unc_pred_ens.npy DIFF_COPY_CLEAR=-1
run uncs2ens_head_copy_5reg  $H "$E/best.pt" unc_pred_ens.npy DIFF_COPY_CLEAR=0
run uncs2ens_tta8_5reg       $H "$E/best.pt" unc_pred_ens.npy DIFF_COPY_CLEAR=-1 DIFF_TTA=8
run uncs2ens_tta8_copy_5reg  $H "$E/best.pt" unc_pred_ens.npy DIFF_COPY_CLEAR=0 DIFF_TTA=8

better=$("$PY" -c "
import json; r='$R/'
a=json.load(open(r+'uncs2ens_head_5reg.json'))['metrics']['RMSE']; b=json.load(open(r+'uncs2_head_5reg.json'))['metrics']['RMSE']
print(int(a < b))" 2>/dev/null || echo 0)
if [ "$better" = 1 ]; then
  step "ensemble head beats head v2: seeds 1, 2"
  for s in 1 2; do
    train "${E}_seed$s" "$s" "${ENSARGS[@]}"
    run "uncs2ens_seed${s}_head_5reg"       $H "${E}_seed$s/best.pt" unc_pred_ens.npy DIFF_COPY_CLEAR=-1
    run "uncs2ens_seed${s}_head_copy_5reg"  $H "${E}_seed$s/best.pt" unc_pred_ens.npy DIFF_COPY_CLEAR=0
    run "uncs2ens_seed${s}_tta8_copy_5reg"  $H "${E}_seed$s/best.pt" unc_pred_ens.npy DIFF_COPY_CLEAR=0 DIFF_TTA=8
  done
else
  echo "   ensemble head does not beat head v2 (or a result is missing): no extra seeds"
fi

"$PY" - <<'EOF' | tee "$R/table_ens_tta_5reg.md"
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
print("Official protocol, all 5 test regions (n=3716). excl. = target not an input; ident. = target is an input."
      " TTA = mean over the 8 flips/transposes\n")
print("| Method | RMSE | PSNR | SSIM | SAM | RMSE excl. | RMSE ident. | " + " | ".join(regs) + " |")
print("|---" * (7 + len(regs)) + "|")
rows = [("UnCRtainTS model 1", ["unc_cached_5reg"]),
        ("UnCRtainTS model 1 + copy rule", ["unc_copy_s2c_5reg"]),
        ("UnCRtainTS 5-model ensemble", ["unc_ens_5reg"]),
        ("UnCRtainTS ensemble + copy rule", ["unc_ens_copy_5reg"]),
        ("head v2 (model 1 base)", ["uncs2_head_5reg"]),
        ("head v2 + TTA", ["uncs2_tta8_5reg"]),
        ("head v2 + TTA + copy rule", ["uncs2_tta8_copy_5reg"]),
        ("head v2 (trained on model 1) on the ensemble base", ["uncs2_on_ens_5reg"]),
        ("head v2 on ensemble base", ["uncs2ens_head_5reg", "uncs2ens_seed1_head_5reg", "uncs2ens_seed2_head_5reg"]),
        ("head v2 on ensemble base + copy rule", ["uncs2ens_head_copy_5reg", "uncs2ens_seed1_head_copy_5reg", "uncs2ens_seed2_head_copy_5reg"]),
        ("head v2 on ensemble base + TTA", ["uncs2ens_tta8_5reg"]),
        ("head v2 on ensemble base + TTA + copy rule", ["uncs2ens_tta8_copy_5reg", "uncs2ens_seed1_tta8_copy_5reg", "uncs2ens_seed2_tta8_copy_5reg"])]
for name, fs in rows:
    ds = [d for d in map(load, fs) if d]
    if not ds:
        print(f"| {name} | (missing) |"); continue
    v = np.array([cols(d) for d in ds])
    cells = [f"{mu:{f}} ± {sd:{f}}" if len(ds) > 1 else f"{mu:{f}}" for mu, sd, f in zip(v.mean(0), v.std(0), fmt)]
    print(f"| {name}{f' (n={len(ds)} seeds)' if len(ds) > 1 else ''} | " + " | ".join(cells) + " |")
EOF
step "done"
