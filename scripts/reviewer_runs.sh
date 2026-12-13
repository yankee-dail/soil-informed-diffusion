#!/usr/bin/env bash
# Experiments added for the SIViP submission (reviewer-facing baselines and analyses):
#   1. training-free radiometric corrections of the ensemble (colour_baselines.py)
#   2. fine-tuning baseline: UnCRtainTS model 1 trained further on the head's data and loss (finetune_unc.py)
#   3. head trained with an added SSIM loss (train.py --ssim_loss)
#   2b. the head on the fine-tuned model: unchanged, and retrained on its residuals
#   4. extra per-patch metrics (NDVI error, SSIM luminance / contrast-structure terms) via extra_wrap.py
# One GPU job at a time; finished steps are skipped. Run from diffusion/.
set -u
PY=../.venv/Scripts/python.exe
R=../results_diffusion/final
X=$R/extra
T5=america,africa,asiaEast,asiaWest,europa
V1=runs/uncs_terrain_america-africa-asiaEast
UNC=uncrtaints_adapter:predict_cached
H=my_adapter:predict
step() { echo "== $(date '+%F %T') $*"; }
mkdir -p "$X"

ev() {  # ev <out path without extension> <model> <ckpt> <base file> [VAR=value ...]
  local out=$1 model=$2 ck=$3 bf=$4; shift 4
  [ -f "$out.json" ] && [ -f "$out.per_patch.npz" ] && { echo "   $(basename "$out") exists"; return; }
  local try
  for try in 1 2; do
    step "test $(basename "$out") ($model base=$bf $*)"
    env PYTHONPATH=. DIFF_CKPT="$ck" DIFF_TERRAIN=terrain_cache "$@" \
      "$PY" ../sen12mscrts/eval_sen12mscrts.py --region "$T5" --split test --cloud_masks cloud_cloudshadow_mask \
      --cache_dir ../patch_cache --protocol official --batch_size 8 --base_pred 1 --base_file "$bf" --s2c 1 \
      --model "$model" --out "$out.json" > "../logs/rev_$(basename "$out").log" 2>&1
    local rc=$?; echo "   exit $rc"
    [ $rc = 0 ] && break
    sleep 30
  done
}
ex() {  # ex <name> <inner model> <ckpt> <base file> [VAR=value ...]: standard + extra metrics into extra/
  local name=$1 inner=$2; shift 2
  [ -f "$X/$name.npz" ] && { echo "   extra $name exists"; return; }
  rm -f "$X/$name.json" "$X/$name.per_patch.npz"
  ev "$X/$name" extra_wrap:predict "$@" EXTRA_INNER="$inner" EXTRA_OUT="$X/$name.npz"
}

step "0. inference time of U-TAE (same timing as inference_time.py)"
[ -f ../logs/utae_time.log ] || "$PY" - > ../logs/utae_time.log 2>&1 <<'EOF'
import torch, numpy as np
from torch.utils.data import DataLoader
from patch_cache import find_cache, CachedDataset
import uncrtaints_adapter as U
from inference_time import timed
ds = CachedDataset(find_cache("../patch_cache", "test", "europa"), protocol="official")
it = iter(DataLoader(ds, batch_size=4, shuffle=False, num_workers=0))
batches = [next(it) for _ in range(12)]
dates = {id(b): U.batch_dates(b) for b in batches}
for name in ["utae", "diagonal_1"]:
    m, c = U.build("D:/data/uncrtaints_checkpoints/" + name)
    print(name, "s/patch", timed(lambda b: U.run(m, c, b, dates[id(b)]), batches) / 4)
EOF
cat ../logs/utae_time.log | grep s/patch

step "1. training-free radiometric corrections of the ensemble"
for m in offset gain_offset histmatch composite; do
  ev "$R/cb_$m" "colour_baselines:$m" "${V1}_seed0/best.pt" unc_pred_ens.npy
done

step "2. fine-tuning baseline: learning rate from one epoch on validation, then seed 0"
for lr in 1e-4 3e-5 1e-5; do
  grep -q "^best val" "../logs/ft_lr$lr.log" 2>/dev/null && continue
  step "fine-tuning sweep lr $lr (one epoch)"
  "$PY" finetune_unc.py --seed 0 --lr "$lr" --epochs 1 --no_test --out "runs/ft_lr$lr" > "../logs/ft_lr$lr.log" 2>&1
  grep -E "released|val_rmse" "../logs/ft_lr$lr.log"
done
LR=$(for lr in 1e-4 3e-5 1e-5; do echo "$(grep -o 'val_rmse [0-9.]*' ../logs/ft_lr$lr.log | awk '{print $2}') $lr"; done | sort -n | head -1 | awk '{print $2}')
echo "   chosen learning rate: $LR"
ft() {
  local s=$1 out=runs/ft_unc_s$1
  if ! grep -q "^done\." "../logs/ft_unc_s$s.log" 2>/dev/null; then
    step "fine-tuning UnCRtainTS model 1, seed $s, lr $LR"
    "$PY" finetune_unc.py --seed "$s" --lr "$LR" --out "$out" >> "../logs/ft_unc_s$s.log" 2>&1
    echo "   exit $?"; grep -E "val_rmse|best val|released" "../logs/ft_unc_s$s.log" | tail -8
  fi
  ev "$R/ft_s$s" $UNC "${V1}_seed0/best.pt" "unc_pred_ft$s.npy" UNC_COPY_CLEAR=-1
}
ft 0

step "2b. is the head complementary to fine-tuning? the head on the fine-tuned model 1 (seed 0)"
ev "$R/ft_s0_copy" $UNC "${V1}_seed0/best.pt" unc_pred_ft0.npy UNC_COPY_CLEAR=0
for s in 0 1 2; do  # the released-model heads, unchanged
  ev "$R/h1ft0_s${s}_copy" $H "${V1}_seed$s/best.pt" unc_pred_ft0.npy DIFF_COPY_CLEAR=0
done
step "fine-tuned model 1 on the train and val caches (base for retraining the head)"
"$PY" ft_base_pred.py runs/ft_unc_s0/best.pt ft0 ../patch_cache/train_* ../patch_cache/val_* 2>&1 | grep -v Warning
SF=runs/uncs_ft0base_s0
if ! grep -q "^done\.\|^stopping" ../logs/uncs_ft0base_s0.log 2>/dev/null; then
  step "head retrained on the fine-tuned model 1, seed 0 (same recipe, own band statistics)"
  res=(); [ -f "$SF/last.pt" ] && res=(--resume "$SF/last.pt")
  "$PY" train.py --repo "../~/UnCRtainTS" --root D:/data/SEN12MSCRTS --region america,africa,asiaEast     --epochs 40 --batch_size 8 --patch 0 --base_ch 48 --num_workers 6 --cloud_masks cloud_cloudshadow_mask     --log_every 20 --augment 1 --seed 0 --snapshot_every 0 --ema 0.999 --val_batches 16 --patience 3     --target residual --loss_weight uniform --objective regression --pred v --blend 1 --mix 0 --shift 1     --base 1 --base_file unc_pred_ft0.npy --mask_noise 0.5 --grad_loss 1.0 --mask_dilate 2 --val_every 5 --val_sample_batches 0     --stats_cache band_stats_ft0_3reg.pt --terrain_cache terrain_cache     --cache_dir ../patch_cache --out "$SF" "${res[@]}" >> ../logs/uncs_ft0base_s0.log 2>&1
  echo "   exit $?"; grep -E "val_rmse|stopping|^done\." ../logs/uncs_ft0base_s0.log | tail -6
fi
ev "$R/h1ftR_s0_copy" $H "$SF/best.pt" unc_pred_ft0.npy DIFF_COPY_CLEAR=0

step "3. head with an SSIM loss, seed 0"
S=runs/uncs_ssim_s0
if ! grep -q "^done\.\|^stopping" ../logs/uncs_ssim_s0.log 2>/dev/null; then
  res=(); [ -f "$S/last.pt" ] && res=(--resume "$S/last.pt")
  "$PY" train.py --repo "../~/UnCRtainTS" --root D:/data/SEN12MSCRTS --region america,africa,asiaEast \
    --epochs 40 --batch_size 8 --patch 0 --base_ch 48 --num_workers 6 --cloud_masks cloud_cloudshadow_mask \
    --log_every 20 --augment 1 --seed 0 --snapshot_every 0 --ema 0.999 --val_batches 16 --patience 3 \
    --target residual --loss_weight uniform --objective regression --pred v --blend 1 --mix 0 --shift 1 \
    --base 1 --mask_noise 0.5 --grad_loss 1.0 --mask_dilate 2 --val_every 5 --val_sample_batches 0 \
    --stats_cache band_stats_uncs_3reg.pt --terrain_cache terrain_cache --ssim_loss 1.0 \
    --cache_dir ../patch_cache --out "$S" "${res[@]}" >> ../logs/uncs_ssim_s0.log 2>&1
  echo "   exit $?"; grep -E "val_rmse|stopping|^done\." ../logs/uncs_ssim_s0.log | tail -6
fi
ev "$R/h1ssimens_s0_copy" $H "$S/best.pt" unc_pred_ens.npy DIFF_COPY_CLEAR=0

step "3b. a small head (16 channels at the first level, about the parameter count of UnCRtainTS), seed 0"
S16=runs/uncs_small16_s0
if ! grep -q "^done\.\|^stopping" ../logs/uncs_small16_s0.log 2>/dev/null; then
  res=(); [ -f "$S16/last.pt" ] && res=(--resume "$S16/last.pt")
  "$PY" train.py --repo "../~/UnCRtainTS" --root D:/data/SEN12MSCRTS --region america,africa,asiaEast \
    --epochs 40 --batch_size 8 --patch 0 --base_ch 16 --num_workers 6 --cloud_masks cloud_cloudshadow_mask \
    --log_every 20 --augment 1 --seed 0 --snapshot_every 0 --ema 0.999 --val_batches 16 --patience 3 \
    --target residual --loss_weight uniform --objective regression --pred v --blend 1 --mix 0 --shift 1 \
    --base 1 --mask_noise 0.5 --grad_loss 1.0 --mask_dilate 2 --val_every 5 --val_sample_batches 0 \
    --stats_cache band_stats_uncs_3reg.pt --terrain_cache terrain_cache \
    --cache_dir ../patch_cache --out "$S16" "${res[@]}" >> ../logs/uncs_small16_s0.log 2>&1
  echo "   exit $?"; grep -E "val_rmse|stopping|^done\." ../logs/uncs_small16_s0.log | tail -6
fi
ev "$R/h1smallens_s0_copy" $H "$S16/best.pt" unc_pred_ens.npy DIFF_COPY_CLEAR=0

step "4. extra metrics (NDVI, SSIM terms)"
ex ens $UNC "${V1}_seed0/best.pt" unc_pred_ens.npy UNC_COPY_CLEAR=-1
for s in 0 1 2; do
  ex "h1ens_s${s}_copy" $H "${V1}_seed$s/best.pt" unc_pred_ens.npy DIFF_COPY_CLEAR=0
done
ex ft_s0 $UNC "${V1}_seed0/best.pt" unc_pred_ft0.npy UNC_COPY_CLEAR=-1
ex h1ssimens_s0_copy $H "$S/best.pt" unc_pred_ens.npy DIFF_COPY_CLEAR=0
ex cb_histmatch colour_baselines:histmatch "${V1}_seed0/best.pt" unc_pred_ens.npy

step "5. fine-tuning baseline, seeds 1 and 2"
ft 1
ft 2
step "done."
