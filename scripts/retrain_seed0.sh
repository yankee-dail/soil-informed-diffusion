#!/usr/bin/env bash
# Retrain the seed 0 head with the recipe of seeds 1 and 2 (full 256 px patches, batch 8), so the
# three runs of the paper share one configuration. The first seed 0 run
# (runs/uncs_terrain_america-africa-asiaEast) used 128 px crops and batch 16; its scores are kept
# in results_diffusion/final/seed0_crop128/. One GPU job at a time; safe to re-run. Run from diffusion/.
set -u
PY=../.venv/Scripts/python.exe
R=../results_diffusion/final
OLD=$R/seed0_crop128
step() { echo "== $(date '+%F %T') $*"; }

ev() {  # ev <split> <regions> <name> <model> <ckpt> <base file> [VAR=value ...]
  local split=$1 regs=$2 name=$3 model=$4 ck=$5 bf=$6; shift 6
  local out="$R/$name"; [ "$split" = val ] && out="$R/val/$name"
  [ -f "$out.json" ] && [ -f "$out.per_patch.npz" ] && { echo "   $split $name exists"; return; }
  [ -f "$ck" ] || { echo "   $split $name: no checkpoint $ck, skipped"; return; }
  local try
  for try in 1 2; do
    echo "== $(date '+%T') $split $name ($model $ck base=$bf $*)"
    env PYTHONPATH=. DIFF_CKPT="$ck" DIFF_TERRAIN=terrain_cache "$@" \
      "$PY" ../sen12mscrts/eval_sen12mscrts.py --region "$regs" --split "$split" --cloud_masks cloud_cloudshadow_mask \
      --cache_dir ../patch_cache --protocol official --batch_size 8 --base_pred 1 --base_file "$bf" --s2c 1 \
      --model "$model" --out "$out.json" > "../logs/final_${split}_$name.log" 2>&1
    local rc=$?; echo "   exit $rc"
    [ $rc = 0 ] && break
    sleep 30
  done
}
T5=america,africa,asiaEast,asiaWest,europa
V3=america,africa,asiaEast
tst() { ev test "$T5" "$@"; }
val() { ev val "$V3" "$@"; }

train() {  # train <out> <seed> [extra train.py args...]: resumes an unfinished run
  local out=$1 seed=$2; shift 2
  local log="../logs/$(basename "$out").log" try
  for try in 1 2 3 4; do
    if [ -f "$out/best.pt" ] && grep -q "^done\.\|^stopping" "$log" 2>/dev/null; then
      [ $try = 1 ] && echo "   $out finished already"; return
    fi
    local res=()
    [ -f "$out/last.pt" ] && res=(--resume "$out/last.pt")
    step "training $out (seed $seed ${res[*]:-from scratch}, attempt $try)"
    "$PY" train.py --repo "../~/UnCRtainTS" --root D:/data/SEN12MSCRTS --region america,africa,asiaEast \
      --epochs 40 --batch_size 8 --patch 0 --base_ch 48 --num_workers 6 --cloud_masks cloud_cloudshadow_mask \
      --log_every 20 --augment 1 --seed "$seed" --snapshot_every 0 --ema 0.999 --val_batches 16 --patience 3 \
      --target residual --loss_weight uniform --objective regression --pred v --blend 1 --mix 0 --shift 1 \
      --base 1 --mask_noise 0.5 --grad_loss 1.0 --mask_dilate 2 --val_every 5 --val_sample_batches 0 \
      --cache_dir ../patch_cache --out "$out" "${res[@]}" "$@" >> "$log" 2>&1
    echo "   exit $?"
    grep -E "val_rmse|new best|stopping|^done\." "$log" | tail -6
    sleep 30
  done
}

H=my_adapter:predict
V1=runs/uncs_terrain_america-africa-asiaEast
S0=${V1}_seed0
M1=unc_pred.npy; ENS=unc_pred_ens.npy

step "1. seed 0 with the recipe of seeds 1 and 2"
train "$S0" 0 --stats_cache band_stats_uncs_3reg.pt --terrain_cache terrain_cache
[ -f "$S0/best.pt" ] || { step "no checkpoint: stopping"; exit 1; }

step "2. keep the scores of the first seed 0 run apart"
mkdir -p "$OLD/val"
for n in h1_s0_copy h1ens_s0_copy h1ens_s0; do
  for e in json per_patch.npz; do
    [ -f "$R/$n.$e" ] && [ ! -f "$OLD/$n.$e" ] && mv "$R/$n.$e" "$OLD/$n.$e"
    [ -f "$R/val/$n.$e" ] && [ ! -f "$OLD/val/$n.$e" ] && mv "$R/val/$n.$e" "$OLD/val/$n.$e"
  done
done

step "3. test and validation scores"
tst h1_s0_copy     $H "$S0/best.pt" $M1  DIFF_COPY_CLEAR=0
tst h1ens_s0_copy  $H "$S0/best.pt" $ENS DIFF_COPY_CLEAR=0
val h1_s0_copy     $H "$S0/best.pt" $M1  DIFF_COPY_CLEAR=0
val h1ens_s0_copy  $H "$S0/best.pt" $ENS DIFF_COPY_CLEAR=0
tst h1ens_s0       $H "$S0/best.pt" $ENS DIFF_COPY_CLEAR=-1
tst h1_s0          $H "$S0/best.pt" $M1  DIFF_COPY_CLEAR=-1
for s in 1 2; do
  tst "h1_s$s"     $H "${V1}_seed$s/best.pt" $M1 DIFF_COPY_CLEAR=-1
done

step "4. single-run ablations on the new seed 0: no terrain inputs, flip averaging"
tst h1nt_s0_copy   $H runs/uncs_noterrain_america-africa-asiaEast/best.pt $M1 DIFF_COPY_CLEAR=0
tst h1tta_s0_copy  $H "$S0/best.pt" $M1 DIFF_COPY_CLEAR=0 DIFF_TTA=8

step "5. tables"
"$PY" final_table.py "$R"
step "done"
