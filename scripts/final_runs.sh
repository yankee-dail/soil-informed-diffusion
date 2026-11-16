#!/usr/bin/env bash
# Final evidence for the paper. One GPU job at a time; safe to re-run (finished steps are skipped,
# an interrupted training resumes from its last.pt). Run from diffusion/.
#   1. test evals with per-patch metrics of what exists: UnCRtainTS model 1 / 5-model ensemble
#      (+ copy rule), head v1 seeds 0-2 on the model 1 base and on the ensemble base
#   2. head v1 recipe trained on the ensemble base: finish seed 0, then seeds 1, 2; test evals
#   3. validation evals (to choose between "trained on model 1" and "trained on the ensemble")
#   4. no-copy-rule evals of the ensemble-base heads (ablation)
#   5. final_table.py -> results_diffusion/final/tables.md
set -u
PY=../.venv/Scripts/python.exe
R=../results_diffusion/final
mkdir -p "$R/val"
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
    sleep 30   # a CUDA error on this GPU is usually transient: one retry
  done
}
T5=america,africa,asiaEast,asiaWest,europa
V3=america,africa,asiaEast
tst() { ev test "$T5" "$@"; }
val() { ev val "$V3" "$@"; }

train() {  # train <out> <seed> [extra train.py args...]: the head v1 recipe; resumes an unfinished run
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
      --cache_dir ../patch_cache --terrain_cache terrain_cache --out "$out" "${res[@]}" "$@" >> "$log" 2>&1
    echo "   exit $?"
    grep -E "val_rmse|new best|stopping|^done\." "$log" | tail -6
    sleep 30
  done
}

UNC=uncrtaints_adapter:predict_cached
H=my_adapter:predict
V1=runs/uncs_terrain_america-africa-asiaEast
E=runs/uncs_ens_terrain_america-africa-asiaEast
M1=unc_pred.npy; ENS=unc_pred_ens.npy
ck() { [ "$2" = 0 ] && echo "$1/best.pt" || echo "${1}_seed$2/best.pt"; }   # ck <run> <seed>

step "1. test evals of what exists (per-patch)"
tst unc1       $UNC "$V1/best.pt" $M1  UNC_COPY_CLEAR=-1
tst unc1_copy  $UNC "$V1/best.pt" $M1  UNC_COPY_CLEAR=0
tst ens        $UNC "$V1/best.pt" $ENS UNC_COPY_CLEAR=-1
tst ens_copy   $UNC "$V1/best.pt" $ENS UNC_COPY_CLEAR=0
for s in 0 1 2; do
  tst "h1_s${s}_copy"    $H "$(ck $V1 $s)" $M1  DIFF_COPY_CLEAR=0
  tst "h1ens_s${s}_copy" $H "$(ck $V1 $s)" $ENS DIFF_COPY_CLEAR=0
done
"$PY" final_table.py "$R" > ../logs/final_table_prelim.log 2>&1; echo "   preliminary tables: exit $?"

step "2. head trained on the ensemble base, seeds 0-2"
for s in 0 1 2; do
  out=$E; [ $s != 0 ] && out="${E}_seed$s"
  train "$out" "$s" --base_file $ENS --stats_cache band_stats_uncs_ens_3reg.pt
  tst "hens_s${s}_copy" $H "$(ck $E $s)" $ENS DIFF_COPY_CLEAR=0
done

step "3. validation evals (model selection)"
val unc1_copy $UNC "$V1/best.pt" $M1  UNC_COPY_CLEAR=0
val ens_copy  $UNC "$V1/best.pt" $ENS UNC_COPY_CLEAR=0
for s in 0 1 2; do
  val "h1_s${s}_copy"    $H "$(ck $V1 $s)" $M1  DIFF_COPY_CLEAR=0
  val "h1ens_s${s}_copy" $H "$(ck $V1 $s)" $ENS DIFF_COPY_CLEAR=0
  val "hens_s${s}_copy"  $H "$(ck $E $s)"  $ENS DIFF_COPY_CLEAR=0
done

step "4. ensemble-base heads without the copy rule"
for s in 0 1 2; do
  tst "h1ens_s${s}" $H "$(ck $V1 $s)" $ENS DIFF_COPY_CLEAR=-1
  tst "hens_s${s}"  $H "$(ck $E $s)"  $ENS DIFF_COPY_CLEAR=-1
done

step "5. tables"
"$PY" final_table.py "$R"
step "done"
