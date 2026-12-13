#!/usr/bin/env bash
# The head on base models it was not trained on: U-TAE and UnCRtainTS trained with an L2 loss
# (multitemporalL2), both released with UnCRtainTS. The head v1 checkpoints (trained on model 1,
# diagonal_1) are applied unchanged. One GPU job at a time; finished steps are skipped. Run from diffusion/.
set -u
PY=../.venv/Scripts/python.exe
R=../results_diffusion/final
T5=america,africa,asiaEast,asiaWest,europa
V1=runs/uncs_terrain_america-africa-asiaEast
ck() { echo "${V1}_seed$1/best.pt"; }   # seed 0: the retrained run (_seed0), as in the main results

ev() {  # ev <name> <model> <ckpt> <base file> [VAR=value ...]
  local name=$1 model=$2 ck=$3 bf=$4; shift 4
  local out="$R/$name"
  [ -f "$out.json" ] && [ -f "$out.per_patch.npz" ] && { echo "   $name exists"; return; }
  local try
  for try in 1 2; do
    echo "== $(date '+%T') test $name ($model base=$bf $*)"
    env PYTHONPATH=. DIFF_CKPT="$ck" DIFF_TERRAIN=terrain_cache "$@" \
      "$PY" ../sen12mscrts/eval_sen12mscrts.py --region "$T5" --split test --cloud_masks cloud_cloudshadow_mask \
      --cache_dir ../patch_cache --protocol official --batch_size 8 --base_pred 1 --base_file "$bf" --s2c 1 \
      --model "$model" --out "$out.json" > "../logs/final_test_$name.log" 2>&1
    local rc=$?; echo "   exit $rc"
    [ $rc = 0 ] && break
    sleep 30
  done
}

for B in utae multitemporalL2; do
  echo "== $(date '+%F %T') base predictions $B"
  "$PY" other_base.py "D:/data/uncrtaints_checkpoints/$B" ../patch_cache/test_* 2>&1 | grep -v Warning
  ev "$B"      uncrtaints_adapter:predict_cached "$(ck 0)" "unc_pred_$B.npy" UNC_COPY_CLEAR=-1
  ev "${B}_copy" uncrtaints_adapter:predict_cached "$(ck 0)" "unc_pred_$B.npy" UNC_COPY_CLEAR=0
  for s in 0 1 2; do
    ev "h1${B}_s${s}_copy" my_adapter:predict "$(ck $s)" "unc_pred_$B.npy" DIFF_COPY_CLEAR=0
  done
done
echo "== $(date '+%F %T') done."
