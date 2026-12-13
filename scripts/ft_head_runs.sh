#!/usr/bin/env bash
# Is the head complementary to fine-tuning? The head v1 checkpoints (trained on the residuals of
# released model 1) applied unchanged to the fine-tuned model 1 (seed 0), and the fine-tuned model
# with the copy rule, for the full-test comparison. One GPU job at a time. Run from diffusion/.
set -u
PY=../.venv/Scripts/python.exe
R=../results_diffusion/final
T5=america,africa,asiaEast,asiaWest,europa
V1=runs/uncs_terrain_america-africa-asiaEast
ck() { echo "${V1}_seed$1/best.pt"; }
ev() {  # ev <name> <model> <ckpt> <base file> [VAR=value ...]
  local name=$1 model=$2 ck=$3 bf=$4; shift 4
  local out="$R/$name"
  [ -f "$out.json" ] && [ -f "$out.per_patch.npz" ] && { echo "   $name exists"; return; }
  echo "== $(date '+%F %T') test $name ($model base=$bf $*)"
  env PYTHONPATH=. DIFF_CKPT="$ck" DIFF_TERRAIN=terrain_cache "$@" \
    "$PY" ../sen12mscrts/eval_sen12mscrts.py --region "$T5" --split test --cloud_masks cloud_cloudshadow_mask \
    --cache_dir ../patch_cache --protocol official --batch_size 8 --base_pred 1 --base_file "$bf" --s2c 1 \
    --model "$model" --out "$out.json" > "../logs/final_test_$name.log" 2>&1
  echo "   exit $?"
}
ev ft_s0_copy uncrtaints_adapter:predict_cached "$(ck 0)" unc_pred_ft0.npy UNC_COPY_CLEAR=0
for s in 0 1 2; do
  ev "h1ft0_s${s}_copy" my_adapter:predict "$(ck $s)" unc_pred_ft0.npy DIFF_COPY_CLEAR=0
done
echo "== $(date '+%F %T') done."
