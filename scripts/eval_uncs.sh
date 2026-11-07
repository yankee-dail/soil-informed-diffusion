#!/usr/bin/env bash
# Official-protocol test evaluation of UnCRtainTS and the correction head (uncs), 3 regions.
# Run from diffusion/. Results in results_diffusion/official/, table in table_uncs_3reg.md.
set -u
PY=../.venv/Scripts/python.exe
R=../results_diffusion/official
CK=runs/uncs_terrain_america-africa-asiaEast/best.pt
common=(--region america,africa,asiaEast --cloud_masks cloud_cloudshadow_mask --cache_dir ../patch_cache
        --protocol official --batch_size 8 --base_pred 1)

run() {  # run <name> <model> [VAR=value ...]
  local name=$1 model=$2; shift 2
  echo "== $name ($model $*)"
  env PYTHONPATH=. DIFF_TERRAIN=terrain_cache DIFF_CKPT="$CK" "$@" \
    "$PY" ../sen12mscrts/eval_sen12mscrts.py "${common[@]}" --model "$model" --out "$R/$name.json" \
    > "../logs/official_$name.log" 2>&1
  echo "   exit $?"
}

run unc_cached     uncrtaints_adapter:predict_cached UNC_COPY_CLEAR=-1
run unc_copy       uncrtaints_adapter:predict_cached UNC_COPY_CLEAR=0
run uncs_head      my_adapter:predict DIFF_COPY_CLEAR=-1
run uncs_head_copy my_adapter:predict DIFF_COPY_CLEAR=0

"$PY" - <<'EOF' | tee "$R/table_uncs_3reg.md"
import json, os
R = "../results_diffusion/official/"
rows = [("least_cloudy", "least_cloudy_3reg"), ("UnCRtainTS (released, model 1)", "unc_cached"),
        ("UnCRtainTS + copy rule", "unc_copy"), ("UnCRtainTS + correction head", "uncs_head"),
        ("UnCRtainTS + head + copy rule", "uncs_head_copy")]
print("Official protocol, 3 test regions, n=1826 (excl. = the 1233 patches whose target is not an input)\n")
print("| Method | RMSE | SSIM | SAM | RMSE excl. | SSIM excl. | america | africa | asiaEast |")
print("|---|---|---|---|---|---|---|---|---|")
base = None
for name, f in rows:
    p = R + f + ".json"
    if not os.path.exists(p):
        print(f"| {name} | (missing) |"); continue
    d = json.load(open(p)); m, e = d["metrics"], d["metrics_excl_identical"]
    print(f"| {name} | {m['RMSE']:.4f} | {m['SSIM']:.3f} | {m['SAM']:.2f} | {e['RMSE']:.4f} | {e['SSIM']:.3f} | "
          + " | ".join(f"{d['per_region'][r]['RMSE']:.4f}" for r in ["america", "africa", "asiaEast"]) + " |")
EOF
