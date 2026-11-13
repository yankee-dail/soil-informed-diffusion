#!/usr/bin/env bash
# After pipeline_uncs2.sh: head v2 on all 5 test regions, two more seeds, and two ablations
# (no terrain; no s2cloudless input channels, target rule kept). One GPU job at a time. Run from diffusion/.
set -u
PY=../.venv/Scripts/python.exe
C=../patch_cache
R=../results_diffusion/official
step() { echo "== $(date '+%F %T') $*"; }

step "waiting for pipeline_uncs2.sh"
until grep -q " done$" ../logs/pipeline_uncs2.log 2>/dev/null; do sleep 120; done
step "waiting for test s2cloudless masks (all 5 regions) and the asiaWest/europa terrain"
for d in $C/test_*; do until [ -f "$d/coverage_s2c.npy" ]; do sleep 120; done; done
until [ "$(grep -c '^done\.' ../logs/terrain_test_2reg.log 2>/dev/null)" -ge 6 ]; do sleep 120; done
grep "^done\." ../logs/terrain_test_2reg.log

train() {  # train <out> <seed> [extra train.py args...]
  local out=$1 seed=$2; shift 2
  if [ -f "$out/best.pt" ]; then echo "   $out exists, not retrained"; return; fi
  step "training $out (seed $seed $*)"
  "$PY" train.py --repo "../~/UnCRtainTS" --root D:/data/SEN12MSCRTS --region america,africa,asiaEast \
    --epochs 15 --batch_size 16 --patch 128 --base_ch 48 --num_workers 4 --cloud_masks cloud_cloudshadow_mask \
    --log_every 20 --augment 1 --seed "$seed" --snapshot_every 0 --ema 0.999 --val_batches 16 --patience 0 \
    --target residual --loss_weight uniform --objective regression --pred v --blend 1 --mix 0 --shift 1 \
    --base 1 --mask_noise 0.5 --grad_loss 1.0 --mask_dilate 2 --val_every 1 --val_sample_batches 0 \
    --target_rule s2c_clear --val_protocol official --stats_cache band_stats_uncs2_3reg.pt \
    --cache_dir ../patch_cache --out "$out" "$@" > "../logs/$(basename "$out").log" 2>&1
  echo "   exit $?"
  grep -E "new best|done\." "../logs/$(basename "$out").log" | tail -3
}

ALL=america,africa,asiaEast,asiaWest,europa
run() {  # run <name> <model> <ckpt> <terrain dir or ""> [VAR=value ...]
  local name=$1 model=$2 ck=$3 terr=$4; shift 4
  [ -f "$R/$name.json" ] && { echo "   $name exists"; return; }
  echo "== $(date '+%T') $name ($model $ck terrain=${terr:-off} $*)"
  env PYTHONPATH=. DIFF_CKPT="$ck" ${terr:+DIFF_TERRAIN=$terr} "$@" \
    "$PY" ../sen12mscrts/eval_sen12mscrts.py --region "$ALL" --cloud_masks cloud_cloudshadow_mask \
    --cache_dir ../patch_cache --protocol official --batch_size 8 --base_pred 1 --s2c 1 \
    --model "$model" --out "$R/$name.json" > "../logs/official_$name.log" 2>&1
  echo "   exit $?"
}

V1=runs/uncs_terrain_america-africa-asiaEast/best.pt
V2=runs/uncs2_terrain_america-africa-asiaEast
step "5-region evaluation"
run unc_copy_s2c_5reg      uncrtaints_adapter:predict_cached "$V1" "" UNC_COPY_CLEAR=0
run uncs_head_5reg         my_adapter:predict "$V1" terrain_cache DIFF_COPY_CLEAR=-1
run uncs2_head_5reg        my_adapter:predict "$V2/best.pt" terrain_cache DIFF_COPY_CLEAR=-1
run uncs2_head_copy_5reg   my_adapter:predict "$V2/best.pt" terrain_cache DIFF_COPY_CLEAR=0

for s in 1 2; do
  train "${V2}_seed$s" "$s" --s2c 1 --terrain_cache terrain_cache
  run "uncs2_seed${s}_head_5reg"      my_adapter:predict "${V2}_seed$s/best.pt" terrain_cache DIFF_COPY_CLEAR=-1
  run "uncs2_seed${s}_head_copy_5reg" my_adapter:predict "${V2}_seed$s/best.pt" terrain_cache DIFF_COPY_CLEAR=0
done

step "ablations"
train runs/uncs2_noterrain_america-africa-asiaEast 0 --s2c 1
run uncs2_noterrain_head_5reg my_adapter:predict runs/uncs2_noterrain_america-africa-asiaEast/best.pt "" DIFF_COPY_CLEAR=-1
train runs/uncs2_nos2c_terrain_america-africa-asiaEast 0 --s2c 0 --terrain_cache terrain_cache
run uncs2_nos2c_head_5reg     my_adapter:predict runs/uncs2_nos2c_terrain_america-africa-asiaEast/best.pt terrain_cache DIFF_COPY_CLEAR=-1

"$PY" - <<'EOF' | tee "$R/table_uncs2_5reg.md"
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
    return [m["RMSE"], m["SSIM"], m["SAM"], e["RMSE"], e["SSIM"], ident] + [d["per_region"][r]["RMSE"] for r in regs]
fmt = [".4f", ".3f", ".2f", ".4f", ".3f", ".4f"] + [".4f"] * len(regs)
print("Official protocol, all 5 test regions (n=3716). excl. = target not an input; ident. = target is an input\n")
print("| Method | RMSE | SSIM | SAM | RMSE excl. | SSIM excl. | RMSE ident. | " + " | ".join(regs) + " |")
print("|---" * (7 + len(regs)) + "|")
rows = [("least_cloudy", ["least_cloudy_5reg"]),
        ("UnCRtainTS (released, model 1)", ["unc_cached_5reg"]),
        ("UnCRtainTS + copy rule (our s2cloudless)", ["unc_copy_s2c_5reg"]),
        ("+ head v1", ["uncs_head_5reg"]),
        ("+ head v2, 3 seeds", ["uncs2_head_5reg", "uncs2_seed1_head_5reg", "uncs2_seed2_head_5reg"]),
        ("+ head v2 + copy rule, 3 seeds", ["uncs2_head_copy_5reg", "uncs2_seed1_head_copy_5reg", "uncs2_seed2_head_copy_5reg"]),
        ("ablation: head v2 without terrain", ["uncs2_noterrain_head_5reg"]),
        ("ablation: head v2 without s2cloudless input", ["uncs2_nos2c_head_5reg"])]
for name, fs in rows:
    ds = [d for d in map(load, fs) if d]
    if not ds:
        print(f"| {name} | (missing) |"); continue
    v = np.array([cols(d) for d in ds])
    cells = [f"{mu:{f}} ± {sd:{f}}" if len(ds) > 1 else f"{mu:{f}}" for mu, sd, f in zip(v.mean(0), v.std(0), fmt)]
    print(f"| {name}{f' (n={len(ds)})' if len(ds) > 1 else ''} | " + " | ".join(cells) + " |")
EOF
step "done"
