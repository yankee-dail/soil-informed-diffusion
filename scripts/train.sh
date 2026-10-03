#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv; need_data

usage() {
  cat <<'USAGE'
Usage: scripts/train.sh [--fresh]

Trains two models - one with terrain conditioning, one without - then evaluates both
against the least_cloudy baseline.

  --fresh   delete previous checkpoints and cached band statistics first

Tunables (environment):
  EPOCHS=40  BATCH_SIZE=8  PATCH=0  BASE_CH=48  NUM_WORKERS=6  AUGMENT=1
  EVAL_STEPS=50  CLOUD_MASKS=cloud_cloudshadow_mask  USE_TERRAIN=1

On a machine with a real GPU:
  EPOCHS=100 BATCH_SIZE=16 PATCH=128 NUM_WORKERS=16 scripts/train.sh
USAGE
}
[[ "${1:-}" == -h || "${1:-}" == --help ]] && { usage; exit 0; }

if [[ "${1:-}" == --fresh ]]; then
  say "Removing previous checkpoints"
  rm -rf "$ROOT/diffusion/runs/exp_terrain" "$ROOT/diffusion/runs/exp_noterrain" \
         "$ROOT/diffusion/band_stats.pt"
fi

if [[ "${USE_TERRAIN:-1}" == 1 ]]; then
  compgen -G "${TERRAIN_CACHE:-$ROOT/diffusion/terrain_cache}/*_cov.npy" >/dev/null \
    || fail "Terrain cache is empty. Run scripts/terrain.sh, or set USE_TERRAIN=0."
fi

mkdir -p "$ROOT/logs"
say "Training, ablation and evaluation"
echo "EPOCHS=${EPOCHS:-40} BATCH_SIZE=${BATCH_SIZE:-8} PATCH=${PATCH:-0} NUM_WORKERS=${NUM_WORKERS:-6}"

STAGES="train ablation eval" keep_awake "$RUN" 2>&1 | tee "$ROOT/logs/train_$(date +%Y%m%d_%H%M).log"
