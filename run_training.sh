#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
DIFF_DIR="$ROOT_DIR/diffusion"
PY="$ROOT_DIR/.venv/bin/python"

STAGES="${STAGES:-setup smoke terrain speed train ablation eval}"
REPO="${REPO:-$HOME/UnCRtainTS}"
REGION="${REGION:-asiaWest}"
CLOUD_MASKS="${CLOUD_MASKS:-cloud_cloudshadow_mask}"
DATA_DIR="${DATA_DIR:-$HOME/data/SEN12MSCRTS}"
TRAIN_ROIS="${TRAIN_ROIS-ROIs1970/57 ROIs1970/83}"
TEST_ROIS="${TEST_ROIS-ROIs1868/100}"
TRAIN_ROOT="${TRAIN_ROOT:-$DATA_DIR}"
TEST_ROOT="${TEST_ROOT:-$DATA_DIR}"
TERRAIN_CACHE="${TERRAIN_CACHE:-$DIFF_DIR/terrain_cache}"
TERRAIN_LIMIT="${TERRAIN_LIMIT:-}"
USE_TERRAIN="${USE_TERRAIN:-1}"

EPOCHS="${EPOCHS:-40}"
BATCH_SIZE="${BATCH_SIZE:-8}"
PATCH="${PATCH:-0}"
BASE_CH="${BASE_CH:-48}"
NUM_WORKERS="${NUM_WORKERS:-6}"
SPEED_STEPS="${SPEED_STEPS:-500}"
AUGMENT="${AUGMENT:-1}"
SEED="${SEED:-0}"
SNAPSHOT_EVERY="${SNAPSHOT_EVERY:-0}"
EMA="${EMA:-0.999}"
VARIANT="${VARIANT:-base}"
# base: absolute target, eps; v2: residual target, eps, min-SNR; v3: v2 with v-prediction;
# reg: the same UNet as a one-pass L1 regression on the residual (baseline, no diffusion)
case "$VARIANT" in
  base) TARGET_MODE="${TARGET_MODE:-absolute}"; LOSS_WEIGHT="${LOSS_WEIGHT:-uniform}"; PRED="${PRED:-eps}" ;;
  v2)   TARGET_MODE="${TARGET_MODE:-residual}"; LOSS_WEIGHT="${LOSS_WEIGHT:-min_snr}"; PRED="${PRED:-eps}" ;;
  v3)   TARGET_MODE="${TARGET_MODE:-residual}"; LOSS_WEIGHT="${LOSS_WEIGHT:-min_snr}"; PRED="${PRED:-v}" ;;
  reg)  TARGET_MODE="${TARGET_MODE:-residual}"; LOSS_WEIGHT="${LOSS_WEIGHT:-uniform}"; OBJECTIVE="${OBJECTIVE:-regression}" ;;
  regb) TARGET_MODE="${TARGET_MODE:-residual}"; LOSS_WEIGHT="${LOSS_WEIGHT:-uniform}"; OBJECTIVE="${OBJECTIVE:-regression}"; BLEND="${BLEND:-1}" ;;
  # regb plus a learned per-pixel mixture of copy / temporal composite / network (hybrid method)
  # regb trained against cloud-mask false positives, with a gradient loss for sharper output
  regbn) TARGET_MODE="${TARGET_MODE:-residual}"; LOSS_WEIGHT="${LOSS_WEIGHT:-uniform}"; OBJECTIVE="${OBJECTIVE:-regression}"; BLEND="${BLEND:-1}"; MASK_NOISE="${MASK_NOISE:-0.5}"; GRAD_LOSS="${GRAD_LOSS:-1.0}" ;;
  # regbn plus a global per-band correction of the clear pixels (low-cloud fix)
  regbs) TARGET_MODE="${TARGET_MODE:-residual}"; LOSS_WEIGHT="${LOSS_WEIGHT:-uniform}"; OBJECTIVE="${OBJECTIVE:-regression}"; BLEND="${BLEND:-1}"; MASK_NOISE="${MASK_NOISE:-0.5}"; GRAD_LOSS="${GRAD_LOSS:-1.0}"; SHIFT="${SHIFT:-1}" ;;
  mixb) TARGET_MODE="${TARGET_MODE:-residual}"; LOSS_WEIGHT="${LOSS_WEIGHT:-uniform}"; OBJECTIVE="${OBJECTIVE:-regression}"; BLEND="${BLEND:-1}"; MIX="${MIX:-1}" ;;
  *)    TARGET_MODE="${TARGET_MODE:-absolute}"; LOSS_WEIGHT="${LOSS_WEIGHT:-uniform}" ;;
esac
OBJECTIVE="${OBJECTIVE:-diffusion}"
PRED="${PRED:-v}"
BLEND="${BLEND:-0}"            # 1: cloud masks as input, keep the least cloudy frame's clear pixels
MASK_DILATE="${MASK_DILATE:-2}"
VAL_EVERY="${VAL_EVERY:-5}"
# REGION may list several regions (america,africa,asiaEast); runs, stats and results of anything
# but america alone get a suffix so they never overwrite the america runs
RUN_TAG="${RUN_TAG-}"
[[ -z "$RUN_TAG" && "$REGION" != america ]] && RUN_TAG="_${REGION//,/-}"
STATS_CACHE="${STATS_CACHE:-$DIFF_DIR/band_stats_${VARIANT}${RUN_TAG}.pt}"
# fine-tuning: start a new run from these weights (and their band statistics), epoch count reset
FINETUNE_FROM="${FINETUNE_FROM:-}"
VAL_BATCHES="${VAL_BATCHES:-16}"
PATIENCE="${PATIENCE:-0}"
LOG_EVERY="${LOG_EVERY:-20}"
EVAL_STEPS="${EVAL_STEPS:-50}"
EVAL_BATCH="${EVAL_BATCH:-8}"
EVAL_SAMPLES="${EVAL_SAMPLES:-1}"
EVAL_CKPT="${EVAL_CKPT:-best.pt}"
CACHE_DIR="${CACHE_DIR-$ROOT_DIR/patch_cache}"
EVAL_MAX_SAMPLES="${EVAL_MAX_SAMPLES:-}"
# validation patches scored by RMSE: regression is one forward pass, so score them all
VAL_SAMPLE_BATCHES="${VAL_SAMPLE_BATCHES:-$([[ "$OBJECTIVE" == regression ]] && echo 0 || echo 2)}"

RUN_TERRAIN="$DIFF_DIR/runs/${VARIANT}_terrain${RUN_TAG}"
RUN_NOTERRAIN="$DIFF_DIR/runs/${VARIANT}_noterrain${RUN_TAG}"
RESULTS="$ROOT_DIR/results_diffusion"
LOG_DIR="$ROOT_DIR/logs"
mkdir -p "$RESULTS" "$LOG_DIR"

if [[ "$DATA_DIR" == /Volumes/* ]]; then
  vol="/Volumes/$(echo "$DATA_DIR" | cut -d/ -f3)"
  mount | grep -q " on $vol " || { echo "ERROR: $vol is not mounted — connect the drive first" >&2; exit 1; }
fi

log()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
die()  { printf '\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }
has()  { [[ " $STAGES " == *" $1 "* ]]; }
need() { [[ -n "${!1}" ]] || die "$1 is not set (needed for stage '$2')"; }

train() {
  local out="$1" mode="$2"; shift 2
  local targs=()
  if [[ "$mode" == terrain ]]; then
    [[ -d "$TERRAIN_CACHE" ]] && compgen -G "$TERRAIN_CACHE/*_cov.npy" >/dev/null \
      || die "terrain cache $TERRAIN_CACHE is empty — run STAGES=\"terrain\" first, or pass USE_TERRAIN=0"
    targs=(--terrain_cache "$TERRAIN_CACHE")
  fi
  local resume=()
  if [[ -f "$out/last.pt" ]]; then
    resume=(--resume "$out/last.pt"); echo "resuming from $out/last.pt"
  elif [[ -n "$FINETUNE_FROM" ]]; then
    [[ -f "$FINETUNE_FROM" ]] || die "FINETUNE_FROM=$FINETUNE_FROM does not exist"
    resume=(--resume "$FINETUNE_FROM" --reset_epochs); echo "fine-tuning from $FINETUNE_FROM"
  fi
  (cd "$DIFF_DIR" && "$PY" train.py --repo "$REPO" --root "$TRAIN_ROOT" --region "$REGION" \
      --epochs "$EPOCHS" --batch_size "$BATCH_SIZE" --patch "$PATCH" --base_ch "$BASE_CH" \
      --num_workers "$NUM_WORKERS" --cloud_masks "$CLOUD_MASKS" --log_every "$LOG_EVERY" \
      --augment "$AUGMENT" --seed "$SEED" --snapshot_every "$SNAPSHOT_EVERY" \
      --ema "$EMA" --val_batches "$VAL_BATCHES" --patience "$PATIENCE" \
      --target "$TARGET_MODE" --loss_weight "$LOSS_WEIGHT" --objective "$OBJECTIVE" --pred "$PRED" --blend "$BLEND" --mix "${MIX:-0}" --shift "${SHIFT:-0}" --mask_noise "${MASK_NOISE:-0}" --grad_loss "${GRAD_LOSS:-0}" --mask_dilate "$MASK_DILATE" --val_every "$VAL_EVERY" --val_sample_batches "$VAL_SAMPLE_BATCHES" --stats_cache "$STATS_CACHE" ${CACHE_DIR:+--cache_dir "$CACHE_DIR"} --out "$out" ${targs[@]+"${targs[@]}"} \
      ${resume[@]+"${resume[@]}"} "$@") 2>&1 | tee -a "$LOG_DIR/$(basename "$out").log"
}

ckpt_for() {
  # best.pt only exists when training had a validation split
  if [[ -f "$1/$EVAL_CKPT" ]]; then echo "$1/$EVAL_CKPT"
  elif [[ -f "$1/last.pt" ]]; then echo "$1/last.pt"; fi
}

evaluate() {
  local envs=(PYTHONPATH=. DIFF_CKPT="$1" DIFF_STEPS="$EVAL_STEPS" DIFF_SAMPLES="$EVAL_SAMPLES" DIFF_GATE="${GATE:-0}")
  [[ -n "$3" ]] && envs+=(DIFF_TERRAIN="$3")
  (cd "$DIFF_DIR" && env "${envs[@]}" \
      "$PY" ../sen12mscrts/eval_sen12mscrts.py --repo "$REPO" --root2 "$TEST_ROOT" \
      --region "$REGION" --cloud_masks "$CLOUD_MASKS" --batch_size "$EVAL_BATCH" --model my_adapter:predict \
      ${CACHE_DIR:+--cache_dir "$CACHE_DIR"} \
      ${EVAL_MAX_SAMPLES:+--max_samples "$EVAL_MAX_SAMPLES"} --out "$2") 2>&1 | tee -a "$LOG_DIR/eval.log"
}

if has setup; then
  log "setup"
  [[ -x "$PY" ]] || python3 -m venv "$ROOT_DIR/.venv"
  "$PY" -m pip install -q --upgrade pip
  "$PY" -m pip install -q -r "$DIFF_DIR/requirements.txt" "numpy<2"
  [[ -d "$REPO" ]] || git clone https://github.com/PatrickTUM/UnCRtainTS "$REPO"
  "$PY" -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| mps', torch.backends.mps.is_available())"
fi

if has download; then
  [[ "$REGION" == all ]] && die "There is no archive for REGION=all; the data is published per region. Use scripts/download_all.sh, then train with REGION=all."
  log "download $REGION: train [$TRAIN_ROIS] test [$TEST_ROIS] -> $DATA_DIR"
  mkdir -p "$DATA_DIR"
  base="https://dataserv.ub.tum.de/s"
  for split in train test; do
    if [[ $split == train ]]; then share=m1639953 suffix="" rois="$TRAIN_ROIS"
    else share=m1659251 suffix="_test" rois="$TEST_ROIS"; fi
    [[ -n "$rois" ]] || { echo "no $split ROIs requested, skipping"; continue; }
    for mod in s2 s1; do
      name="${mod}_${REGION}${suffix}"
      pats=(); want=()
      for r in $rois; do
        if [[ "$r" == all ]]; then pats=("*"); want=(all); break; fi
        [[ -f "$DATA_DIR/.${name}.${r//\//_}.done" ]] && continue
        pats+=("*/$r/*"); want+=("$r")
      done
      if [[ ${#want[@]} -eq 0 ]]; then echo "skip $name (all requested ROIs already present)"; continue; fi
      echo "streaming $name.tar.gz for: ${want[*]}"
      wildcards=(); tar --version 2>/dev/null | grep -q GNU && wildcards=(--wildcards)
      curl -fL -# "$base/$share/download?path=/&files=$name.tar.gz" \
        | tar -xzf - -C "$DATA_DIR" --strip-components 1 ${wildcards[@]+"${wildcards[@]}"} "${pats[@]}" \
        || die "download/extract of $name failed (re-run to retry this archive)"
      for r in "${want[@]}"; do touch "$DATA_DIR/.${name}.${r//\//_}.done"; done
      df -h "$DATA_DIR" | tail -1
    done
  done
  du -sh "$DATA_DIR"/ROIs*/* 2>/dev/null || true
fi

if has smoke; then
  log "smoke test (synthetic data)"
  (cd "$DIFF_DIR" && "$PY" train.py --dry_run --max_steps 20 --out runs/smoke)
  (cd "$DIFF_DIR" && PYTHONPATH=. DIFF_CKPT=runs/smoke/last.pt DIFF_STEPS=5 \
      "$PY" ../sen12mscrts/eval_sen12mscrts.py --dry_run --model my_adapter:predict --out runs/smoke/smoke_eval.json)
fi

if has terrain && [[ "$USE_TERRAIN" == 1 ]]; then
  need TRAIN_ROOT terrain
  log "terrain covariates -> $TERRAIN_CACHE"
  (cd "$DIFF_DIR" && "$PY" terrain.py --data_root "$TRAIN_ROOT" --cache "$TERRAIN_CACHE" \
      ${TERRAIN_LIMIT:+--limit "$TERRAIN_LIMIT"}) 2>&1 | tee -a "$LOG_DIR/terrain.log"
fi

if has speed; then
  need TRAIN_ROOT speed
  log "speed check: $SPEED_STEPS steps"
  mode=none; [[ "$USE_TERRAIN" == 1 ]] && mode=terrain
  rm -rf "$DIFF_DIR/runs/speed"
  train "$DIFF_DIR/runs/speed" "$mode" --max_steps "$SPEED_STEPS"
  echo "Use the '(Ns elapsed)' figure above to extrapolate full-run time before continuing."
fi

if has train; then
  need TRAIN_ROOT train
  if [[ "$USE_TERRAIN" == 1 ]]; then
    log "train WITH terrain -> $RUN_TERRAIN"
    train "$RUN_TERRAIN" terrain
  else
    log "train WITHOUT terrain -> $RUN_NOTERRAIN"
    train "$RUN_NOTERRAIN" none
  fi
fi

# ABLATION=0 skips the run without terrain (it doubles the training time)
if has ablation && [[ "$USE_TERRAIN" == 1 ]] && [[ "${ABLATION:-1}" == 1 ]]; then
  need TRAIN_ROOT ablation
  log "ablation: train WITHOUT terrain -> $RUN_NOTERRAIN"
  train "$RUN_NOTERRAIN" none
fi

if has eval; then
  need TEST_ROOT eval
  [[ -n "$EVAL_MAX_SAMPLES" ]] && echo "NOTE: EVAL_MAX_SAMPLES=$EVAL_MAX_SAMPLES — these numbers are a wiring check, not results"
  # the baseline does not depend on the model: reuse its result (FORCE_BASELINE=1 recomputes it)
  if [[ -f "$RESULTS/least_cloudy${RUN_TAG}.json" && -z "$EVAL_MAX_SAMPLES" && "${FORCE_BASELINE:-0}" != 1 ]]; then
    log "eval: least_cloudy baseline already in $RESULTS/least_cloudy${RUN_TAG}.json (FORCE_BASELINE=1 reruns it)"
  else
    log "eval: least_cloudy baseline (reproduction check)"
    (cd "$DIFF_DIR" && "$PY" ../sen12mscrts/eval_sen12mscrts.py --repo "$REPO" --root2 "$TEST_ROOT" \
        --region "$REGION" --cloud_masks "$CLOUD_MASKS" ${EVAL_MAX_SAMPLES:+--max_samples "$EVAL_MAX_SAMPLES"} \
        ${CACHE_DIR:+--cache_dir "$CACHE_DIR"} \
        --model least_cloudy --out "$RESULTS/least_cloudy${RUN_TAG}.json") 2>&1 | tee -a "$LOG_DIR/eval.log"
  fi

  jsons=("$RESULTS/least_cloudy${RUN_TAG}.json")
  if [[ -n "$(ckpt_for "$RUN_TERRAIN")" ]]; then
    log "eval: diffusion WITH terrain ($(ckpt_for "$RUN_TERRAIN"))"
    evaluate "$(ckpt_for "$RUN_TERRAIN")" "$RESULTS/${VARIANT}_terrain${RUN_TAG}.json" "$TERRAIN_CACHE"
    jsons+=("$RESULTS/${VARIANT}_terrain${RUN_TAG}.json")
  fi
  if [[ -n "$(ckpt_for "$RUN_NOTERRAIN")" ]]; then
    log "eval: diffusion WITHOUT terrain (ablation, $(ckpt_for "$RUN_NOTERRAIN"))"
    evaluate "$(ckpt_for "$RUN_NOTERRAIN")" "$RESULTS/${VARIANT}_noterrain${RUN_TAG}.json" ""
    jsons+=("$RESULTS/${VARIANT}_noterrain${RUN_TAG}.json")
  fi

  log "compare"
  "$PY" "$ROOT_DIR/sen12mscrts/compare.py" "${jsons[@]}" | tee "$RESULTS/compare${RUN_TAG}.txt"
  echo; echo "Send back: ${jsons[*]}"
fi

log "done"
