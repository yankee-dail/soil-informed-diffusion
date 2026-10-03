#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv; need_data

usage() {
  cat <<'USAGE'
Usage: scripts/eval.sh [max_samples]

Evaluates the least_cloudy baseline and whichever trained checkpoints exist, then prints
the comparison table. Results land in results_diffusion/.

  max_samples   cap the test set for a quick check (default: all 300)

  EVAL_STEPS=25 scripts/eval.sh 50
USAGE
}
[[ "${1:-}" == -h || "${1:-}" == --help ]] && { usage; exit 0; }

[[ -n "${1:-}" ]] && export EVAL_MAX_SAMPLES="$1"
say "Evaluating (${EVAL_MAX_SAMPLES:-all} samples, ${EVAL_STEPS:-50} DDIM steps)"

STAGES="eval" keep_awake "$RUN"
