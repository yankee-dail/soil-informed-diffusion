#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv; need_data

export SPEED_STEPS="${SPEED_STEPS:-50}"
say "Timing $SPEED_STEPS steps"
echo "Multiply the reported s/step by the steps per epoch and by EPOCHS."

STAGES="speed" USE_TERRAIN="${USE_TERRAIN:-0}" "$RUN"
