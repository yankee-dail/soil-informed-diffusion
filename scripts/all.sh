#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

usage() {
  cat <<'USAGE'
Usage: scripts/all.sh [region] [train_rois] [test_rois]

Runs everything end to end: setup, download, terrain, training, ablation, evaluation
and the report. Hours to days depending on the machine and how much data is requested.

  scripts/all.sh asiaWest all all
USAGE
}
[[ "${1:-}" == -h || "${1:-}" == --help ]] && { usage; exit 0; }

"$ROOT/scripts/setup.sh"
"$ROOT/scripts/download.sh" "$@"
"$ROOT/scripts/terrain.sh"
"$ROOT/scripts/train.sh" --fresh
"$ROOT/scripts/report.sh"
