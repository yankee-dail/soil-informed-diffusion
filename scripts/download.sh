#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

usage() {
  cat <<'USAGE'
Usage: scripts/download.sh [region] [train_rois] [test_rois]

  region       africa | america | asiaEast | asiaWest | europa   (default: asiaWest)
  train_rois   space-separated list, or "all"   (default: ROIs1970/57 ROIs1970/83)
  test_rois    space-separated list, or "all"   (default: ROIs1868/100)

Target directory is $DATA_DIR (default ~/data/SEN12MSCRTS).
One ROI is 20-25 GB. Whole regions: asiaWest ~171 GB, europa ~427 GB.
Archives stream through tar, so only the selected ROIs are written, but the whole
archive still crosses the network. Interrupted runs can simply be repeated.

Examples:
  scripts/download.sh
  scripts/download.sh europa all all
  scripts/download.sh asiaWest "ROIs2017/69 ROIs2017/115" ""
USAGE
}
[[ "${1:-}" == -h || "${1:-}" == --help ]] && { usage; exit 0; }

export REGION="${1:-${REGION:-asiaWest}}"
export TRAIN_ROIS="${2-${TRAIN_ROIS-ROIs1970/57 ROIs1970/83}}"
export TEST_ROIS="${3-${TEST_ROIS-ROIs1868/100}}"
DEST="${DATA_DIR:-$HOME/data/SEN12MSCRTS}"

say "Downloading $REGION into $DEST"
echo "  train: ${TRAIN_ROIS:-(none)}"
echo "  test:  ${TEST_ROIS:-(none)}"
df -h "$(dirname "$DEST")" | tail -1

STAGES="download" keep_awake "$RUN"
