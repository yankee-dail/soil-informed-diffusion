#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

REGIONS_ALL="africa america asiaEast asiaWest europa"

size_of() {
  case "$1" in
    africa)   echo 95  ;;
    america)  echo 105 ;;
    asiaEast) echo 119 ;;
    asiaWest) echo 86  ;;
    europa)   echo 213 ;;
    *)        echo 0   ;;
  esac
}

usage() {
  cat <<'USAGE'
Usage: scripts/download_all.sh [options] [region ...]

Fetches whole regions of SEN12MS-CR-TS, train and test splits, S2 and S1.
With no regions named it takes all five, which is 617 GiB on disk.

  -j N        parallel region downloads (default 2)
  -d DIR      destination (default $DATA_DIR, else ~/data/SEN12MSCRTS)
  -n          report sizes and free space, download nothing
  -h          this text

  africa 95 GiB   america 105   asiaEast 119   asiaWest 86   europa 213

Downloading all five is the setting that makes the evaluation comparable with the
published table, because the official test split spans every continent. Train and
evaluate with REGION=all afterwards.

Each archive streams straight into tar and is marked done, so an interrupted run is
resumed by repeating the command. Expect this to take many hours; run it under tmux.

  scripts/download_all.sh
  scripts/download_all.sh -j 3 europa asiaEast
  scripts/download_all.sh -n
USAGE
}

JOBS=2
DRY=0
DEST="${DATA_DIR:-$HOME/data/SEN12MSCRTS}"
while getopts "j:d:nh" opt; do
  case $opt in
    j) JOBS="$OPTARG" ;;
    d) DEST="$OPTARG" ;;
    n) DRY=1 ;;
    h) usage; exit 0 ;;
    *) usage; exit 1 ;;
  esac
done
shift $((OPTIND - 1))

REGIONS="${*:-$REGIONS_ALL}"
need=0
for r in $REGIONS; do
  sz=$(size_of "$r")
  [[ "$sz" != 0 ]] || fail "Unknown region '$r'. Pick from: $REGIONS_ALL"
  need=$((need + sz))
done

mkdir -p "$DEST"
avail=$(df -k "$DEST" | awk 'NR==2 {printf "%d", $4/1048576}')
have=$(du -sk "$DEST" 2>/dev/null | awk '{printf "%d", $1/1048576}')

say "Regions: $REGIONS"
printf '  needed   %5d GiB\n  free     %5d GiB\n  already  %5d GiB in %s\n' \
       "$need" "$avail" "${have:-0}" "$DEST"

if [ "$avail" -lt "$need" ]; then
  echo
  echo "Not enough space for that set. Options:"
  echo "  - fetch fewer regions, e.g. scripts/download_all.sh asiaWest africa"
  echo "  - point somewhere larger with -d /path"
  [ "$DRY" -eq 1 ] || fail "Refusing to start."
fi
[ "$DRY" -eq 1 ] && exit 0

mkdir -p "$ROOT/logs"
started=$(date +%s)
for r in $REGIONS; do
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 5; done
  log="$ROOT/logs/download_$r.log"
  echo "  $r -> $log"
  ( DATA_DIR="$DEST" REGION="$r" TRAIN_ROIS=all TEST_ROIS=all STAGES="download" \
      "$RUN" >"$log" 2>&1 && echo "  $r done" || echo "  $r FAILED (see $log)" ) &
done
wait

say "Finished in $(( ($(date +%s) - started) / 60 )) min"
du -sh "$DEST" 2>/dev/null
for r in $REGIONS; do
  n=$(ls -d "$DEST"/.*_"$r"*.done 2>/dev/null | wc -l | tr -d ' ')
  printf '  %-10s %s archives marked complete\n' "$r" "$n"
done
echo
echo "Next: scripts/terrain.sh, then REGION=all scripts/train.sh --fresh"
