#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv; need_data

say "Terrain covariates from SRTM"
echo "cache: ${TERRAIN_CACHE:-$ROOT/diffusion/terrain_cache}"
[[ -n "${TERRAIN_LIMIT:-}" ]] && echo "limit: $TERRAIN_LIMIT patches"

STAGES="terrain" keep_awake "$RUN"
