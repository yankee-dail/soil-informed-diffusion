"""Batch -> (x0, cond) tensors for the diffusion model."""
from __future__ import annotations

import sys

import numpy as np
import torch

from model import S2_BANDS

try:
    from terrain import TerrainCache, _patch_key
except ImportError:
    TerrainCache, _patch_key = None, None


def scale_to_pm1(x):
    return x * 2.0 - 1.0


def unscale(x):
    return ((x + 1.0) / 2.0).clamp(0, 1)


def band_stats(loader, max_batches=40, residual=False):
    """Per-band mean/std of the target over a few batches, as (2, 13)."""
    tot = torch.zeros(S2_BANDS, dtype=torch.float64)
    tot_sq = torch.zeros(S2_BANDS, dtype=torch.float64)
    n = 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        t = _stack_frames(batch["target"]["S2"]).float()
        if residual:
            t = t - reference_frame(batch)
        t = t.double()
        tot += t.sum(dim=(0, 2, 3))
        tot_sq += (t ** 2).sum(dim=(0, 2, 3))
        n += t.shape[0] * t.shape[2] * t.shape[3]
    if n == 0:
        raise RuntimeError("band_stats: loader yielded no batches")
    mean = tot / n
    var = (tot_sq / n - mean ** 2).clamp(min=1e-12)
    return torch.stack([mean, var.sqrt()]).float()


def normalise(x, stats):
    """(B, C, H, W) reflectance -> standardised, with C a multiple of S2_BANDS (frames stacked)."""
    m, sd = stats[0].to(x.device), stats[1].to(x.device)
    reps = x.shape[1] // S2_BANDS
    return (x - m.repeat(reps)[None, :, None, None]) / sd.repeat(reps)[None, :, None, None]


def denormalise(x, stats, clamp=True):
    """Inverse of normalise. clamp=False leaves residuals, which are legitimately negative."""
    m, sd = stats[0].to(x.device), stats[1].to(x.device)
    reps = x.shape[1] // S2_BANDS
    out = x * sd.repeat(reps)[None, :, None, None] + m.repeat(reps)[None, :, None, None]
    return out.clamp(0, 1) if clamp else out


def reference_frame(batch):
    """The least cloudy input frame, (B, 13, H, W), used as the basis in residual mode."""
    inp = batch["input"]
    frames = torch.stack([torch.as_tensor(f, dtype=torch.float32) for f in inp["S2"]], dim=1)
    cov = torch.stack([torch.as_tensor(c, dtype=torch.float32) for c in inp["coverage"]], dim=1)
    best = cov.argmin(dim=1)
    return frames[torch.arange(frames.shape[0]), best]


def _stack_frames(frame_list):
    """list of T tensors (B,C,H,W) -> (B, T*C, H, W)"""
    t = torch.stack([torch.as_tensor(f, dtype=torch.float32) for f in frame_list], dim=1)
    b, T, C, H, W = t.shape
    return t.reshape(b, T * C, H, W)


def _coverage_maps(coverage_list, H, W):
    """list of T scalars-per-sample -> (B, T, H, W) constant maps"""
    cov = torch.stack([torch.as_tensor(c, dtype=torch.float32) for c in coverage_list], dim=1)
    return cov[:, :, None, None].expand(-1, -1, H, W)


_terrain_misses = []


def build_conditioning(batch, terrain_cache=None, stats=None, n_terrain_ch=3, residual=False):
    """stats: (2, 13) per-band mean/std from band_stats(); without it the old [-1, 1] mapping is
    used, which only works for data that actually fills [0, 1] (the mock dataset)."""
    inp = batch["input"]
    S2 = _stack_frames(inp["S2"])
    B, _, H, W = S2.shape
    T = len(inp["S2"])
    cov = _coverage_maps(inp["coverage"], H, W)

    if "S1" in inp and len(inp["S1"]) > 0 and torch.as_tensor(inp["S1"][0]).numel() > 0:
        S1 = _stack_frames(inp["S1"])
    else:
        S1 = torch.zeros(B, T * 2, H, W)

    terr = torch.zeros(B, n_terrain_ch + 1, H, W)
    if terrain_cache is not None and "coord" in inp and "S2 path" in inp and TerrainCache is not None:
        paths0 = inp["S2 path"][0]
        for b in range(B):
            try:
                p = paths0[b]
                key = _patch_key(p)
                arr = terrain_cache.get(key)
                if arr is not None:
                    a = torch.as_tensor(arr, dtype=torch.float32)
                    if a.shape[-2:] != (H, W):
                        a = torch.nn.functional.interpolate(a[None], size=(H, W), mode="bilinear", align_corners=False)[0]


                    a = (a - a.mean(dim=(-2, -1), keepdim=True)) / (a.std(dim=(-2, -1), keepdim=True) + 1e-3)
                    terr[b, :n_terrain_ch] = a
                    terr[b, n_terrain_ch] = 1.0
            except Exception as exc:
                _terrain_misses.append(str(exc))
                if len(_terrain_misses) == 1:
                    print(f"[data] terrain lookup failed ({exc}); those channels stay zero with "
                          f"the validity flag off", file=sys.stderr)


    S2 = normalise(S2, stats) if stats is not None else scale_to_pm1(S2)
    S1 = scale_to_pm1(S1)
    cond = torch.cat([S2, cov, S1, terr], dim=1)
    target = _stack_frames(batch["target"]["S2"])
    if residual:
        target = target - reference_frame(batch)
    x0 = normalise(target, stats) if stats is not None else scale_to_pm1(target)
    return x0, cond


def cond_channels(T=3):
    """S2 frames + coverage maps + SAR frames + (3 terrain covariates + 1 validity flag)."""
    return T * S2_BANDS + T + T * 2 + 4
