"""Training-free radiometric corrections of a stored base prediction, as baselines for the head.

Each one uses only the inputs: the clear pixels (our s2cloudless masks) of the least cloudy input
frame serve as the radiometric reference, since the target date is unknown at test time. Where that
frame has fewer than MIN_CLEAR clear pixels the base prediction is returned unchanged.

  offset      base + per-band mean of (input - base) over the clear pixels
  gain_offset base mapped per band by the least-squares line input ~ a * base + c fitted on the clear pixels
  histmatch   per band, the base's quantiles mapped onto those of the clear input pixels
  composite   base, with the clear pixels of the least cloudy input pasted in

Eval as any adapter (needs --base_pred 1 --base_file unc_pred_ens.npy --s2c 1):

    python ../sen12mscrts/eval_sen12mscrts.py ... --model colour_baselines:histmatch
"""
from __future__ import annotations

import os

import numpy as np

MIN_CLEAR = int(os.environ.get("CB_MIN_CLEAR", "655"))  # 1% of a 256 x 256 patch


def _reference(batch):
    """(base (B,13,H,W), frame (B,13,H,W) least cloudy by s2cloudless, clear (B,H,W) bool)."""
    inp = batch["input"]
    base = np.asarray(inp["base"], dtype=np.float32)
    cov = np.stack([np.asarray(c, dtype=np.float32) for c in inp["coverage_s2c"]], 1)
    best = cov.argmin(1)
    frames = np.stack([np.asarray(f, dtype=np.float32) for f in inp["S2"]], 1)
    masks = np.stack([np.asarray(m, dtype=np.float32) for m in inp["masks_s2c"]], 1)
    idx = np.arange(len(base))
    return base, frames[idx, best], masks[idx, best] < 0.5


def _per_patch(batch, fn):
    base, frame, clear = _reference(batch)
    out = base.copy()
    for b in range(len(base)):
        if clear[b].sum() >= MIN_CLEAR:
            out[b] = fn(base[b], frame[b], clear[b])
    return np.clip(out, 0, 1)


def _offset(p, f, k):
    return p + (f[:, k] - p[:, k]).mean(1)[:, None, None]


def _gain_offset(p, f, k):
    out = np.empty_like(p)
    for c in range(p.shape[0]):
        x, y = p[c][k].astype(np.float64), f[c][k].astype(np.float64)
        vx = x.var()
        a = ((x - x.mean()) * (y - y.mean())).mean() / vx if vx > 1e-10 else 1.0
        a = float(np.clip(a, 0.5, 2.0))  # a degenerate fit on a few pixels must not blow the band up
        out[c] = a * p[c] + (y.mean() - a * x.mean())
    return out


def _histmatch(p, f, k):
    out = np.empty_like(p)
    q = np.linspace(0, 1, 257)
    for c in range(p.shape[0]):
        src = np.quantile(p[c], q)
        ref = np.quantile(f[c][k], q)
        src = np.maximum.accumulate(src + np.arange(len(q)) * 1e-9)  # strictly increasing for interp
        out[c] = np.interp(p[c], src, ref)
    return out


def _composite(p, f, k):
    return np.where(k[None], f, p)


def offset(batch):
    return _per_patch(batch, _offset)


def gain_offset(batch):
    return _per_patch(batch, _gain_offset)


def histmatch(batch):
    return _per_patch(batch, _histmatch)


def composite(batch):
    return _per_patch(batch, _composite)


def mean_residual(batch):
    """base + mu, the mean training residual per band of the head (band_stats_uncs_3reg.pt): no network."""
    import torch
    mu = torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "band_stats_uncs_3reg.pt"),
                    weights_only=True).numpy()[0][:, None, None]
    return np.clip(np.asarray(batch["input"]["base"], dtype=np.float32) + mu, 0, 1)
