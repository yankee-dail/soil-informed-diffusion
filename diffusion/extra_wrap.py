"""Adapter wrapper that records extra per-patch metrics next to the standard evaluation.

    EXTRA_INNER=my_adapter:predict EXTRA_OUT=../results_diffusion/final/extra/h1ens_s0_copy.npz \
        python ../sen12mscrts/eval_sen12mscrts.py ... --model extra_wrap:predict

Calls the inner adapter and, per patch (same order as the .per_patch.npz files), against the target:
  ndvi_mae   mean |NDVI(pred) - NDVI(target)| over pixels (B8, B4)
  ndvi_bias  mean NDVI(pred) - NDVI(target)
  ssim_l     mean luminance term of SSIM (2 mu_x mu_y + C1) / (mu_x^2 + mu_y^2 + C1)
  ssim_cs    mean contrast-structure term (2 s_xy + C2) / (s_x^2 + s_y^2 + C2)
  (11 x 11 Gaussian window, sigma 1.5, zero padding, as metrics.py; SSIM = mean of their product)
  off_rmse   RMSE of the per-band mean error (the part of the error a per-patch band offset removes)
The file is written when the process exits.
"""
from __future__ import annotations

import atexit, importlib, os

import numpy as np
import torch
import torch.nn.functional as F

_inner = None
_rows = {k: [] for k in ("ndvi_mae", "ndvi_bias", "ssim_l", "ssim_cs", "off_rmse")}
_dev = "cuda" if torch.cuda.is_available() else "cpu"


def _gauss(size=11, sigma=1.5):
    ax = torch.arange(size, dtype=torch.float64) - size // 2
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2))
    return g / g.sum()


def _filt(z, g):
    C = z.shape[1]
    k1 = g.view(1, 1, 1, -1).repeat(C, 1, 1, 1)
    z = F.conv2d(z, k1, padding=(0, len(g) // 2), groups=C)
    return F.conv2d(z, k1.transpose(2, 3), padding=(len(g) // 2, 0), groups=C)


def _ndvi(x):
    return (x[:, 7] - x[:, 3]) / (x[:, 7] + x[:, 3] + 1e-6)


def _record(pred, target):
    p = torch.as_tensor(pred, dtype=torch.float64, device=_dev)
    y = torch.as_tensor(target, dtype=torch.float64, device=_dev)
    nd = _ndvi(p) - _ndvi(y)
    _rows["ndvi_mae"] += nd.abs().mean(dim=(1, 2)).tolist()
    _rows["ndvi_bias"] += nd.mean(dim=(1, 2)).tolist()
    g = _gauss().to(_dev)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m1, m2 = _filt(y, g), _filt(p, g)
    s1 = _filt(y * y, g) - m1 * m1
    s2 = _filt(p * p, g) - m2 * m2
    s12 = _filt(y * p, g) - m1 * m2
    _rows["ssim_l"] += ((2 * m1 * m2 + c1) / (m1 * m1 + m2 * m2 + c1)).mean(dim=(1, 2, 3)).tolist()
    _rows["ssim_cs"] += ((2 * s12 + c2) / (s1 + s2 + c2)).mean(dim=(1, 2, 3)).tolist()
    _rows["off_rmse"] += torch.sqrt(((p - y).mean(dim=(2, 3)) ** 2).mean(1)).tolist()


def _save():
    out = os.environ.get("EXTRA_OUT")
    if out and _rows["ndvi_mae"]:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        np.savez_compressed(out, **{k: np.array(v) for k, v in _rows.items()})


atexit.register(_save)


def predict(batch):
    global _inner
    if _inner is None:
        mod, fn = os.environ["EXTRA_INNER"].split(":")
        _inner = getattr(importlib.import_module(mod), fn)
    pred = np.asarray(_inner(batch), dtype=np.float32)
    _record(pred, batch["target"]["S2"][0].numpy())
    return pred
