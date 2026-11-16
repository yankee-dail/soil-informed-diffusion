"""Image-reconstruction metrics that mirror the reference implementation of
UnCRtainTS (Ebel et al., CVPRW 2023; model/src/learning/metrics.py, `img_metrics`).

Conventions (as in the authors' code):
  * images are float arrays of shape (N, C, H, W) scaled to [0, 1]
    (Sentinel-2 digital numbers are clipped to [0, 10000] and divided by 10000);
  * RMSE and MAE are global means over all bands and pixels of ONE sample;
  * PSNR = 20 * log10(1 / RMSE)  (data range 1);
  * SAM  = mean over pixels of the spectral angle in DEGREES between the
    band vectors of target and prediction (angle over the channel axis);
  * SSIM = 11x11 Gaussian window (sigma 1.5), zero padding, C1 = 0.01**2,
    C2 = 0.03**2, per channel, averaged over channels and pixels
    (the `pytorch_ssim` implementation used by the authors);
  * the reported number is the MEAN OVER SAMPLES of the per-sample metric
    (the authors compute `img_metrics(y[b], out[b])` per sample and average
    with an AverageValueMeter).

Deviation (documented): SAM adds a tiny eps to the denominators so that
all-zero pixels do not produce NaN; the authors' code has no such guard.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

_EPS = 1e-12


def rmse(target: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((target - pred) ** 2)))


def mae(target: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(target - pred)))


def psnr(target: np.ndarray, pred: np.ndarray) -> float:
    return float(20.0 * np.log10(1.0 / max(rmse(target, pred), _EPS)))


def sam(target: np.ndarray, pred: np.ndarray) -> float:
    """Spectral angle mapper in degrees; inputs (N, C, H, W); angle over axis 1."""
    num = np.sum(target * pred, axis=1)
    den = np.sqrt(np.sum(target * target, axis=1)) * np.sqrt(np.sum(pred * pred, axis=1))
    cosang = np.clip(num / (den + _EPS), -1.0, 1.0)
    return float(np.mean(np.arccos(cosang) * 180.0 / np.pi))


def _gauss_1d(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    ax = np.arange(size) - size // 2
    g = np.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


def ssim(target: np.ndarray, pred: np.ndarray, window_size: int = 11, sigma: float = 1.5) -> float:
    """SSIM as in pytorch_ssim (Gaussian window, zero padding, mean over all pixels/channels).
    The 2-D Gaussian window is the outer product of a 1-D one, so the window is applied as two 1-D
    passes (rows, then columns) over all channels at once: same result, about 4x faster."""
    g = _gauss_1d(window_size, sigma)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    a, b = target.astype(np.float64), pred.astype(np.float64)

    def f(z):
        z = ndimage.correlate1d(z, g, axis=-1, mode="constant", cval=0.0)
        return ndimage.correlate1d(z, g, axis=-2, mode="constant", cval=0.0)

    mu1, mu2 = f(a), f(b)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = f(a * a) - mu1_sq
    s2 = f(b * b) - mu2_sq
    s12 = f(a * b) - mu12
    smap = ((2 * mu12 + c1) * (2 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1 + s2 + c2))
    return float(smap.mean(axis=(-2, -1)).mean())


def ssim_batch(target: np.ndarray, pred: np.ndarray, device: str = "cuda",
               window_size: int = 11, sigma: float = 1.5) -> np.ndarray:
    """Per-sample SSIM of a batch (N, C, H, W) with torch on `device`, in float64: the same
    computation as ssim(), to within float rounding (~1e-16), much faster on a GPU."""
    import torch
    import torch.nn.functional as F
    g = torch.as_tensor(_gauss_1d(window_size, sigma), dtype=torch.float64, device=device)
    a = torch.as_tensor(np.asarray(target), device=device).to(torch.float64)
    b = torch.as_tensor(np.asarray(pred), device=device).to(torch.float64)
    N, C, H, W = a.shape
    r = window_size // 2
    z = torch.stack([a, b, a * a, b * b, a * b], 1).reshape(N * 5 * C, 1, H, W)
    z = F.conv2d(z, g.view(1, 1, 1, -1), padding=(0, r))
    z = F.conv2d(z, g.view(1, 1, -1, 1), padding=(r, 0))
    mu1, mu2, e11, e22, e12 = z.reshape(N, 5, C, H, W).unbind(1)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    smap = ((2 * mu12 + c1) * (2 * (e12 - mu12) + c2)) / ((mu1_sq + mu2_sq + c1) * ((e11 - mu1_sq) + (e22 - mu2_sq) + c2))
    return smap.mean(dim=(2, 3)).mean(dim=1).cpu().numpy()


def img_metrics(target: np.ndarray, pred: np.ndarray) -> dict:
    """Metrics for ONE sample; arrays of shape (1, C, H, W) or (C, H, W)."""
    if target.ndim == 3:
        target, pred = target[None], pred[None]
    assert target.shape == pred.shape and target.ndim == 4, (target.shape, pred.shape)
    return {
        "RMSE": rmse(target, pred),
        "MAE": mae(target, pred),
        "PSNR": psnr(target, pred),
        "SAM": sam(target, pred),
        "SSIM": ssim(target, pred),
    }


def img_metrics_batch(target: np.ndarray, pred: np.ndarray, device: str | None = None) -> list:
    """img_metrics for each sample of a batch (N, C, H, W). With a torch device, SSIM (nearly all
    of the time) is computed there for the whole batch; the other metrics are unchanged."""
    s = None
    if device is not None:
        try:
            s = ssim_batch(target, pred, device)
        except Exception as e:  # e.g. out of memory: the CPU path gives the same numbers
            print(f"[metrics] SSIM on {device} failed ({e}); using numpy", flush=True)
    if s is None:
        return [img_metrics(target[b:b + 1], pred[b:b + 1]) for b in range(target.shape[0])]
    out = []
    for b in range(target.shape[0]):
        t, p = target[b:b + 1], pred[b:b + 1]
        out.append({"RMSE": rmse(t, p), "MAE": mae(t, p), "PSNR": psnr(t, p), "SAM": sam(t, p),
                    "SSIM": float(s[b])})
    return out


class Meter:
    """Mean over samples of each metric (like torchnet's AverageValueMeter)."""

    def __init__(self):
        self.sum, self.n = {}, 0

    def add(self, d: dict):
        for k, v in d.items():
            self.sum[k] = self.sum.get(k, 0.0) + v
        self.n += 1

    def value(self) -> dict:
        return {k: v / max(self.n, 1) for k, v in self.sum.items()}
