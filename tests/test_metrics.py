"""Cross-check metrics.py against a line-by-line torch transcription of the
reference `img_metrics` (UnCRtainTS) and against scikit-image for SSIM.
Run:  python -m pytest -q tests  (or python tests/test_metrics.py)
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import metrics as M

try:
    import torch
    import torch.nn.functional as F
    HAVE_TORCH = True
except Exception:  # pragma: no cover
    HAVE_TORCH = False


def _ref_img_metrics(target, pred):
    """Transcription of the reference implementation (torch)."""
    rmse = torch.sqrt(torch.mean(torch.square(target - pred)))
    psnr = 20 * torch.log10(1 / rmse)
    mae = torch.mean(torch.abs(target - pred))
    mat = target * pred
    mat = torch.sum(mat, 1)
    mat = torch.div(mat, torch.sqrt(torch.sum(target * target, 1)))
    mat = torch.div(mat, torch.sqrt(torch.sum(pred * pred, 1)))
    sam = torch.mean(torch.acos(torch.clamp(mat, -1, 1)) * torch.tensor(180) / torch.pi)

    # pytorch_ssim.ssim (window 11, sigma 1.5, size_average=True)
    ws, ch = 11, target.shape[1]
    g = torch.tensor([np.exp(-((x - ws // 2) ** 2) / (2 * 1.5 ** 2)) for x in range(ws)], dtype=target.dtype)
    g = (g / g.sum()).unsqueeze(1)
    win = (g @ g.t()).float().unsqueeze(0).unsqueeze(0).expand(ch, 1, ws, ws).contiguous().to(target.dtype)
    conv = lambda z: F.conv2d(z, win, padding=ws // 2, groups=ch)
    mu1, mu2 = conv(target), conv(pred)
    mu1_sq, mu2_sq, mu12 = mu1.pow(2), mu2.pow(2), mu1 * mu2
    s1 = conv(target * target) - mu1_sq
    s2 = conv(pred * pred) - mu2_sq
    s12 = conv(target * pred) - mu12
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = (((2 * mu12 + c1) * (2 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1 + s2 + c2))).mean()
    return dict(RMSE=rmse.item(), MAE=mae.item(), PSNR=psnr.item(), SAM=sam.item(), SSIM=ssim.item())


def _random_pair(seed, c=13, h=48, w=48):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.02, 0.6, size=(1, c, h, w))
    p = np.clip(t + rng.normal(0, 0.04, size=t.shape), 0.001, 1)
    return t, p


def test_against_reference_torch():
    if not HAVE_TORCH:
        print("torch missing: skipped")
        return
    for seed in range(5):
        t, p = _random_pair(seed)
        ours = M.img_metrics(t, p)
        ref = _ref_img_metrics(torch.tensor(t), torch.tensor(p))
        for k in ref:
            assert abs(ours[k] - ref[k]) < 1e-6 * max(1.0, abs(ref[k])), (k, ours[k], ref[k])


def test_ssim_vs_skimage_interior():
    from skimage.metrics import structural_similarity as sk
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 1, size=(1, 1, 200, 200))
    a = np.clip(np.cumsum(np.cumsum(a - 0.5, 2), 3) * 0 + a, 0, 1)
    b = np.clip(a + rng.normal(0, 0.05, a.shape), 0, 1)
    ours = M.ssim(a, b)
    theirs = sk(a[0, 0], b[0, 0], data_range=1.0, gaussian_weights=True, sigma=1.5,
                use_sample_covariance=False, win_size=11)
    # differ only by border handling (zero padding vs cropped interior)
    assert abs(ours - theirs) < 0.03, (ours, theirs)


def test_identity_and_ranges():
    t, _ = _random_pair(1)
    m = M.img_metrics(t, t)
    assert m["RMSE"] == 0 and m["MAE"] == 0 and abs(m["SSIM"] - 1) < 1e-6 and m["SAM"] < 1e-3


def test_meter_is_mean_over_samples():
    meter = M.Meter()
    meter.add({"RMSE": 0.1}); meter.add({"RMSE": 0.3})
    assert abs(meter.value()["RMSE"] - 0.2) < 1e-12


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
