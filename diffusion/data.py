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


def reference_index(batch):
    """(B,) index of the least cloudy input frame."""
    cov = torch.stack([torch.as_tensor(c, dtype=torch.float32) for c in batch["input"]["coverage"]], dim=1)
    return cov.argmin(dim=1)


def reference_frame(batch):
    """The least cloudy input frame, (B, 13, H, W), used as the basis in residual mode; or, when the
    batch carries a base prediction (inp["base"], e.g. UnCRtainTS), that prediction."""
    if "base" in batch["input"]:
        return torch.as_tensor(batch["input"]["base"], dtype=torch.float32)
    frames = torch.stack([torch.as_tensor(f, dtype=torch.float32) for f in batch["input"]["S2"]], dim=1)
    return frames[torch.arange(frames.shape[0]), reference_index(batch)]


def input_masks(batch):
    """(B, T, H, W) per-pixel cloud/shadow masks of the input frames (1 = cloudy), or None."""
    m = batch["input"].get("masks")
    if m is None or len(m) == 0:
        return None
    return torch.stack([torch.as_tensor(f, dtype=torch.float32) for f in m], dim=1).clamp(0, 1)


def dilate(mask, px):
    """Grow a (B, 1, H, W) binary mask by px pixels, so cloud edges and haze count as cloudy."""
    if not px:
        return mask
    return torch.nn.functional.max_pool2d(mask, 2 * px + 1, stride=1, padding=px)


def reference_mask(batch, px=0):
    """(B, 1, H, W) cloud mask of the least cloudy frame, dilated by px; all ones without masks
    (blending then returns the model output unchanged)."""
    m = input_masks(batch)
    if m is None:
        f = batch["input"]["S2"][0]
        B, _, H, W = torch.as_tensor(f).shape
        return torch.ones(B, 1, H, W)
    ref = m[torch.arange(m.shape[0]), reference_index(batch)][:, None]
    return dilate(ref, px)


def blend(pred, ref, mask):
    """Keep the reference frame where it is clear, the prediction under clouds."""
    return mask * pred + (1 - mask) * ref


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


MIX_EXTRA = 14          # conditioning channels the mixture adds: composite residual (13) + unfilled flag
MIX_HEADS = 3           # output channels beyond the 13 bands: logits for copy / composite / network


def mix_output(raw, cond):
    """Per-pixel mixture of three candidates for the standardised residual: the reference frame
    (residual 0), the temporal composite (read from cond) and the network's own estimate.
    raw (B, 13+3, H, W): the 13 bands, then one logit per candidate."""
    comp = cond[:, -(1 + 1 + 13):-2]
    w = torch.softmax(raw[:, 13:13 + MIX_HEADS].float(), dim=1)
    return w[:, 1:2] * comp + w[:, 2:3] * raw[:, :13].float()


def build_conditioning(batch, terrain_cache=None, stats=None, n_terrain_ch=3, residual=False,
                       cond_stats=None, masks=False, mask_dilate=0, mix=False):
    """stats: (2, 13) per-band mean/std of the target from band_stats(); without it the old
    [-1, 1] mapping is used, which only works for data that actually fills [0, 1] (the mock dataset).
    cond_stats: reflectance stats for the input frames. In residual mode stats describe residuals
    (mean ~0, small std), which would blow the input frames up; None reuses stats, as older
    checkpoints were trained that way.
    masks: append the T per-pixel input cloud masks and, last, the dilated mask of the least cloudy
    frame, which marks the pixels that blending takes from the model (see cond_blend_mask)."""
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
    if "terrain" in inp:
        # patch cache: already standardised per full patch, cropped with the rest, validity flag last
        terr = torch.as_tensor(inp["terrain"], dtype=torch.float32)
    elif terrain_cache is not None and "coord" in inp and "S2 path" in inp and TerrainCache is not None:
        paths0 = inp["S2 path"][0]
        for b in range(B):
            try:
                p = paths0[b]
                key = _patch_key(p)
                arr = terrain_cache.get(key)
                if arr is not None:
                    terr[b, :n_terrain_ch] = terrain_channels(arr, H, W)
                    terr[b, n_terrain_ch] = 1.0
            except Exception as exc:
                _terrain_misses.append(str(exc))
                if len(_terrain_misses) == 1:
                    print(f"[data] terrain lookup failed ({exc}); those channels stay zero with "
                          f"the validity flag off", file=sys.stderr)


    in_stats = cond_stats if cond_stats is not None else stats
    S2 = normalise(S2, in_stats) if in_stats is not None else scale_to_pm1(S2)
    S1 = scale_to_pm1(S1)
    parts = [S2, cov, S1, terr]
    if "base" in inp:
        parts += [normalise(torch.as_tensor(inp["base"], dtype=torch.float32), in_stats)]
    if "masks_s2c" in inp:
        # our own s2cloudless masks of the inputs (patch cache with s2c=True): an all-clear frame is
        # the official target, so the model needs them to know when to leave a frame as it is
        parts += [torch.stack([torch.as_tensor(f, dtype=torch.float32) for f in inp["masks_s2c"]], dim=1)]
    if masks:
        m = input_masks(batch)
        if m is None:
            raise RuntimeError("masks=True but the batch has no input masks (rebuild the patch cache)")
        parts += [m]
        if mix:
            if not residual or stats is None:
                raise RuntimeError("mix needs the residual target and band statistics")
            from composite import composite
            comp, left = composite(batch, max(mask_dilate, 0))
            parts += [normalise(comp - reference_frame(batch), stats), left]
        parts += [reference_mask(batch, mask_dilate)]
    cond = torch.cat(parts, dim=1)
    target = _stack_frames(batch["target"]["S2"])
    if residual:
        target = target - reference_frame(batch)
    x0 = normalise(target, stats) if stats is not None else scale_to_pm1(target)
    return x0, cond


def terrain_channels(arr, H, W):
    """One patch's cached covariates (3, h, w) -> (3, H, W), standardised per patch."""
    a = torch.as_tensor(arr, dtype=torch.float32)
    if a.shape[-2:] != (H, W):
        a = torch.nn.functional.interpolate(a[None], size=(H, W), mode="bilinear", align_corners=False)[0]
    return (a - a.mean(dim=(-2, -1), keepdim=True)) / (a.std(dim=(-2, -1), keepdim=True) + 1e-3)


def random_crop(x0, cond, size):
    H, W = x0.shape[-2:]
    if not size or (H <= size and W <= size):
        return x0, cond
    i = int(torch.randint(0, max(H - size, 0) + 1, (1,)))
    j = int(torch.randint(0, max(W - size, 0) + 1, (1,)))
    return x0[..., i:i + size, j:j + size], cond[..., i:i + size, j:j + size]


def augment(x0, cond):
    if torch.rand(1).item() < 0.5:
        x0, cond = torch.flip(x0, [-1]), torch.flip(cond, [-1])
    if torch.rand(1).item() < 0.5:
        x0, cond = torch.flip(x0, [-2]), torch.flip(cond, [-2])
    k = int(torch.randint(0, 4, (1,)))
    if k:
        x0, cond = torch.rot90(x0, k, (-2, -1)), torch.rot90(cond, k, (-2, -1))
    return x0.contiguous(), cond.contiguous()


SHIFT_HEADS = 13        # output channels of the global-correction head: one offset per band


def shift_output(raw, cond):
    """Global radiometric correction (low-cloud fix). raw (B, 13+13, H, W): the 13-band estimate
    used under the clouds, then a head whose spatial mean is one offset per band for the whole
    patch. Returns the standardised residual of the full output: the estimate under the blend mask,
    the reference frame shifted by the offset elsewhere. The clear pixels, which plain blending
    copies unchanged, are corrected too."""
    mask = cond_blend_mask(cond)
    off = raw[:, 13:13 + SHIFT_HEADS].float().mean(dim=(2, 3), keepdim=True)
    return mask * raw[:, :13].float() + (1 - mask) * off


def fake_cloud_flags(batch, p=0.5, max_cover=0.2):
    """Training augmentation against cloud-mask false positives: with probability p per sample, mark
    random smooth blobs of the least cloudy frame as cloudy (up to max_cover of the patch). The target
    there is not cloud, so the model learns that a flag over a pixel that looks clear means: keep it.
    Edits batch["input"]["masks"] in place; coverage, and so the choice of reference frame, is kept."""
    masks = batch["input"].get("masks")
    if not p or masks is None or len(masks) == 0:
        return batch
    m = torch.stack([torch.as_tensor(f, dtype=torch.float32) for f in masks], dim=1)   # (B, T, H, W)
    B, T, H, W = m.shape
    pick = torch.rand(B) < p
    if not pick.any():
        return batch
    r = reference_index(batch)
    noise = torch.nn.functional.interpolate(torch.rand(B, 1, 8, 8), size=(H, W), mode="bilinear",
                                            align_corners=False)[:, 0]
    cover = torch.rand(B) * max_cover
    thr = torch.quantile(noise.reshape(B, -1), (1 - cover).clamp(0, 1), dim=1).diagonal()
    blob = (noise > thr[:, None, None]).float() * pick[:, None, None].float()
    ar = torch.arange(B)
    m[ar, r] = torch.maximum(m[ar, r], blob)
    batch["input"]["masks"] = [m[:, t] for t in range(T)]
    return batch


def grad_loss(out, x0, mask, stats):
    """L1 between spatial gradients of the blended output and of the target, on the cloudy area:
    counters the smoothing an L1 regression produces under clouds (lower SSIM). In standardised
    residual units; outside the mask the blended residual is the reference frame's (0 reflectance)."""
    z0 = (-stats[0] / stats[1]).to(out.device)[None, :, None, None]
    b = mask * out.float() + (1 - mask) * z0
    # only pixel pairs that are both under the mask: across the mask edge the blended output is the
    # reference frame by construction, so no prediction could match the target's gradient there
    wx = mask[..., :, 1:] * mask[..., :, :-1]
    wy = mask[..., 1:, :] * mask[..., :-1, :]
    dx = ((b[..., :, 1:] - b[..., :, :-1]) - (x0[..., :, 1:] - x0[..., :, :-1])).abs() * wx
    dy = ((b[..., 1:, :] - b[..., :-1, :]) - (x0[..., 1:, :] - x0[..., :-1, :])).abs() * wy
    return dx.mean() + dy.mean()


BASE_CH = slice(52, 65)  # the base prediction in cond (T = 3): after S2 (39), coverage (3), S1 (6), terrain (4)


def ssim_loss(full, x0, cond, stats, cond_stats, size=11, sigma=1.5):
    """1 - SSIM (as metrics.py: 11 x 11 Gaussian window, zero padding, data range 1) between the full
    output and the target, both in reflectance: residual (standardised by stats) + the base, which
    cond carries standardised by cond_stats. Needs T = 3 inputs and a base (--base 1)."""
    base = denormalise(cond[:, BASE_CH].float(), cond_stats, clamp=False)
    p = (denormalise(full.float(), stats, clamp=False) + base).clamp(0, 1)
    y = (denormalise(x0.float(), stats, clamp=False) + base).clamp(0, 1)
    ax = torch.arange(size, dtype=torch.float32, device=p.device) - size // 2
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2))
    g = (g / g.sum()).view(1, 1, 1, -1).repeat(p.shape[1], 1, 1, 1)
    f = lambda z: torch.nn.functional.conv2d(
        torch.nn.functional.conv2d(z, g, padding=(0, size // 2), groups=z.shape[1]),
        g.transpose(2, 3), padding=(size // 2, 0), groups=z.shape[1])
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m1, m2 = f(y), f(p)
    s1, s2, s12 = f(y * y) - m1 * m1, f(p * p) - m2 * m2, f(y * p) - m1 * m2
    smap = ((2 * m1 * m2 + c1) * (2 * s12 + c2)) / ((m1 * m1 + m2 * m2 + c1) * (s1 + s2 + c2))
    return 1 - smap.mean()


class Prepare:
    """DataLoader collate_fn: samples -> (x0, cond), so conditioning, crops and augmentation run in
    the loader workers instead of the training process."""

    def __init__(self, stats, cond_stats=None, residual=False, terrain_cache=None, crop=0, augment=True,
                 masks=False, mask_dilate=0, mix=False, mask_noise=0.0):
        self.stats, self.cond_stats, self.residual = stats, cond_stats, residual
        self.terrain_cache, self.crop, self.augment = terrain_cache, crop, augment
        self.masks, self.mask_dilate, self.mix = masks, mask_dilate, mix
        self.mask_noise = mask_noise

    def __call__(self, samples):
        batch = torch.utils.data.default_collate(samples)
        if self.masks and self.mask_noise:
            batch = fake_cloud_flags(batch, self.mask_noise)
        x0, cond = build_conditioning(batch, self.terrain_cache, self.stats, residual=self.residual,
                                      cond_stats=self.cond_stats, masks=self.masks,
                                      mask_dilate=self.mask_dilate, mix=self.mix)
        x0, cond = random_crop(x0, cond, self.crop)
        if self.augment:
            x0, cond = augment(x0, cond)
        return x0, cond


def cond_channels(T=3, masks=False, mix=False, base=False, s2c=False):
    """S2 frames + coverage maps + SAR frames + (3 terrain covariates + 1 validity flag)
    [+ base prediction] [+ T s2cloudless masks] [+ T input cloud masks + the blend mask]."""
    return (T * S2_BANDS + T + T * 2 + 4 + (S2_BANDS if base else 0) + (T if s2c else 0) + ((T + 1) if masks else 0)
            + (MIX_EXTRA if (masks and mix) else 0))


def copy_clear(pred, batch, thr=0.0):
    """Copy rule: where an input frame is clear (our own s2cloudless coverage when the batch has it,
    else the official precomputed s2cloudless coverage, else our cloud_cloudshadow coverage) at most
    thr, return that frame (the earliest of ties) instead of pred. pred: numpy (B, 13, H, W)."""
    import numpy as np
    key = next(k for k in ("coverage_s2c", "coverage_baseline", "coverage") if k in batch["input"])
    cov = torch.stack([torch.as_tensor(c, dtype=torch.float32) for c in batch["input"][key]], 1)
    best = cov.argmin(1)
    frames = torch.stack([torch.as_tensor(f, dtype=torch.float32) for f in batch["input"]["S2"]], 1)
    out = np.array(pred, copy=True)
    for b in range(out.shape[0]):
        if float(cov[b, best[b]]) <= thr:
            out[b] = frames[b, best[b]].numpy()
    return out


def cond_blend_mask(cond):
    """The blend mask, the last conditioning channel when built with masks=True; it follows the
    crops and flips applied to cond."""
    return cond[:, -1:]
