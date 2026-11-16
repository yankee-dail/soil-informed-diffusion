"""Model output -> reflectance, shared by evaluation (my_adapter) and validation (train)."""
from __future__ import annotations

import torch

from data import blend, denormalise, mix_output, reference_frame, shift_output, unscale


@torch.no_grad()
def predict_x0(net, diffusion, cond, out_ch=13, objective="diffusion", pred="eps", n_steps=50,
               samples=1, seed=None, mix=False, shift=False):
    """Standardised x0 estimate (B, out_ch, H, W); diffusion estimates are averaged over samples."""
    shape = (cond.shape[0], out_ch, cond.shape[2], cond.shape[3])
    use_amp = cond.device.type == "cuda"
    if objective == "regression":
        t = torch.zeros(shape[0], dtype=torch.long, device=cond.device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            raw = net(torch.zeros(shape, device=cond.device), cond, t).float()
        if shift:
            return shift_output(raw, cond)
        return mix_output(raw, cond) if mix else raw
    acc = None
    for k in range(samples):
        if seed is not None:
            torch.manual_seed(seed + k)
        with torch.amp.autocast("cuda", enabled=use_amp):
            x0 = diffusion.ddim_sample(net, cond, shape, n_steps=n_steps, pred=pred).float()
        acc = x0 if acc is None else acc + x0
    return acc / samples


def to_reflectance(x0, batch, stats, residual, mask=None):
    """Standardised model output -> reflectance in [0, 1]. mask (B, 1, H, W), 1 = cloudy: keep the
    least cloudy frame elsewhere (clear-pixel blending)."""
    if stats is None:
        out = unscale(x0)
    elif residual:
        out = (denormalise(x0, stats, clamp=False) + reference_frame(batch).to(x0.device)).clamp(0, 1)
    else:
        out = denormalise(x0, stats)
    if mask is not None:
        out = blend(out, reference_frame(batch).to(x0.device).clamp(0, 1), mask.to(x0.device))
    return out
