"""Gaussian diffusion (epsilon- or v-prediction) with a cosine schedule and DDIM sampling."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def cosine_betas(T: int, s: float = 0.008) -> torch.Tensor:
    steps = T + 1
    t = torch.linspace(0, T, steps) / T
    alphas_cumprod = torch.cos((t + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return betas.clamp(max=0.999)


class GaussianDiffusion:
    def __init__(self, T: int = 1000, device="cpu"):
        self.T = T
        betas = cosine_betas(T).to(device)
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.sqrt_ac = torch.sqrt(self.alphas_cumprod)
        self.sqrt_1m_ac = torch.sqrt(1.0 - self.alphas_cumprod)
        self.betas = betas
        self.alphas = alphas
        self.device = device

    def to(self, device):
        for k in ("alphas_cumprod", "sqrt_ac", "sqrt_1m_ac", "betas", "alphas"):
            setattr(self, k, getattr(self, k).to(device))
        self.device = device
        return self

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        sa = self.sqrt_ac[t][:, None, None, None]
        sb = self.sqrt_1m_ac[t][:, None, None, None]
        return sa * x0 + sb * noise, noise

    def snr(self, t):
        ac = self.alphas_cumprod[t]
        return ac / (1.0 - ac)

    def target(self, x0, noise, t, pred):
        """What the network is trained to output: the noise ('eps') or the velocity ('v')."""
        if pred == "eps":
            return noise
        if pred != "v":
            raise ValueError(f"unknown prediction {pred!r}")
        return self.sqrt_ac[t][:, None, None, None] * noise - self.sqrt_1m_ac[t][:, None, None, None] * x0

    def split(self, x_t, out, t, pred):
        """Network output at x_t -> (x0, eps). t is a scalar or (B,) step index."""
        sa, sb = self.sqrt_ac[t], self.sqrt_1m_ac[t]
        if sa.dim():
            sa, sb = sa[:, None, None, None], sb[:, None, None, None]
        if pred == "v":
            return sa * x_t - sb * out, sb * x_t + sa * out
        return (x_t - sb * out) / sa, out

    def training_loss(self, net, x0, cond, t=None, weighting="uniform", gamma=5.0, pred="eps"):
        b = x0.shape[0]
        if t is None:
            t = torch.randint(0, self.T, (b,), device=x0.device)
        x_t, noise = self.q_sample(x0, t)
        out = net(x_t, cond, t)
        target = self.target(x0, noise, t, pred)
        if weighting == "uniform":
            return F.mse_loss(out, target)
        if weighting != "min_snr":
            raise ValueError(f"unknown weighting {weighting!r}")
        # min(SNR, gamma) in x0 terms, expressed for the chosen target (Hang et al. 2023)
        snr = self.snr(t)
        w = torch.clamp(snr, max=gamma) / (snr if pred == "eps" else snr + 1.0)
        return (w[:, None, None, None] * (out - target) ** 2).mean()

    def default_start(self, pred, min_ac=1e-3):
        """First sampling step. With eps-prediction, x0 = (x - sqrt(1-ac) eps) / sqrt(ac) divides
        by ~5e-5 at t = T-1 under this schedule, so sampling starts at the last step where ac is
        still usable. v-prediction recovers x0 stably everywhere and can start at T-1."""
        if pred == "v":
            return self.T - 1
        return int((self.alphas_cumprod >= min_ac).nonzero().max())

    @torch.no_grad()
    def ddim_sample(self, net, cond, shape, n_steps: int = 50, eta: float = 0.0, x0_clip: float = 6.0,
                    pred: str = "eps", t_start=None):
        device = cond.device
        b = shape[0]
        t_start = self.default_start(pred) if t_start is None else t_start
        step_idx = torch.linspace(t_start, 0, n_steps, device=device).round().long()
        x = torch.randn(shape, device=device)
        for i, t in enumerate(step_idx):
            out = net(x, cond, t.expand(b)).float()
            ac = self.alphas_cumprod[t]
            ac_prev = self.alphas_cumprod[step_idx[i + 1]] if i + 1 < n_steps else torch.tensor(1.0, device=device)
            x0_pred, eps = self.split(x, out, t, pred)
            if x0_clip is not None and x0_clip > 0:
                x0_pred = x0_pred.clamp(-x0_clip, x0_clip)
                eps = (x - torch.sqrt(ac) * x0_pred) / torch.sqrt(1.0 - ac)

            sigma = eta * torch.sqrt((1 - ac_prev) / (1 - ac)) * torch.sqrt(1 - ac / ac_prev)
            dir_xt = torch.sqrt((1 - ac_prev - sigma ** 2).clamp(min=0)) * eps
            noise = sigma * torch.randn_like(x) if eta > 0 else 0.0
            x = torch.sqrt(ac_prev) * x0_pred + dir_xt + noise
        return x
