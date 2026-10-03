"""Epsilon-prediction Gaussian diffusion with a cosine schedule and DDIM sampling."""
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

    def training_loss(self, net, x0, cond, t=None, weighting="uniform", gamma=5.0):
        """Epsilon MSE over x0 (B, C, H, W) and its conditioning.

        weighting='min_snr' applies min(SNR, gamma)/SNR per sample, which moves weight onto
        the low-noise steps where fine detail is decided and where a uniformly weighted model
        stays worst.
        """
        b = x0.shape[0]
        if t is None:
            t = torch.randint(0, self.T, (b,), device=x0.device)
        x_t, noise = self.q_sample(x0, t)
        pred = net(x_t, cond, t)
        if weighting == "uniform":
            return F.mse_loss(pred, noise)
        if weighting != "min_snr":
            raise ValueError(f"unknown weighting {weighting!r}")
        snr = self.snr(t)
        w = (torch.clamp(snr, max=gamma) / snr)[:, None, None, None]
        return (w * (pred - noise) ** 2).mean()

    @torch.no_grad()
    def ddim_sample(self, net, cond, shape, n_steps: int = 50, eta: float = 0.0, x0_clip: float = 6.0):
        """DDIM sampling. x0_clip is in units of the standardised target, which reaches about 5 sigma."""
        device = cond.device
        b = shape[0]
        step_idx = torch.linspace(self.T - 1, 0, n_steps, dtype=torch.long, device=device)
        x = torch.randn(shape, device=device)
        for i, t in enumerate(step_idx):
            t_batch = t.expand(b)
            eps = net(x, cond, t_batch)
            ac = self.alphas_cumprod[t]
            ac_prev = self.alphas_cumprod[step_idx[i + 1]] if i + 1 < n_steps else torch.tensor(1.0, device=device)
            x0_pred = (x - torch.sqrt(1 - ac) * eps) / torch.sqrt(ac)
            x0_pred = x0_pred.clamp(-x0_clip, x0_clip)
            sigma = eta * torch.sqrt((1 - ac_prev) / (1 - ac)) * torch.sqrt(1 - ac / ac_prev)
            dir_xt = torch.sqrt((1 - ac_prev - sigma ** 2).clamp(min=0)) * eps
            noise = sigma * torch.randn_like(x) if eta > 0 else 0.0
            x = torch.sqrt(ac_prev) * x0_pred + dir_xt + noise
        return x
