"""Small conditional UNet (epsilon-predictor) for the soil-informed diffusion cloud-removal
model. Conditioning = concatenation of: the T cloudy Sentinel-2 input frames, their per-frame
coverage broadcast as constant maps, optional SAR (S1) frames, and optional terrain covariates
(elevation / slope / TWI), all channel-concatenated with the noisy target x_t at every step.
Kept deliberately small (a few M params) so it trains on a single consumer GPU.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

S2_BANDS = 13


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class ResBlock(nn.Module):
    def __init__(self, ch_in, ch_out, temb_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, ch_in)
        self.conv1 = nn.Conv2d(ch_in, ch_out, 3, padding=1)
        self.temb = nn.Linear(temb_dim, ch_out)
        self.norm2 = nn.GroupNorm(8, ch_out)
        self.conv2 = nn.Conv2d(ch_out, ch_out, 3, padding=1)
        self.skip = nn.Conv2d(ch_in, ch_out, 1) if ch_in != ch_out else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb(F.silu(temb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class Down(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Up(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.op = nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class UNet(nn.Module):
    """cond_ch: number of conditioning channels concatenated to the noisy target.
    out_ch: number of predicted channels (= S2_BANDS)."""

    def __init__(self, cond_ch: int, out_ch: int = S2_BANDS, base: int = 48, mults=(1, 2, 3, 4)):
        super().__init__()
        temb_dim = base * 4
        self.temb_mlp = nn.Sequential(nn.Linear(base, temb_dim), nn.SiLU(), nn.Linear(temb_dim, temb_dim))
        self.base = base
        in_ch = out_ch + cond_ch
        self.in_conv = nn.Conv2d(in_ch, base, 3, padding=1)

        chs = [base * m for m in mults]
        self.downs = nn.ModuleList()
        self.down_samplers = nn.ModuleList()
        prev = base
        skip_chs = [base]
        for c in chs:
            self.downs.append(ResBlock(prev, c, temb_dim))
            self.down_samplers.append(Down(c))
            prev = c
            skip_chs.append(c)

        self.mid1 = ResBlock(prev, prev, temb_dim)
        self.mid2 = ResBlock(prev, prev, temb_dim)

        self.ups = nn.ModuleList()
        self.up_samplers = nn.ModuleList()
        for c in reversed(chs):
            self.up_samplers.append(Up(prev))
            self.ups.append(ResBlock(prev + c, c, temb_dim))
            prev = c

        self.final_res = ResBlock(prev + base, base, temb_dim)
        self.out_norm = nn.GroupNorm(8, base)
        self.out_conv = nn.Conv2d(base, out_ch, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x_t, cond, t):
        temb = self.temb_mlp(timestep_embedding(t, self.base))
        h = self.in_conv(torch.cat([x_t, cond], dim=1))
        skips = [h]
        for res, down in zip(self.downs, self.down_samplers):
            h = res(h, temb)
            skips.append(h)
            h = down(h)
        h = self.mid1(h, temb)
        h = self.mid2(h, temb)
        for res, up in zip(self.ups, self.up_samplers):
            h = up(h)
            skip = skips.pop()

            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            h = torch.cat([h, skip], dim=1)
            h = res(h, temb)
        skip = skips.pop()
        if h.shape[-2:] != skip.shape[-2:]:
            h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
        h = torch.cat([h, skip], dim=1)
        h = self.final_res(h, temb)
        return self.out_conv(F.silu(self.out_norm(h)))
