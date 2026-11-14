"""Terrain-weighted graph aggregation (sensor -> raster), a compact GraphSAGE-style model
that follows Section 2.2 of the paper:

    w_uv = exp(-d_uv / ell) * [ gamma + (1 - gamma) * tanh( max(s_uv, 0) / s0 ) ],   s_uv = (h_u - h_v) / d_uv
    a_uv = w_uv / sum_{u'} w_u'v
    h_v^(k) = LeakyReLU( W^(k) [ h_v^(k-1) || sum_u a_uv h_u^(k-1) ] )

Two encoder layers act on the sensor-sensor graph, one decoder layer aggregates from sensors into
query nodes (masked sensors during training, raster cells at inference).  Supervision exists only at
sensors, so the model is trained by node masking (25 % of training sensors hidden per step).

mode = 'tw'   : proposed weighting (gamma = 0.2)
mode = 'dist' : distance only (gamma = 1)   -> ablation (b)
mode = 'rev'  : upslope/downslope swapped   -> negative control (h)
"""
from __future__ import annotations
import copy
import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

import os
torch.set_num_threads(int(os.environ.get("TB_THREADS", "2")))


def knn_edges(src_xy, src_h, tgt_xy, tgt_h, k, exclude_self=False):
    tree = cKDTree(src_xy)
    kk = k + 1 if exclude_self else k
    d, idx = tree.query(tgt_xy, k=kk)
    if exclude_self:
        d, idx = d[:, 1:], idx[:, 1:]
    dd = np.maximum(d, 1.0)
    s = (src_h[idx] - tgt_h[:, None]) / dd
    return torch.tensor(idx, dtype=torch.long), torch.tensor(d, dtype=torch.float32), torch.tensor(s, dtype=torch.float32)


def edge_weight(d, s, mode, ell=333.0, s0=0.02, gamma=0.2):
    base = torch.exp(-d / ell)
    if mode == 'dist':
        return base
    if mode == 'rev':
        s = -s
    return base * (gamma + (1.0 - gamma) * torch.tanh(torch.clamp(s, min=0.0) / s0))


class Net(nn.Module):
    def __init__(self, nfeat=3, dim=64):
        super().__init__()
        act = nn.LeakyReLU(0.1)
        self.act = act
        self.inp = nn.Linear(2 + nfeat, dim)     # [value, observed-flag, terrain features]
        self.q_inp = nn.Linear(nfeat, dim)       # query nodes carry only terrain features
        self.enc = nn.ModuleList([nn.Linear(2 * dim, dim) for _ in range(2)])
        self.dec = nn.Linear(2 * dim, dim)
        self.head = nn.Sequential(nn.Linear(dim, dim), nn.LeakyReLU(0.1), nn.Linear(dim, 1))

    @staticmethod
    def _agg(h, idx, w, avail):
        ww = w * avail[idx]
        a = ww / (ww.sum(1, keepdim=True) + 1e-9)
        return (a.unsqueeze(-1) * h[idx]).sum(1)

    def encode(self, val, avail, feat, idx, w):
        h = self.act(self.inp(torch.cat([(val * avail).unsqueeze(-1), avail.unsqueeze(-1), feat], -1)))
        for lyr in self.enc:
            h = self.act(lyr(torch.cat([h, self._agg(h, idx, w, avail)], -1)))
        return h

    def decode(self, h_src, avail, feat_t, idx_t, w_t, val_src):
        g = self.act(self.q_inp(feat_t))
        z = self.act(self.dec(torch.cat([g, self._agg(h_src, idx_t, w_t, avail)], -1)))
        # skip connection: normalised-weight mean of the raw neighbour values (GraphSAGE mean aggregator on
        # the input feature) plus a learned correction
        base = self._agg(val_src.unsqueeze(-1), idx_t, w_t, avail).squeeze(-1)
        return base + self.head(z).squeeze(-1)


def _feat(elev, slope, twi, st):
    return torch.tensor(np.c_[(elev - st['e_mu']) / st['e_sd'], slope / 0.03, (twi - st['t_mu']) / st['t_sd']],
                        dtype=torch.float32)


class GraphInterpolator:
    def __init__(self, mode='tw', seed=0, epochs=200, steps_per_epoch=5, lr=1e-3, k=12, mask_frac=0.25,
                 ell=333.0, s0=0.02, gamma=0.2, dim=64):
        self.mode, self.seed, self.epochs, self.spe = mode, seed, epochs, steps_per_epoch
        self.lr, self.k, self.mask_frac = lr, k, mask_frac
        self.ell, self.s0, self.gamma, self.dim = ell, s0, gamma, dim

    def _w(self, d, s):
        return edge_weight(d, s, self.mode, self.ell, self.s0, self.gamma)

    def fit(self, tr, va):
        """tr / va: dicts with xy (metres), y, elev, slope, twi (numpy)."""
        torch.manual_seed(self.seed); rng = np.random.default_rng(self.seed)
        self.mu, self.sd = float(tr['y'].mean()), float(tr['y'].std() + 1e-9)
        self.st = dict(e_mu=tr['elev'].mean(), e_sd=tr['elev'].std() + 1e-9, t_mu=tr['twi'].mean(), t_sd=tr['twi'].std() + 1e-9)
        n = len(tr['y'])
        y = torch.tensor((tr['y'] - self.mu) / self.sd, dtype=torch.float32)
        f = _feat(tr['elev'], tr['slope'], tr['twi'], self.st)
        idx, d, s = knn_edges(tr['xy'], tr['elev'], tr['xy'], tr['elev'], self.k, exclude_self=True)
        w = self._w(d, s)
        # validation targets are decoded from all training sensors
        yv = torch.tensor((va['y'] - self.mu) / self.sd, dtype=torch.float32)
        fv = _feat(va['elev'], va['slope'], va['twi'], self.st)
        iv, dv, sv = knn_edges(tr['xy'], tr['elev'], va['xy'], va['elev'], self.k)
        wv = self._w(dv, sv)
        self.net = Net(dim=self.dim)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-5)
        total = self.epochs * self.spe
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
        best, best_state = 1e9, None
        for ep in range(self.epochs):
            for _ in range(self.spe):
                hide = torch.tensor(rng.random(n) < self.mask_frac)
                if hide.sum() == 0:
                    continue
                avail = (~hide).float()
                h = self.net.encode(y, avail, f, idx, w)
                pred = self.net.decode(h, avail, f[hide], idx[hide], w[hide], y * avail)
                loss = ((pred - y[hide]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if ep % 5 == 4 or ep == self.epochs - 1:
                with torch.no_grad():
                    av = torch.ones(n)
                    h = self.net.encode(y, av, f, idx, w)
                    vl = ((self.net.decode(h, av, fv, iv, wv, y) - yv) ** 2).mean().item()
                if vl < best:
                    best, best_state = vl, copy.deepcopy(self.net.state_dict())
        self.net.load_state_dict(best_state)
        self.best_val = best
        return self

    @torch.no_grad()
    def predict(self, obs, q, batch=20000):
        """obs: observed sensors (xy, y, elev, slope, twi); q: query cells (xy, elev, slope, twi)."""
        n = len(obs['y'])
        y = torch.tensor((obs['y'] - self.mu) / self.sd, dtype=torch.float32)
        f = _feat(obs['elev'], obs['slope'], obs['twi'], self.st)
        idx, d, s = knn_edges(obs['xy'], obs['elev'], obs['xy'], obs['elev'], self.k, exclude_self=True)
        w = self._w(d, s)
        av = torch.ones(n)
        h = self.net.encode(y, av, f, idx, w)
        fq = _feat(q['elev'], q['slope'], q['twi'], self.st)
        iq, dq, sq = knn_edges(obs['xy'], obs['elev'], q['xy'], q['elev'], self.k)
        wq = self._w(dq, sq)
        out = []
        for a in range(0, len(fq), batch):
            out.append(self.net.decode(h, av, fq[a:a + batch], iq[a:a + batch], wq[a:a + batch], y))
        return torch.cat(out).numpy() * self.sd + self.mu
