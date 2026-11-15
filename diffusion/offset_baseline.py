"""Offset-only baseline: the ensemble prediction plus the mean training residual per band (the mu
of the head, no network), with the copy rule. Also an oracle that shifts each band of each patch
by its true mean residual (it uses the target: an upper bound for a per-patch offset, not a method).
Writes results_diffusion/final/offset_baseline.json. Run from diffusion/ after final_runs.sh.

    python offset_baseline.py
"""
from __future__ import annotations

import json, os, sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "sen12mscrts")]
from patch_cache import find_cache, CachedDataset  # noqa: E402

RES = os.path.join(HERE, "..", "results_diffusion", "final")
REGIONS = ["america", "africa", "asiaEast", "asiaWest", "europa"]


def load(name):
    return dict(np.load(os.path.join(RES, name + ".per_patch.npz")))


if __name__ == "__main__":
    ens, ens_copy = load("ens"), load("ens_copy")
    mu = torch.load(os.path.join(HERE, "band_stats_uncs_3reg.pt"), weights_only=True).numpy()[0][:, None, None]
    rows, check = [], []
    for reg in REGIONS:
        ds = CachedDataset(find_cache("../patch_cache", "test", reg), protocol="official", base="unc_pred_ens.npy", s2c=True)
        for i in range(len(ds)):
            s = ds[i]
            y = np.asarray(s["target"]["S2"][0], dtype=np.float32)
            b = np.asarray(s["input"]["base"], dtype=np.float32)
            rmse = lambda a: float(np.sqrt(np.mean((a - y) ** 2)))
            rows.append((rmse(np.clip(b + mu, 0, 1)), rmse(np.clip(b + (y - b).mean(axis=(1, 2), keepdims=True), 0, 1))))
            check.append(rmse(b))
        print(reg, len(ds), flush=True)
    r = np.array(rows)
    assert np.abs(np.array(check) - ens["RMSE"]).max() < 1e-6, "patch order differs from ens.per_patch.npz"
    copied = np.abs(ens_copy["RMSE"] - ens["RMSE"]) > 1e-7          # patches the copy rule replaced
    absent = ~ens_copy["identical"]                                  # target is not an input
    hard = absent & ~ens_copy["clear_input"]                         # no clear input: group (c)
    out = {}
    for j, name in enumerate(["ensemble + mu", "ensemble + oracle per-patch band offset"]):
        for copy in (False, True):
            x = np.where(copied, ens_copy["RMSE"], r[:, j]) if copy else r[:, j]
            out[name + (" + copy rule" if copy else "")] = {
                "all": round(float(x.mean()), 4), "target_absent": round(float(x[absent].mean()), 4),
                "no_clear_input": round(float(x[hard].mean()), 4)}
    json.dump(out, open(os.path.join(RES, "offset_baseline.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
