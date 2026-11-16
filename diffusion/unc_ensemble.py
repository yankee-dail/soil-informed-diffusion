"""The released UnCRtainTS 5-model ensemble (diagonal_1..5) as a stored base prediction.

For each cache, runs the five checkpoints on every served patch and writes the mean of their
predicted means as unc_pred_ens.npy (float16, the same rows as unc_pred.npy: the official-protocol
index on val/test, the cache index on train), for --base_pred / --base with --base_file
unc_pred_ens.npy. The ensemble mean is what the UnCRtainTS paper's ensemble reports as its estimate.
Also writes unc_pred_ens_spread.npy (N,) float32: the mean per-pixel std across the five models,
a per-patch disagreement score.

    python unc_ensemble.py ../patch_cache            # every cache that has unc_pred.npy
"""
from __future__ import annotations

import argparse, glob, os, sys, time

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from patch_cache import CachedDataset  # noqa: E402

CKPTS = [f"D:/data/uncrtaints_checkpoints/diagonal_{k}" for k in range(1, 6)]


def build(root, models, batch_size=4, check_rows=8):
    out = os.path.join(root, "unc_pred_ens.npy")
    if os.path.exists(out):
        print(f"{root}: done already")
        return
    import uncrtaints_adapter as U
    split = os.path.basename(root).split("_")[0]
    ds = CachedDataset(root, protocol="cache" if split == "train" else "official")
    ref = np.load(os.path.join(root, "unc_pred.npy"), mmap_mode="r")
    if len(ref) != len(ds):
        raise RuntimeError(f"{root}: unc_pred.npy has {len(ref)} rows, the cache serves {len(ds)}")
    tmp = out + ".part.npy"
    pred = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(ds), 13, ds.meta["H"], ds.meta["W"]))
    spread = np.zeros(len(ds), np.float32)
    k, t0, dev1 = 0, time.time(), []
    for batch in DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2):
        dates = U.batch_dates(batch)
        ps = np.stack([U.run(m, c, batch, dates) for m, c in models])      # (5, B, 13, H, W)
        b = ps.shape[1]
        pred[k:k + b] = ps.mean(0).astype(np.float16)
        spread[k:k + b] = ps.std(0).mean(axis=(1, 2, 3))
        if k < check_rows:  # model 1 must reproduce the stored unc_pred.npy (same rows, same inputs)
            dev1.append(float(np.abs(ps[0].astype(np.float16).astype(np.float32) - ref[k:k + b].astype(np.float32)).max()))
        k += b
        if k % 200 < b or k == len(ds):
            print(f"  {os.path.basename(root)}: {k}/{len(ds)}  {time.time() - t0:.0f}s", flush=True)
    pred.flush()
    del pred
    if max(dev1) > 2e-3:
        raise RuntimeError(f"{root}: model 1 differs from unc_pred.npy by {max(dev1):.4f}: rows out of order?")
    os.replace(tmp, out)
    np.save(os.path.join(root, "unc_pred_ens_spread.npy"), spread)
    print(f"  {os.path.basename(root)}: model 1 vs unc_pred.npy max |diff| {max(dev1):.5f}; "
          f"ensemble spread mean {spread.mean():.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="cache folders, or a folder of caches")
    ap.add_argument("--batch_size", type=int, default=4)
    a = ap.parse_args()
    roots = []
    for p in a.paths:
        roots += [p] if os.path.exists(os.path.join(p, "unc_pred.npy")) else sorted(
            d for d in glob.glob(os.path.join(p, "*")) if os.path.exists(os.path.join(d, "unc_pred.npy")))
    import uncrtaints_adapter as U
    models = [U.build(c) for c in CKPTS]
    for r in roots:
        print(f"== {r}", flush=True)
        build(r, models, a.batch_size)
