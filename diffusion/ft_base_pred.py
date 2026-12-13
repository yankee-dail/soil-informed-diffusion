"""Predictions of a fine-tuned UnCRtainTS model 1 (finetune_unc.py) on the train and val caches, as a
stored base for training the head on it: writes unc_pred_ft<seed>.npy (float16) with the same rows as
unc_pred.npy (the cache index on train, the official-protocol index on val), as unc_ensemble.py does.
The released model 1 is run on the first rows to check that the rows and inputs match unc_pred.npy.

    python ft_base_pred.py runs/ft_unc_s0/best.pt ft0 ../patch_cache/train_* ../patch_cache/val_*
"""
from __future__ import annotations

import os, sys, time

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from patch_cache import CachedDataset  # noqa: E402

RELEASED = "D:/data/uncrtaints_checkpoints/diagonal_1"


@torch.no_grad()
def build(root, ref_model, ft_model, name, batch_size=4, check_rows=8):
    import uncrtaints_adapter as U
    out = os.path.join(root, f"unc_pred_{name}.npy")
    if os.path.exists(out):
        print(f"{root}: done already")
        return
    split = os.path.basename(root).split("_")[0]
    ds = CachedDataset(root, protocol="cache" if split == "train" else "official")
    ref = np.load(os.path.join(root, "unc_pred.npy"), mmap_mode="r")
    if len(ref) != len(ds):
        raise RuntimeError(f"{root}: unc_pred.npy has {len(ref)} rows, the cache serves {len(ds)}")
    tmp = out + ".part.npy"
    pred = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(ds), 13, ds.meta["H"], ds.meta["W"]))
    k, t0, dev1 = 0, time.time(), []
    for batch in DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2):
        dates = U.batch_dates(batch)
        p = U.run(*ft_model, batch, dates)
        b = len(p)
        pred[k:k + b] = p.astype(np.float16)
        if k < check_rows:
            r = U.run(*ref_model, batch, dates).astype(np.float16).astype(np.float32)
            dev1.append(float(np.abs(r - ref[k:k + b].astype(np.float32)).max()))
        k += b
        if k % 400 < b or k == len(ds):
            print(f"  {os.path.basename(root)}: {k}/{len(ds)}  {time.time() - t0:.0f}s", flush=True)
    pred.flush()
    del pred
    if max(dev1) > 2e-3:
        raise RuntimeError(f"{root}: released model 1 differs from unc_pred.npy by {max(dev1):.4f}: rows out of order?")
    os.replace(tmp, out)
    print(f"  {os.path.basename(root)}: released model 1 vs unc_pred.npy max |diff| {max(dev1):.5f}", flush=True)


if __name__ == "__main__":
    ck, name, roots = sys.argv[1], sys.argv[2], sys.argv[3:]
    import uncrtaints_adapter as U
    ref_model = U.build(RELEASED)
    m, cfg = U.build(RELEASED)
    m.netG.load_state_dict(torch.load(ck, map_location=cfg.device, weights_only=True))
    m.netG.eval()
    for r in roots:
        print(f"== {r}", flush=True)
        build(r.rstrip("/\\"), ref_model, (m, cfg), name)
