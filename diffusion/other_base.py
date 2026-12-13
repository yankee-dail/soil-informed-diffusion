"""Predictions of another released checkpoint as a stored base, to test the head on a base model it
was not trained on.

For each cache, runs one checkpoint folder (conf.json + model.pth.tar, e.g. utae or multitemporalL2)
on every served patch and writes unc_pred_<name>.npy (float16, the same rows as unc_pred.npy), for
eval with --base_pred 1 --base_file unc_pred_<name>.npy.

    python other_base.py D:/data/uncrtaints_checkpoints/utae ../patch_cache/test_*
"""
from __future__ import annotations

import argparse, glob, os, sys, time

import numpy as np
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from patch_cache import CachedDataset  # noqa: E402


def build(root, model, config, name, batch_size=4):
    out = os.path.join(root, f"unc_pred_{name}.npy")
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
    k, t0, dev = 0, time.time(), []
    for batch in DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2):
        p = U.run(model, config, batch)
        b = p.shape[0]
        pred[k:k + b] = p.astype(np.float16)
        dev.append(float(np.abs(p - ref[k:k + b].astype(np.float32)).mean()))
        k += b
        if k % 200 < b or k == len(ds):
            print(f"  {os.path.basename(root)}: {k}/{len(ds)}  {time.time() - t0:.0f}s", flush=True)
    pred.flush()
    del pred
    os.replace(tmp, out)
    print(f"  {os.path.basename(root)}: mean |{name} - model 1| {np.mean(dev):.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="checkpoint folder with conf.json and model.pth.tar")
    ap.add_argument("paths", nargs="+", help="cache folders")
    ap.add_argument("--name", default=None, help="suffix of the output file (default: checkpoint folder name)")
    ap.add_argument("--batch_size", type=int, default=4)
    a = ap.parse_args()
    import uncrtaints_adapter as U
    model, config = U.build(a.ckpt)
    name = a.name or os.path.basename(os.path.normpath(a.ckpt))
    for r in a.paths:
        if os.path.exists(os.path.join(r, "unc_pred.npy")):
            print(f"== {r}", flush=True)
            build(r, model, config, name, a.batch_size)
