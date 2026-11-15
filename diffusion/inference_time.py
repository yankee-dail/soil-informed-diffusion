"""Inference time per 256 px patch of the three parts of the method: the five frozen UnCRtainTS
models, the correction head, and the s2cloudless masks of the three input dates (CPU).

    PYTHONPATH=. DIFF_CKPT=runs/uncs_terrain_america-africa-asiaEast_seed1/best.pt \
    DIFF_TERRAIN=terrain_cache python inference_time.py            # run from diffusion/
"""
from __future__ import annotations

import os, sys, time

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "sen12mscrts")]
os.environ.setdefault("DIFF_COPY_CLEAR", "-1")          # time the head itself, not the copy rule
from patch_cache import find_cache, CachedDataset  # noqa: E402
import uncrtaints_adapter as U  # noqa: E402
import my_adapter  # noqa: E402
import s2cloudless_cache as S  # noqa: E402
from unc_ensemble import CKPTS  # noqa: E402


def timed(fn, batches, warm=2):
    ts = []
    for k, b in enumerate(batches):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(b)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if k >= warm:
            ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


if __name__ == "__main__":
    bs, n = 4, 12
    ds = CachedDataset(find_cache("../patch_cache", "test", "europa"), protocol="official",
                       base="unc_pred_ens.npy", s2c=True)
    it = iter(DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0))
    batches = [next(it) for _ in range(n)]
    models = [U.build(c) for c in CKPTS]
    dates = [U.batch_dates(b) for b in batches]
    idx = {id(b): k for k, b in enumerate(batches)}
    one = timed(lambda b: U.run(models[0][0], models[0][1], b, dates[idx[id(b)]]), batches)
    five = timed(lambda b: [U.run(m, c, b, dates[idx[id(b)]]) for m, c in models], batches)
    del models
    torch.cuda.empty_cache()
    head = timed(lambda b: my_adapter.predict(b), batches)
    s2c = timed(lambda b: [S._masks(np.stack([np.asarray(f[i]) for f in b["input"]["S2"]])) for i in range(bs)], batches)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"device: {gpu}; batch {bs}; median over {n - 2} batches; seconds per patch")
    for name, t in [("UnCRtainTS, one model", one), ("UnCRtainTS, five models", five),
                    ("correction head", head), ("s2cloudless masks, 3 dates (CPU)", s2c)]:
        print(f"  {name:34s} {t / bs:.3f}")
