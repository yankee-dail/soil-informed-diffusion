"""How much of a released UnCRtainTS model's remaining error could a correction on top of it remove?

Runs the model (uncrtaints_adapter) on test caches under the official protocol and scores, per patch:
  unc            the model as released (RMSE; unclipped, as the published evaluation)
  unc_clip       the same, clipped to [0, 1]
  shift          + the ideal per-band offset of the whole patch (fitted on the target): ceiling of a
                 global radiometric correction, as our shift head does
  affine         + the ideal per-band gain and offset
  copy_or_unc    the better of copying the least cloudy input and the model, per patch: ceiling of a
                 rule that copies when the input is the target
  copy_or_shift  the same with the shift-corrected model
  least_cloudy   the official baseline
plus the coverage of the least cloudy input (official s2cloudless, and our own mask) and whether the
target is one of the inputs. Writes <out>.csv and a summary <out>.txt; predictions optionally to
<out>_pred.npy (float16) for later use.

    python unc_headroom.py --regions america,africa,asiaEast --ckpt D:/data/uncrtaints_checkpoints/diagonal_1
"""
from __future__ import annotations

import argparse, csv, glob, os, sys

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from patch_cache import CachedDataset  # noqa: E402
from data import reference_mask  # noqa: E402

IDENTICAL = 1e-4


def rmse(a, b):
    return ((a - b) ** 2).mean(dim=(1, 2, 3)).sqrt()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", default="america,africa,asiaEast")
    ap.add_argument("--split", default="test")
    ap.add_argument("--ckpt", default="D:/data/uncrtaints_checkpoints/diagonal_1")
    ap.add_argument("--cache_dir", default=os.path.join(HERE, "..", "patch_cache"))
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--save_pred", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results_diffusion", "official", "unc_headroom"))
    a = ap.parse_args()
    os.environ["UNC_CKPT"] = a.ckpt
    import uncrtaints_adapter as U

    rows = []
    for region in a.regions.split(","):
        root = glob.glob(os.path.join(a.cache_dir, f"{a.split}_{region}_t3_*"))[0]
        # the train caches have no official targets (and need none: only the predictions are kept)
        ds = CachedDataset(root, protocol="cache" if a.split == "train" else "official")
        pred_file = None
        if a.save_pred:
            pred_file = np.lib.format.open_memmap(f"{a.out}_{region}_pred.npy", mode="w+", dtype=np.float16,
                                                  shape=(len(ds), 13, ds.meta["H"], ds.meta["W"]))
        k = 0
        for batch in DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=0):
            pred = torch.as_tensor(U.predict(batch)).cuda()
            if pred_file is not None:
                pred_file[k:k + pred.shape[0]] = pred.cpu().numpy().astype(np.float16)
            tgt = torch.as_tensor(batch["target"]["S2"][0], dtype=torch.float32).cuda()
            frames = torch.stack([torch.as_tensor(f, dtype=torch.float32) for f in batch["input"]["S2"]], 1).cuda()
            cb = torch.stack([torch.as_tensor(c) for c in batch["input"].get("coverage_baseline", batch["input"]["coverage"])], 1).float()
            co = torch.stack([torch.as_tensor(c) for c in batch["input"]["coverage"]], 1).float()
            ar = torch.arange(frames.shape[0])
            lc = frames[ar, cb.argmin(1)]
            mp, mt = pred.mean(dim=(2, 3), keepdim=True), tgt.mean(dim=(2, 3), keepdim=True)
            shift = pred - mp + mt
            cv = ((pred - mp) * (tgt - mt)).mean(dim=(2, 3), keepdim=True)
            var = ((pred - mp) ** 2).mean(dim=(2, 3), keepdim=True)
            aff = (pred - mp) * (cv / var.clamp(min=1e-10)) + mt
            r = {"unc": rmse(pred, tgt), "unc_clip": rmse(pred.clamp(0, 1), tgt), "shift": rmse(shift, tgt),
                 "affine": rmse(aff, tgt), "least_cloudy": rmse(lc, tgt)}
            r["copy_or_unc"] = torch.minimum(r["least_cloudy"], r["unc"])
            r["copy_or_shift"] = torch.minimum(r["least_cloudy"], r["shift"])
            own = reference_mask(batch).mean(dim=(1, 2, 3))
            for i in range(pred.shape[0]):
                row = {"region": region, "cov_official": float(cb[i].min()), "cov_own": float(own[i])}
                row.update({n: float(v[i]) for n, v in r.items()})
                row["identical"] = int(row["least_cloudy"] < IDENTICAL)
                rows.append(row)
            k += pred.shape[0]
            print(f"  {region} {k}/{len(ds)}", end="\r", flush=True)
        if pred_file is not None:
            pred_file.flush()
        print()

    keys = list(rows[0])
    with open(a.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    tab = {k: np.array([r[k] for r in rows]) for k in keys if k != "region"}
    reg = np.array([r["region"] for r in rows])
    ident = tab["identical"] == 1
    cov = tab["cov_own"]
    groups = [("all", np.ones(len(rows), bool)), ("target is an input", ident), ("target not an input", ~ident)]
    for lo, hi, name in [(-1, 0.05, "own cover < 5%"), (0.05, 0.2, "5-20%"), (0.2, 0.5, "20-50%"), (0.5, 2, "> 50%")]:
        groups.append((f"  not input, {name}", ~ident & (cov > lo) & (cov <= hi) if lo >= 0 else ~ident & (cov < hi)))
    for r_ in sorted(set(reg)):
        groups.append((f"region {r_}", reg == r_))
    cols = ["least_cloudy", "unc", "unc_clip", "shift", "affine", "copy_or_unc", "copy_or_shift"]
    lines = [f"{a.ckpt}: n={len(rows)}, official protocol, mean per-patch RMSE (change vs unc)", "",
             "| group | n | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for name, s in groups:
        base = tab["unc"][s].mean()
        cells = [f"{tab[c][s].mean():.4f}" + ("" if c in ("unc", "least_cloudy") else f" ({(1 - tab[c][s].mean() / base) * 100:+.0f}%)")
                 for c in cols]
        lines.append(f"| {name} | {s.sum()} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    open(a.out + ".txt", "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
