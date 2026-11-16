"""Per-patch analysis: how much is there to gain over the least cloudy frame, and where.

For every patch it scores, by RMSE as the evaluation does:
  least_cloudy          the input frame with the lowest coverage (the baseline);
  lc_clear / lc_cloudy  the same, on its clear and on its cloudy pixels only;
  oracle_d{d}           least_cloudy with its cloudy pixels (mask dilated by d) replaced by the
                        target: the best any clear-pixel-blending model can reach with that mask;
  <ckpt>, <ckpt>_d{d}   a trained model, as is and blended into least_cloudy with that mask.

    python headroom.py --split test --repo ~/UnCRtainTS --root D:/data/SEN12MSCRTS --region america \\
        --cache_dir ../patch_cache --terrain_dir terrain_cache \\
        --ckpt runs/reg_terrain/best.pt runs/reg_noterrain/best.pt --out ../results_diffusion/headroom_test

The test split is cached like the training data on first use (about 20 minutes, 2.6 GB for
america), so reruns take a minute or two. Writes <out>.csv (one row per patch) and <out>.txt.
"""
from __future__ import annotations

import argparse, csv, os, sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sen12mscrts"))

from data import blend, build_conditioning, reference_frame, reference_mask
from gaussian_diffusion import GaussianDiffusion
from inference import predict_x0, to_reflectance
from model import UNet
from patch_cache import CachedDataset, cached

BINS = [(0.0, 0.0), (0.0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1.01)]


def rmse(a, b, w=None):
    """Per-sample RMSE over (C, H, W); with w (B, 1, H, W) only where w is 1 (NaN if nowhere)."""
    se = (a - b) ** 2
    if w is None:
        return se.mean(dim=(1, 2, 3)).sqrt()
    w = w.expand_as(se)
    return ((se * w).sum(dim=(1, 2, 3)) / w.sum(dim=(1, 2, 3))).sqrt()


def psnr(r):
    return 20 * np.log10(1.0 / np.maximum(r, 1e-12))


def load(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = UNet(cond_ch=ck["cond_ch"], base=ck.get("base_ch", 48),
               out_ch=16 if ck.get("mix") else (26 if ck.get("shift") else 13), x_ch=13).to(device)
    net.load_state_dict(ck["ema"] if ck.get("ema") else ck["net"])
    net.eval()
    return SimpleNamespace(
        net=net, diffusion=GaussianDiffusion(T=ck.get("diffusion_steps", 1000), device=device),
        stats=ck.get("band_stats"), cond_stats=ck.get("cond_stats"),
        residual=ck.get("target_mode", "absolute") == "residual",
        objective=ck.get("objective", "diffusion"), pred=ck.get("pred", "eps"),
        terrain=ck.get("train_terrain", True), blend=bool(ck.get("blend", 0)),
        mask_dilate=ck.get("mask_dilate", 0), mix=bool(ck.get("mix", 0)), shift=bool(ck.get("shift", 0)))


def name_of(path):
    parts = os.path.normpath(path).split(os.sep)
    return parts[-2] if len(parts) > 1 else os.path.splitext(parts[-1])[0]


def without_terrain(batch):
    return {**batch, "input": {k: v for k, v in batch["input"].items() if k != "terrain"}}


def dataset(a):
    if a.cache:
        return CachedDataset(a.cache, terrain=bool(a.terrain_dir), protocol=a.protocol)
    from train import build_dataset, _cache_name
    ns = SimpleNamespace(dry_run=False, repo=a.repo, root=a.root, region=a.region,
                         input_t=a.input_t, cloud_masks=a.cloud_masks, patch=0)
    ds = build_dataset(ns, split=a.split)
    root = os.path.join(a.cache_dir, _cache_name(ns, a.split, len(ds)))
    return cached(ds, root, a.num_workers, terrain_dir=a.terrain_dir, cloud_masks=a.cloud_masks)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=None, help="an existing patch cache directory")
    ap.add_argument("--protocol", default="cache", choices=["cache", "official"],
                    help="official: UnCRtainTS test targets; least_cloudy then ranks the inputs by the "
                         "official s2cloudless coverage (lc_ownref: by our own masks)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--repo", default="~/UnCRtainTS")
    ap.add_argument("--root", default="")
    ap.add_argument("--region", default="america")
    ap.add_argument("--input_t", type=int, default=3)
    ap.add_argument("--cloud_masks", default="cloud_cloudshadow_mask")
    ap.add_argument("--cache_dir", default=os.path.join(HERE, "..", "patch_cache"))
    ap.add_argument("--terrain_dir", default=None)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--ckpt", nargs="*", default=[])
    ap.add_argument("--dilate", default="0,2,4,8")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--steps", type=int, default=25, help="DDIM steps for diffusion checkpoints")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results_diffusion", "headroom"))
    a = ap.parse_args()

    os.environ["UNCRTAINTS_REPO"] = os.path.expanduser(a.repo)
    import uncrtaints_dataLoader  # noqa: F401  (needed by the cache's mask recomputation)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dil = [int(d) for d in a.dilate.split(",")]
    ds = dataset(a)
    if not getattr(ds, "masks", False):
        raise RuntimeError("the cache has no masks.npy")
    models = {name_of(p): load(p, device) for p in a.ckpt}

    rows = []
    for batch in DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=0):
        tgt = torch.as_tensor(batch["target"]["S2"][0], dtype=torch.float32).to(device)
        ref = reference_frame(batch).to(device).clamp(0, 1)
        m0 = reference_mask(batch).to(device)
        cols = {"coverage": m0.mean(dim=(1, 2, 3)), "least_cloudy": rmse(ref, tgt),
                "lc_clear": rmse(ref, tgt, 1 - m0), "lc_cloudy": rmse(ref, tgt, m0)}
        if "coverage_baseline" in batch["input"]:
            # official protocol: the baseline picks its frame by the official coverage
            base = reference_frame({"input": {**batch["input"], "coverage": batch["input"]["coverage_baseline"]}})
            cols["lc_ownref"] = cols["least_cloudy"]
            cols["least_cloudy"] = rmse(base.to(device).clamp(0, 1), tgt)
        masks = {d: reference_mask(batch, d).to(device) for d in dil}
        for d, m in masks.items():
            cols[f"oracle_d{d}"] = rmse(blend(tgt, ref, m), tgt)
            cols[f"maskfrac_d{d}"] = m.mean(dim=(1, 2, 3))
        for name, M in models.items():
            b = batch if M.terrain else without_terrain(batch)
            _, cond = build_conditioning(b, None, M.stats, residual=M.residual, cond_stats=M.cond_stats,
                                         masks=M.blend, mask_dilate=M.mask_dilate, mix=M.mix)
            x0 = predict_x0(M.net, M.diffusion, cond.to(device), objective=M.objective, pred=M.pred,
                            n_steps=a.steps, seed=1234, mix=M.mix, shift=M.shift)
            pred = to_reflectance(x0, batch, M.stats, M.residual)
            cols[name] = rmse(pred, tgt)
            cols[f"{name}_cloudy"] = rmse(pred, tgt, m0)
            for d, m in masks.items():
                cols[f"{name}_d{d}"] = rmse(blend(pred, ref, m), tgt)
        for i in range(tgt.shape[0]):
            rows.append({k: float(v[i]) for k, v in cols.items()})
        print(f"  {len(rows)}/{len(ds)}", end="\r", flush=True)
    print()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    keys = list(rows[0])
    with open(a.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

    tab = {k: np.array([r[k] for r in rows]) for k in keys}
    cov = tab["coverage"]
    score_keys = [k for k in keys if k not in ("coverage",) and not k.startswith("maskfrac")]
    lines = [f"n={len(rows)} patches; per-patch RMSE averaged (PSNR from per-patch RMSE, as metrics.py)", ""]
    near = tab["least_cloudy"] < 0.005
    lines.append(f"least_cloudy within RMSE 0.005 of the target: {near.sum()} patches "
                 f"({near.mean():.0%}); exactly equal (< 1e-4): {(tab['least_cloudy'] < 1e-4).sum()}")
    lines.append(f"least cloudy frame fully clear by its mask: {(cov == 0).sum()} patches")
    for d in dil:
        lines.append(f"blend mask d{d}: {tab[f'maskfrac_d{d}'].mean():.1%} of pixels on average")
    lines.append("")
    hdr = f"{'':24s}{'all':>16s}" + "".join(
        f"{('cov=0' if lo == hi else f'{lo:.2f}-{min(hi, 1):.2f}'):>16s}" for lo, hi in BINS)
    lines.append(hdr)
    sel = [(cov == 0) if lo == hi else ((cov > lo) & (cov <= hi)) for lo, hi in BINS]
    lines.append(f"{'n':24s}{len(rows):>16d}" + "".join(f"{int(s.sum()):>16d}" for s in sel))
    for k in score_keys:
        v = tab[k]
        cell = lambda s: (f"{np.nanmean(v[s]):.4f}/{np.nanmean(psnr(v[s])):5.1f}" if s.any() and
                          not np.all(np.isnan(v[s])) else "-")
        lines.append(f"{k:24s}{cell(np.ones_like(near)):>16s}" + "".join(f"{cell(s):>16s}" for s in sel))
    lines.append("")
    lines.append("cells: mean RMSE / mean PSNR; columns: coverage of the least cloudy frame by its mask")
    text = "\n".join(lines)
    open(a.out + ".txt", "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
