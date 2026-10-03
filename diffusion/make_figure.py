"""Qualitative figure: cloudy inputs, reconstruction, cloud-free target.

    python make_figure.py --root /data/SEN12MSCRTS --ckpt runs/exp_terrain/last.pt --out figure.png

"""
from __future__ import annotations

import argparse, os, sys, warnings

warnings.filterwarnings("ignore", message=".*OpenSSL.*")

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sen12mscrts"))
sys.path.insert(0, os.path.join(HERE, ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import UNet
from gaussian_diffusion import GaussianDiffusion
from data import build_conditioning, denormalise, unscale
from metrics import img_metrics

try:
    from terrain import TerrainCache
except ImportError:
    TerrainCache = None

RGB = (3, 2, 1)
INK, MUTED = "#1a1a1a", "#6b6b6b"


def to_rgb(arr, lo, hi):
    """(13, H, W) reflectance -> (H, W, 3) display image under a shared stretch."""
    rgb = arr[list(RGB)].transpose(1, 2, 0)
    return np.clip((rgb - lo) / max(hi - lo, 1e-6), 0, 1)


def load_model(ckpt_path, device, terrain_dir):
    ck = torch.load(ckpt_path, map_location=device)
    net = UNet(cond_ch=ck["cond_ch"], base=ck.get("base_ch", 48)).to(device)
    net.load_state_dict(ck["net"])
    net.eval()
    diff = GaussianDiffusion(T=ck.get("diffusion_steps", 1000), device=device)
    cache = TerrainCache(terrain_dir) if (terrain_dir and TerrainCache is not None) else None
    return {"net": net, "diff": diff, "stats": ck.get("band_stats"), "terrain": cache,
            "epochs": ck.get("epoch"), "gstep": ck.get("gstep")}


@torch.no_grad()
def predict(m, batch, device, steps):
    _, cond = build_conditioning(batch, m["terrain"], m["stats"])
    cond = cond.to(device)
    shape = (cond.shape[0], 13, cond.shape[2], cond.shape[3])
    x = m["diff"].ddim_sample(m["net"], cond, shape, n_steps=steps)
    out = denormalise(x, m["stats"]) if m["stats"] is not None else unscale(x)
    return out.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="~/UnCRtainTS")
    ap.add_argument("--root", required=True, help="SEN12MSCRTS folder (test ROIs must be present)")
    ap.add_argument("--region", default="asiaWest")
    ap.add_argument("--cloud_masks", default="cloud_cloudshadow_mask")
    ap.add_argument("--input_t", type=int, default=3)
    ap.add_argument("--ckpt", action="append", default=[], help="repeatable: one per model column")
    ap.add_argument("--label", action="append", default=[], help="repeatable: column title per --ckpt")
    ap.add_argument("--terrain_cache", default=os.path.join(HERE, "terrain_cache"))
    ap.add_argument("--steps", type=int, default=50, help="DDIM steps")
    ap.add_argument("--n", type=int, default=4, help="rows (samples)")
    ap.add_argument("--indices", default="", help="comma-separated sample indices; default picks the cloudiest")
    ap.add_argument("--out", default=os.path.join(HERE, "figure.png"))
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    from repo_loader import load_sen12mscrts
    SEN12MSCRTS = load_sen12mscrts(a.repo)
    ds = SEN12MSCRTS(os.path.expanduser(a.root), split="test", region=a.region,
                     sample_type="cloudy_cloudfree", n_input_samples=a.input_t, sampler="fixed",
                     cloud_masks=a.cloud_masks)
    print(f"test samples: {len(ds)}  device: {device}")

    if a.indices:
        idx = [int(i) for i in a.indices.split(",")][:a.n]
    else:

        scan = range(0, len(ds), max(len(ds) // 60, 1))
        cov = []
        for i in scan:
            s = ds[i]
            cov.append((float(np.mean([np.mean(c) for c in s["input"]["coverage"]])), i))
        cov.sort(reverse=True)
        idx = [i for _, i in cov[:a.n]]
    print("rows:", idx)

    models = []
    for k, c in enumerate(a.ckpt):
        lbl = a.label[k] if k < len(a.label) else os.path.basename(os.path.dirname(c))


        ck_meta = torch.load(c, map_location="cpu")
        name = os.path.basename(os.path.dirname(os.path.abspath(c)))
        want_terrain = ck_meta.get("train_terrain", "terrain" in name and "noterrain" not in name)
        m = load_model(c, device, a.terrain_cache if want_terrain else None)
        m["label"] = lbl
        print(f"  {lbl}: {c} (epoch {m['epochs']}, {m['gstep']} steps, "
              f"terrain={'on' if m['terrain'] else 'off'})")
        models.append(m)

    cols = ["cloudy inputs"] * a.input_t + ["least cloudy"] + [m["label"] for m in models] + ["target"]
    fig, axes = plt.subplots(len(idx), len(cols), figsize=(1.7 * len(cols), 1.75 * len(idx)),
                             squeeze=False)

    for r, i in enumerate(idx):
        batch = torch.utils.data.default_collate([ds[i]])
        tgt = torch.stack([torch.as_tensor(f) for f in batch["target"]["S2"]], 1)[0, 0].numpy()
        ins = [torch.as_tensor(f)[0].numpy() for f in batch["input"]["S2"]]
        covs = [float(np.mean(c.numpy())) for c in batch["input"]["coverage"]]
        lo, hi = np.percentile(tgt[list(RGB)], (2, 98))

        preds = [(m["label"], predict(m, batch, device, a.steps)[0]) for m in models]
        best = int(np.argmin(covs))
        panels = ([(f"cov {c:.2f}", im, None) for c, im in zip(covs, ins)]
                  + [("", ins[best], ins[best])]
                  + [("", p, p) for _, p in preds]
                  + [("", tgt, None)])

        for c, (note, im, scored) in enumerate(panels):
            ax = axes[r][c]
            ax.imshow(to_rgb(im, lo, hi))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#d8d8d8")
            if scored is not None:
                mt = img_metrics(tgt[None], np.asarray(scored)[None])
                note = f"RMSE {mt['RMSE']:.3f}  SSIM {mt['SSIM']:.2f}"
            if note:
                ax.set_xlabel(note, fontsize=6, color=MUTED, labelpad=2)
            if r == 0:
                ax.set_title(cols[c], fontsize=7.5, color=INK, pad=4)
        axes[r][0].set_ylabel(f"#{i}", fontsize=7, color=MUTED)

    steps_note = ", ".join(f"{m['label']}: {m['gstep']} steps" for m in models)
    fig.suptitle(f"{a.region} test split - RGB (B4/B3/B2), per-row 2-98% stretch from the target"
                 f"\nDDIM {a.steps} steps; {steps_note}", fontsize=8, color=MUTED, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight", facecolor="white")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
