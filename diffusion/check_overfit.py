"""Epsilon error on train vs test, to measure how much the model memorises.

    python check_overfit.py --root ~/data/SEN12MSCRTS --ckpt runs/exp_terrain/last.pt

"""
from __future__ import annotations

import argparse, os, sys, warnings

warnings.filterwarnings("ignore", message=".*OpenSSL.*")

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sen12mscrts"))

from model import UNet
from gaussian_diffusion import GaussianDiffusion
from data import build_conditioning

try:
    from terrain import TerrainCache
except ImportError:
    TerrainCache = None

TS = (10, 100, 400, 800)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="~/UnCRtainTS")
    ap.add_argument("--root", required=True)
    ap.add_argument("--region", default="asiaWest")
    ap.add_argument("--cloud_masks", default="cloud_cloudshadow_mask")
    ap.add_argument("--input_t", type=int, default=3)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--terrain_cache", default=os.path.join(HERE, "terrain_cache"))
    ap.add_argument("--n", type=int, default=12, help="samples per split")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(0)

    ck = torch.load(a.ckpt, map_location=device)
    net = UNet(cond_ch=ck["cond_ch"], base=ck.get("base_ch", 48)).to(device)
    net.load_state_dict(ck["net"])
    net.eval()
    diff = GaussianDiffusion(T=ck.get("diffusion_steps", 1000), device=device)
    stats = ck.get("band_stats")
    name = os.path.basename(os.path.dirname(os.path.abspath(a.ckpt)))
    used_terrain = ck.get("train_terrain", "terrain" in name and "noterrain" not in name)
    cache = TerrainCache(a.terrain_cache) if (used_terrain and TerrainCache is not None) else None
    print(f"{a.ckpt}: epoch {ck.get('epoch')}, {ck.get('gstep')} steps, "
          f"terrain={'on' if cache else 'off'}, crop={ck.get('train_crop')}")

    from repo_loader import load_sen12mscrts
    SEN12MSCRTS = load_sen12mscrts(a.repo)

    out = {}
    for split in ("train", "test"):
        ds = SEN12MSCRTS(os.path.expanduser(a.root), split=split, region=a.region,
                         sample_type="cloudy_cloudfree", n_input_samples=a.input_t,
                         sampler="fixed", cloud_masks=a.cloud_masks)
        step = max(len(ds) // a.n, 1)
        tot = {t: 0.0 for t in TS}
        n = 0
        with torch.no_grad():
            for i in range(0, len(ds), step):
                if n >= a.n:
                    break
                b = torch.utils.data.default_collate([ds[i]])
                x0, cond = build_conditioning(b, cache, stats, cond_stats=ck.get("cond_stats"),
                                              residual=ck.get("target_mode") == "residual")
                x0, cond = x0.to(device), cond.to(device)
                for t in TS:
                    tb = torch.full((x0.shape[0],), t, device=device, dtype=torch.long)
                    xt, noise = diff.q_sample(x0, tb)
                    tot[t] += torch.nn.functional.mse_loss(net(xt, cond, tb), noise).item()
                n += 1
        out[split] = {t: v / max(n, 1) for t, v in tot.items()}
        print(f"  {split:5s} (n={n})  " + "  ".join(f"t={t}:{out[split][t]:.3f}" for t in TS))

    print("\n  t     train    test    test/train")
    for t in TS:
        tr, te = out["train"][t], out["test"][t]
        print(f"  {t:<5d} {tr:.3f}    {te:.3f}   {te / max(tr, 1e-6):6.1f}x")
    mid = [out["test"][t] / max(out["train"][t], 1e-6) for t in (100, 400, 800)]
    ratio = sum(mid) / len(mid)
    verdict = ("memorising - more data or stronger augmentation, not more epochs" if ratio > 4
               else "still overfitting, but less" if ratio > 2
               else "generalising; more training is now worth it")
    print(f"\n  mean ratio over t=100..800: {ratio:.1f}x -> {verdict}")
    print("  (a ratio near 1 means train and test are equally hard - what you want)")


if __name__ == "__main__":
    main()
