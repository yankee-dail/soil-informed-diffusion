"""Training-free temporal compositing for partly cloudy patches, and its hybrid with the network.

For the least cloudy input frame, every cloudy pixel (mask dilated by `dilate` px) is filled from
the other input frames where *they* are clear. Each donor frame is first matched to the reference
radiometrically, per band, with a gain and offset fitted on the pixels both frames see clear.
Pixels that no frame sees clear are left to the network (hybrid) or copied (composite only).

    python composite.py --cache ../patch_cache/test_africa_... --ckpt runs/<run>/best.pt --out ../results_diffusion/composite_africa
"""
from __future__ import annotations

import argparse, csv, os, sys

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sen12mscrts"))

from data import dilate, input_masks, reference_frame, reference_index, reference_mask


def match(donor, ref, valid, gain=True):
    """Per-band gain/offset taking donor to ref, fitted on valid (B,1,H,W) pixels. Falls back to
    the identity where fewer than 200 pixels are shared."""
    w = valid.float()
    n = w.sum(dim=(2, 3), keepdim=True)
    md = (donor * w).sum(dim=(2, 3), keepdim=True) / n.clamp(min=1)
    mr = (ref * w).sum(dim=(2, 3), keepdim=True) / n.clamp(min=1)
    if gain:
        cov = (((donor - md) * (ref - mr)) * w).sum(dim=(2, 3), keepdim=True) / n.clamp(min=1)
        var = (((donor - md) ** 2) * w).sum(dim=(2, 3), keepdim=True) / n.clamp(min=1)
        g = (cov / var.clamp(min=1e-8)).clamp(0.5, 2.0)
    else:
        g = torch.ones_like(md)
    out = (donor - md) * g + mr
    return torch.where(n >= 200, out, donor).clamp(0, 1)


def composite(batch, px=2, gain=True):
    """(B,13,H,W) composite, (B,1,H,W) mask of the pixels it could not fill (still cloudy)."""
    frames = torch.stack([torch.as_tensor(f, dtype=torch.float32) for f in batch["input"]["S2"]], dim=1)
    masks = input_masks(batch)                                   # (B, T, H, W)
    B, T = masks.shape[:2]
    idx = reference_index(batch)
    ar = torch.arange(B)
    ref = frames[ar, idx].clamp(0, 1)
    bad = [dilate(masks[:, t:t + 1], px) for t in range(T)]      # (B,1,H,W) cloudy incl. margin
    need = torch.stack([bad[t] for t in range(T)], dim=1)[ar, idx]
    cov = torch.stack([torch.as_tensor(c, dtype=torch.float32) for c in batch["input"]["coverage"]], dim=1)
    order = cov.argsort(dim=1)                                   # donors: cleanest frame first
    out, todo = ref.clone(), need.clone()
    for k in range(1, T):
        t = order[:, k]
        d = frames[ar, t].clamp(0, 1)
        dbad = torch.stack([bad[j] for j in range(T)], dim=1)[ar, t]
        usable = (1 - dbad) * todo                               # clear in donor, still to fill
        shared = (1 - dbad) * (1 - need)                         # clear in both, for the fit
        d = match(d, ref, shared, gain)
        out = torch.where(usable.bool(), d, out)
        todo = todo * (1 - usable)
    return out, todo


def rmse(a, b, w=None):
    se = (a - b) ** 2
    if w is None:
        return se.mean(dim=(1, 2, 3)).sqrt()
    w = w.expand_as(se)
    return ((se * w).sum(dim=(1, 2, 3)) / w.sum(dim=(1, 2, 3)).clamp(min=1)).sqrt()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--repo", default="~/UnCRtainTS")
    ap.add_argument("--terrain_dir", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--dilate", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ["UNCRTAINTS_REPO"] = os.path.expanduser(a.repo)
    import uncrtaints_dataLoader  # noqa: F401
    from patch_cache import CachedDataset
    import headroom
    from data import build_conditioning, blend
    from inference import predict_x0, to_reflectance
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = CachedDataset(a.cache, terrain=bool(a.terrain_dir))
    M = headroom.load(a.ckpt, device) if a.ckpt else None
    rows = []
    for batch in DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=0):
        tgt = torch.as_tensor(batch["target"]["S2"][0], dtype=torch.float32)
        ref = reference_frame(batch).clamp(0, 1)
        m0 = reference_mask(batch)
        cols = {"coverage": m0.mean(dim=(1, 2, 3)), "least_cloudy": rmse(ref, tgt)}
        comp, left = composite(batch, a.dilate)
        comp0, left0 = composite(batch, a.dilate, gain=False)
        cols["composite"] = rmse(comp, tgt)
        cols["composite_nogain"] = rmse(comp0, tgt)
        cols["unfilled_frac"] = left.mean(dim=(1, 2, 3))
        if M is not None:
            b = batch if M.terrain else headroom.without_terrain(batch)
            _, cond = build_conditioning(b, None, M.stats, residual=M.residual, cond_stats=M.cond_stats,
                                         masks=M.blend, mask_dilate=M.mask_dilate)
            x0 = predict_x0(M.net, M.diffusion, cond.to(device), objective=M.objective, pred=M.pred,
                            n_steps=25, seed=1234)
            pred = to_reflectance(x0, batch, M.stats, M.residual).cpu()
            mk = reference_mask(batch, a.dilate)
            cols["model_d2"] = rmse(blend(pred, ref, mk), tgt)
            cols["hybrid"] = rmse(torch.where(left.bool(), pred, comp), tgt)        # network only where nothing is clear
            cols["hybrid_ref"] = rmse(torch.where(left.bool(), blend(pred, ref, mk), comp), tgt)
        for i in range(tgt.shape[0]):
            rows.append({k: float(v[i]) for k, v in cols.items()})
        print(f"  {len(rows)}/{len(ds)}", end="\r", flush=True)
    print()
    keys = list(rows[0])
    with open(a.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    tab = {k: np.array([r[k] for r in rows]) for k in keys}
    cov = tab["coverage"]
    print("n=%d" % len(rows))
    names = [k for k in keys if k not in ("coverage", "unfilled_frac")]
    print("%-18s" % "RMSE by coverage" + "".join("%12s" % h for h in ["all", "<5%", "5-20%", "20-50%", ">50%"]))
    sel = [np.ones_like(cov, bool), cov < .05, (cov >= .05) & (cov < .2), (cov >= .2) & (cov < .5), cov >= .5]
    print("%-18s" % "n" + "".join("%12d" % s.sum() for s in sel))
    for k in names:
        print("%-18s" % k + "".join("%12.4f" % (tab[k][s].mean() if s.sum() else float('nan')) for s in sel))
    print("unfilled fraction of masked area: %.3f of patch on average" % tab["unfilled_frac"].mean())


if __name__ == "__main__":
    main()
