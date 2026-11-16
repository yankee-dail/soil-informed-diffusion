"""Test RMSE per ROI folder, model against least_cloudy, with bootstrap confidence intervals.

Reads the per-patch tables written by headroom.py (perroi_<region>.csv, rows in cache order) and the
cache's paths.json to attach each patch to its ROI folder.

    python per_roi.py --models regb_terrain_america-africa-asiaEast_d2 mixb_terrain_america-africa-asiaEast_d2
"""
from __future__ import annotations

import argparse, csv, glob, json, os, re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IDENTICAL = 1e-4


def roi_of(sample):
    s = json.dumps(sample).replace("\\\\", "/").replace("\\", "/")
    m = re.search(r"(ROIs\d+/\d+)", s)
    return m.group(1) if m else "?"


def load(region, results, cache_dir):
    rows = list(csv.DictReader(open(os.path.join(results, f"perroi_{region}.csv"))))
    d = glob.glob(os.path.join(cache_dir, f"test_{region}_t3_*"))[0]
    paths = json.load(open(os.path.join(d, "paths.json")))
    failed = os.path.join(d, "failed.npy")
    keep = np.ones(len(paths), bool)
    if os.path.exists(failed):
        keep = ~np.load(failed).astype(bool)
    paths = [p for p, k in zip(paths, keep) if k]
    assert len(paths) == len(rows), (region, len(paths), len(rows))
    return rows, [roi_of(p) for p in paths]


def boot_ci(diff, rng, n=4000, groups=None):
    """95% CI of mean(diff); resampling patches, or whole groups (ROIs) when groups is given."""
    if groups is None:
        idx = rng.integers(0, len(diff), (n, len(diff)))
        means = diff[idx].mean(axis=1)
    else:
        keys = sorted(set(groups))
        by = [diff[np.array(groups) == k] for k in keys]
        means = np.empty(n)
        for i in range(n):
            pick = rng.integers(0, len(by), len(by))
            means[i] = np.concatenate([by[j] for j in pick]).mean()
    return np.percentile(means, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--regions", default="america,africa,asiaEast")
    ap.add_argument("--results", default=os.path.join(HERE, "..", "results_diffusion"))
    ap.add_argument("--cache_dir", default=os.path.join(HERE, "..", "patch_cache"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results_diffusion", "per_roi.txt"))
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    data = []   # (region, roi, coverage, lc, {model: rmse})
    for region in a.regions.split(","):
        rows, rois = load(region, a.results, a.cache_dir)
        for r, roi in zip(rows, rois):
            data.append((region, roi, float(r["coverage"]), float(r["least_cloudy"]),
                         {m: float(r[m]) for m in a.models}))
    region = np.array([d[0] for d in data]); roi = np.array([d[1] for d in data])
    cov = np.array([d[2] for d in data]); lc = np.array([d[3] for d in data])
    ident = lc < IDENTICAL
    lines = []
    for m in a.models:
        mv = np.array([d[4][m] for d in data])
        diff = lc - mv                                  # > 0: the model is better
        lines += ["", f"== {m}", "",
                  "| region | ROI | n | cloud cover | least_cloudy | model | change | 95% CI of change | patches won |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for rg in dict.fromkeys(region):
            for rr in sorted(set(roi[region == rg])):
                s = (region == rg) & (roi == rr) & ~ident
                if not s.sum():
                    continue
                lo, hi = boot_ci(diff[s], rng)
                lines.append(f"| {rg} | {rr} | {s.sum()} | {cov[s].mean() * 100:.1f}% | {lc[s].mean():.4f} | "
                             f"{mv[s].mean():.4f} | {diff[s].mean() / lc[s].mean() * 100:+.1f}% | "
                             f"[{lo / lc[s].mean() * 100:+.1f}%, {hi / lc[s].mean() * 100:+.1f}%] | "
                             f"{(mv[s] < lc[s]).mean() * 100:.0f}% |")
        s = ~ident
        lo, hi = boot_ci(diff[s], rng)
        glo, ghi = boot_ci(diff[s], rng, groups=list(roi[s]))
        lines += ["", f"all test patches except the {ident.sum()} identical ones (n={s.sum()}): "
                      f"least_cloudy {lc[s].mean():.4f}, model {mv[s].mean():.4f}, change "
                      f"{diff[s].mean() / lc[s].mean() * 100:+.1f}%",
                  f"  95% CI resampling patches:       [{lo / lc[s].mean() * 100:+.1f}%, {hi / lc[s].mean() * 100:+.1f}%]",
                  f"  95% CI resampling whole ROIs ({len(set(roi[s]))}): [{glo / lc[s].mean() * 100:+.1f}%, {ghi / lc[s].mean() * 100:+.1f}%]"]
        lines += ["", "by cloud cover of the least cloudy frame (same patches):", "",
                  "| cloud cover | n | least_cloudy | model | change | 95% CI |", "|---|---|---|---|---|---|"]
        for name, lo_c, hi_c in [("under 5%", 0, .05), ("5-20%", .05, .2), ("20-50%", .2, .5), ("over 50%", .5, 1.01)]:
            sel = s & (cov >= lo_c) & (cov < hi_c)
            if sel.sum() < 5:
                continue
            lo, hi = boot_ci(diff[sel], rng)
            lines.append(f"| {name} | {sel.sum()} | {lc[sel].mean():.4f} | {mv[sel].mean():.4f} | "
                         f"{diff[sel].mean() / lc[sel].mean() * 100:+.1f}% | "
                         f"[{lo / lc[sel].mean() * 100:+.1f}%, {hi / lc[sel].mean() * 100:+.1f}%] |")
    text = "\n".join(lines)
    print(text)
    open(a.out, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
