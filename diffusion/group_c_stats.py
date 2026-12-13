"""Statistics on group (c): test patches with no clear input (no input date is cloud-free by s2cloudless
and the target is not an input), the strict cloud removal task. Writes group_c.md next to the per-patch
files.

    python group_c_stats.py ../results_diffusion/final
"""
from __future__ import annotations

import os, sys

import numpy as np
from scipy.stats import wilcoxon

from final_table import boot_ci, load

METHODS = [  # label, per-patch files (several = training runs)
    ("UnCRtainTS (model 1)", ["unc1"]),
    ("UnCRtainTS ensemble (5 models)", ["ens"]),
    ("head on model 1", ["h1_s0_copy", "h1_s1_copy", "h1_s2_copy"]),
    ("head on ensemble", ["h1ens_s0_copy", "h1ens_s1_copy", "h1ens_s2_copy"]),
    ("head retrained on ensemble", ["hens_s0_copy", "hens_s1_copy", "hens_s2_copy"]),
    ("head on model 1, run 1", ["h1_s0_copy"]),
    ("head on model 1, run 1, no terrain", ["h1nt_s0_copy"]),
    ("U-TAE", ["utae"]),
    ("head on U-TAE", ["h1utae_s0_copy", "h1utae_s1_copy", "h1utae_s2_copy"]),
    ("UnCRtainTS L2", ["multitemporalL2"]),
    ("head on UnCRtainTS L2", ["h1multitemporalL2_s0_copy", "h1multitemporalL2_s1_copy", "h1multitemporalL2_s2_copy"]),
]
PAIRS = [  # method, baseline
    ("head on ensemble", "UnCRtainTS ensemble (5 models)"),
    ("head on ensemble", "UnCRtainTS (model 1)"),
    ("head on model 1", "UnCRtainTS (model 1)"),
    ("head on U-TAE", "U-TAE"),
    ("head on UnCRtainTS L2", "UnCRtainTS L2"),
]
KEYS = [("RMSE", ".4f"), ("MAE", ".4f"), ("PSNR", ".2f"), ("SSIM", ".3f"), ("SAM", ".2f")]


def cell(v, f):
    v = np.asarray(v, float)
    return f"{v.mean():{f}} ± {v.std():{f}}" if len(v) > 1 else f"{v.mean():{f}}"


def main(d):
    out = []
    P = lambda s="": out.append(s)
    runs = {lab: [r for r in (load(d, f) for f in fs) if r is not None] for lab, fs in METHODS}
    runs = {k: v for k, v in runs.items() if v}
    ref = runs["UnCRtainTS (model 1)"][0]
    for lab, rs in runs.items():
        for r in rs:
            assert (r["roi"] == ref["roi"]).all(), lab
    c = ~ref["clear_input"] & ~ref["identical"]
    roi = ref["roi"]
    rois = sorted(set(roi[c].tolist()))
    P(f"## Group (c): no clear input, n={c.sum()} of {len(roi)} patches, {len(rois)} ROIs. Mean ± std over runs\n")
    P("| Method | runs | " + " | ".join(k for k, _ in KEYS) + " | RMSE, all patches |")
    P("|---" * (3 + len(KEYS)) + "|")
    for lab, rs in runs.items():
        P(f"| {lab} | {len(rs)} | " + " | ".join(cell([r[k][c].mean() for r in rs], f) for k, f in KEYS)
          + f" | {cell([r['RMSE'].mean() for r in rs], '.4f')} |")

    P("\n## Paired differences in group (c) (per-patch RMSE, method averaged over runs, minus baseline)\n")
    P("| Method | Baseline | Mean diff | 95% CI (ROI bootstrap) | Relative | Improved | Wilcoxon p | per-run relative |")
    P("|---|---|---|---|---|---|---|---|")
    for m, b in PAIRS:
        if m not in runs or b not in runs:
            continue
        e = np.mean([r["RMSE"][c] for r in runs[m]], 0)
        br = runs[b][0]["RMSE"][c]
        dl = e - br
        (lo, hi), _ = boot_ci(dl, roi[c])
        nz = dl[np.abs(dl) > 0]
        per = [(r["RMSE"][c].mean() / br.mean() - 1) * 100 for r in runs[m]]
        P(f"| {m} | {b} | {dl.mean():+.4f} | [{lo:+.4f}, {hi:+.4f}] | {dl.mean() / br.mean() * 100:+.1f}% | "
          f"{(dl < 0).mean() * 100:.0f}% | {wilcoxon(nz).pvalue:.1e} | " + ", ".join(f"{x:+.1f}%" for x in per) + " |")

    m, b = "head on ensemble", "UnCRtainTS ensemble (5 models)"
    e = np.mean([r["RMSE"] for r in runs[m]], 0)
    br = runs[b][0]["RMSE"]
    P(f"\n## Per ROI in group (c): {b} → {m}\n")
    P("| ROI | n | baseline | head | relative |")
    P("|---|---|---|---|---|")
    for g in rois:
        k = c & (roi == g)
        P(f"| {g} | {k.sum()} | {br[k].mean():.4f} | {e[k].mean():.4f} | {(e[k].mean() / br[k].mean() - 1) * 100:+.1f}% |")
    P("\n## Leave one ROI out, group (c)\n")
    P("| left out | n | relative gain | mean diff |")
    P("|---|---|---|---|")
    for g in rois:
        k = c & (roi != g)
        P(f"| {g} | {k.sum()} | {(e[k].mean() / br[k].mean() - 1) * 100:+.1f}% | {(e[k] - br[k]).mean():+.4f} |")
    cp = os.path.join(d, "coverage_s2c_test.npy")
    if os.path.exists(cp):
        mc = np.load(cp).min(1)  # cloud fraction of the least cloudy input (s2cloudless)
        P("\n## Group (c) by cloud fraction of the least cloudy input\n")
        P("| fraction | n | ensemble | head on ensemble | relative |")
        P("|---|---|---|---|---|")
        for lo, hi in [(0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01)]:
            k = c & (mc > lo) & (mc <= hi)
            P(f"| ({lo}, {min(hi, 1)}] | {k.sum()} | {br[k].mean():.4f} | {e[k].mean():.4f} | "
              f"{(e[k].mean() / br[k].mean() - 1) * 100:+.1f}% |")
    s = "\n".join(out)
    open(os.path.join(d, "group_c.md"), "w", encoding="utf-8").write(s + "\n")
    print(s)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../results_diffusion/final")
