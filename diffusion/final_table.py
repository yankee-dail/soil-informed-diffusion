"""Final tables and paired tests from the per-patch metrics that eval_sen12mscrts.py writes
(<name>.per_patch.npz next to <name>.json; every method scored on the same patches in the same order).

    python final_table.py ../results_diffusion/final            # prints markdown, also to <dir>/tables.md

Tables: (1) all patches and the cloudy ones (target not an input), mean +/- std over seeds;
(2) RMSE by patch group: target is an input / an input is clear by s2cloudless but is not the target /
no clear input; (3) paired comparison with the baselines on per-patch RMSE: mean difference with a
95% interval from a bootstrap over ROIs (patches of one ROI are not independent), Wilcoxon
signed-rank p, share of patches improved; (4) validation scores used to choose the final method.
"""
from __future__ import annotations

import os, sys

import numpy as np

METHODS = [  # label, files (seeds)
    ("UnCRtainTS model 1", ["unc1"]),
    ("UnCRtainTS 5-model ensemble", ["ens"]),
    ("UnCRtainTS model 1 + copy rule", ["unc1_copy"]),
    ("UnCRtainTS ensemble + copy rule", ["ens_copy"]),
    ("head (model 1 base) + copy rule", ["h1_s0_copy", "h1_s1_copy", "h1_s2_copy"]),
    ("head (model 1 base), no copy rule", ["h1_s0", "h1_s1", "h1_s2"]),
    ("head trained on model 1, ensemble base + copy rule", ["h1ens_s0_copy", "h1ens_s1_copy", "h1ens_s2_copy"]),
    ("head trained on ensemble base + copy rule", ["hens_s0_copy", "hens_s1_copy", "hens_s2_copy"]),
    ("head trained on model 1, ensemble base, no copy rule", ["h1ens_s0", "h1ens_s1", "h1ens_s2"]),
    ("head trained on ensemble base, no copy rule", ["hens_s0", "hens_s1", "hens_s2"]),
    ("head (model 1 base) + copy rule, seed 0 only", ["h1_s0_copy"]),
    ("head without terrain inputs (model 1 base) + copy rule, seed 0", ["h1nt_s0_copy"]),
    ("head (model 1 base) + copy rule + flip averaging, seed 0", ["h1tta_s0_copy"]),
]
BASELINES = ["unc1", "ens", "unc1_copy", "ens_copy"]
KEYS = ["RMSE", "PSNR", "SSIM", "SAM"]
FMT = {"RMSE": ".4f", "PSNR": ".2f", "SSIM": ".3f", "SAM": ".2f", "MAE": ".4f"}


def load(d, name):
    p = os.path.join(d, name + ".per_patch.npz")
    return dict(np.load(p)) if os.path.exists(p) else None


def cell(vals, f):
    vals = np.asarray(vals, dtype=np.float64)
    return f"{vals.mean():{f}} ± {vals.std():{f}}" if len(vals) > 1 else f"{vals.mean():{f}}"


def boot_ci(diff, roi, reps=10000, seed=0):
    """95% interval of the mean per-patch difference, resampling whole ROIs."""
    rng = np.random.default_rng(seed)
    ids, inv = np.unique(roi, return_inverse=True)
    s = np.bincount(inv, weights=diff, minlength=len(ids))
    c = np.bincount(inv, minlength=len(ids)).astype(np.float64)
    pick = rng.integers(0, len(ids), size=(reps, len(ids)))
    means = s[pick].sum(1) / c[pick].sum(1)
    return np.percentile(means, [2.5, 97.5]), len(ids)


def main(d):
    from scipy.stats import wilcoxon
    out = []
    P = lambda *a: out.append(" ".join(str(x) for x in a))
    runs = {lab: [r for r in (load(d, f) for f in fs) if r is not None] for lab, fs in METHODS}
    runs = {k: v for k, v in runs.items() if v}
    if not runs:
        print("no per-patch files in", d); return
    ref = next(iter(runs.values()))[0]
    n = len(ref["RMSE"])
    for lab, rs in runs.items():
        for r in rs:
            assert len(r["RMSE"]) == n and (r["roi"] == ref["roi"]).all(), f"{lab}: patch order differs"
    ident, clear, roi, region = ref["identical"], ref["clear_input"], ref["roi"], ref["region"]
    regs = list(dict.fromkeys(region.tolist()))
    cloudy = ~ident
    groups = [("target is an input", ident), ("clear input, not the target", clear & ~ident), ("no clear input", ~clear & ~ident)]

    P(f"## 1. Official protocol, {len(regs)} regions, n={n} ({cloudy.sum()} cloudy = target not an input). Mean ± std over seeds\n")
    P("| Method | seeds | RMSE | SSIM | SAM | cloudy RMSE | cloudy PSNR | cloudy SSIM | cloudy SAM | " + " | ".join(regs) + " |")
    P("|---" * (9 + len(regs)) + "|")
    for lab, rs in runs.items():
        row = [cell([r[k].mean() for r in rs], FMT[k]) for k in ("RMSE", "SSIM", "SAM")]
        row += [cell([r[k][cloudy].mean() for r in rs], FMT[k]) for k in KEYS]
        row += [cell([r["RMSE"][region == g].mean() for r in rs], ".4f") for g in regs]
        P(f"| {lab} | {len(rs)} | " + " | ".join(row) + " |")

    P("\n## 2. RMSE by patch group\n")
    P("| Method | " + " | ".join(f"{g} (n={m.sum()})" for g, m in groups) + " |")
    P("|---" * (1 + len(groups)) + "|")
    for lab, rs in runs.items():
        P(f"| {lab} | " + " | ".join(cell([r["RMSE"][m].mean() for r in rs], ".4f") for _, m in groups) + " |")

    P("\n## 3. Paired tests on per-patch RMSE (method − baseline; the method's error is its mean over seeds)."
      " Interval: 95%, bootstrap over ROIs\n")
    P("| Method | Baseline | Patches | Mean diff | 95% CI | Relative | Improved | Wilcoxon p |")
    P("|---|---|---|---|---|---|---|---|")
    base = {b: load(d, b) for b in BASELINES}
    for lab, rs in runs.items():
        if not any(lab.startswith(x) for x in ("head",)):
            continue
        e = np.mean([r["RMSE"] for r in rs], axis=0)
        for b, br in base.items():
            if br is None:
                continue
            for gname, m in (("all", np.ones(n, bool)), ("cloudy", cloudy)):
                dlt = e[m] - br["RMSE"][m]
                (lo, hi), k = boot_ci(dlt, roi[m])
                nz = dlt[np.abs(dlt) > 0]
                p = wilcoxon(nz).pvalue if len(nz) > 10 else float("nan")
                P(f"| {lab} | {b} | {gname} (n={m.sum()}, {k} ROIs) | {dlt.mean():+.4f} | [{lo:+.4f}, {hi:+.4f}] | "
                  f"{dlt.mean() / br['RMSE'][m].mean() * 100:+.1f}% | {(dlt < 0).mean() * 100:.0f}% | {p:.1e} |")

    vd = os.path.join(d, "val")
    vruns = {lab: [r for r in (load(vd, f) for f in fs) if r is not None] for lab, fs in METHODS}
    vruns = {k: v for k, v in vruns.items() if v}
    if vruns:
        vn = len(next(iter(vruns.values()))[0]["RMSE"])
        P(f"\n## 4. Validation split (3 regions, n={vn}, official protocol): used to choose the final method\n")
        P("| Method | seeds | RMSE | cloudy RMSE | SSIM | SAM |")
        P("|---|---|---|---|---|---|")
        for lab, rs in vruns.items():
            c = ~rs[0]["identical"]
            P(f"| {lab} | {len(rs)} | {cell([r['RMSE'].mean() for r in rs], '.4f')} | "
              f"{cell([r['RMSE'][c].mean() for r in rs], '.4f')} | {cell([r['SSIM'].mean() for r in rs], '.3f')} | "
              f"{cell([r['SAM'].mean() for r in rs], '.2f')} |")
    text = "\n".join(out) + "\n"
    open(os.path.join(d, "tables.md"), "w", encoding="utf-8").write(text)
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_diffusion", "final"))
