"""Analyses for the SIViP revision, on group (c) (no clear input): where the head helps and where it
hurts, what drives the SSIM result, the NDVI error, the new baselines, and the ensemble spread as an
error indicator after the correction. Writes results_diffusion/final/reviewer.md (+ features npz).

    python reviewer_analysis.py
"""
from __future__ import annotations

import os, sys

import numpy as np
from scipy.stats import spearmanr, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from final_table import boot_ci, load  # noqa: E402

RES = os.path.join(HERE, "..", "results_diffusion", "final")
REGIONS = ["america", "africa", "asiaEast", "asiaWest", "europa"]
HEAD = ["h1ens_s0_copy", "h1ens_s1_copy", "h1ens_s2_copy"]


def features():
    """Per test patch, in evaluation order: properties of the target and of the ensemble's error."""
    p = os.path.join(RES, "features_test.npz")
    if os.path.exists(p):
        return dict(np.load(p))
    from patch_cache import CachedDataset, find_cache
    rows = []
    for reg in REGIONS:
        ds = CachedDataset(find_cache("../patch_cache", "test", reg), protocol="official", base="unc_pred_ens.npy")
        for i in range(len(ds)):
            s = ds[i]
            y = np.asarray(s["target"]["S2"][0], dtype=np.float32)
            b = np.asarray(s["input"]["base"], dtype=np.float32)
            e = b - y
            gy, gx = np.gradient(y, axis=(1, 2))
            ndvi = (y[7] - y[3]) / (y[7] + y[3] + 1e-6)
            ndsi = (y[2] - y[11]) / (y[2] + y[11] + 1e-6)
            rows.append((np.sqrt((e ** 2).mean()),                           # ensemble RMSE
                         np.sqrt((e.mean((1, 2)) ** 2).mean()),              # its per-band offset part
                         y.mean(), np.hypot(gx, gy).mean(),                  # brightness, texture
                         ndvi.mean(), ((ndsi > 0.4) & (y[2] > 0.1)).mean(),  # NDVI, snow fraction
                         y[[1, 2, 3]].mean()))                               # visible brightness
        print(reg, len(ds), flush=True)
    r = np.array(rows, dtype=np.float64)
    f = dict(zip(["ens_rmse", "ens_off", "bright", "texture", "ndvi", "snow", "vis"], r.T))
    np.savez(p, **f)
    return f


def head_mean(key, files):
    rs = [load(RES, f) for f in files]
    return np.mean([r[key] for r in rs if r is not None], 0)


def main():
    out = []
    P = lambda s="": out.append(s)
    ens = load(RES, "ens")
    f = features()
    assert np.abs(f["ens_rmse"] - ens["RMSE"]).max() < 1e-5, "patch order differs"
    c = ~ens["clear_input"] & ~ens["identical"]
    roi = ens["roi"]
    h = head_mean("RMSE", HEAD)
    rel = h / ens["RMSE"] - 1
    cov = np.load(os.path.join(RES, "coverage_s2c_test.npy")).min(1)

    # ---- baselines in group (c)
    P(f"## Group (c), n={c.sum()}: baselines against the ensemble (per-patch RMSE)\n")
    P("| Method | runs | RMSE | MAE | PSNR | SSIM | SAM | diff vs ensemble | 95% CI (ROI bootstrap) | relative | improved | Wilcoxon p |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|")
    meth = [("Ensemble", ["ens"]),
            ("+ mean training residual mu", ["cb_mu"]),
            ("+ offset from clear input pixels", ["cb_offset"]),
            ("+ gain and offset from clear input pixels", ["cb_gain_offset"]),
            ("+ histogram matching to clear input pixels", ["cb_histmatch"]),
            ("+ clear input pixels pasted in", ["cb_composite"]),
            ("UnCRtainTS model 1", ["unc1"]),
            ("model 1 fine-tuned", ["ft_s0", "ft_s1", "ft_s2"]),
            ("head on model 1", ["h1_s0_copy", "h1_s1_copy", "h1_s2_copy"]),
            ("head on ensemble (proposed)", HEAD),
            ("head (unchanged) on fine-tuned model 1", ["h1ft0_s0_copy", "h1ft0_s1_copy", "h1ft0_s2_copy"]),
            ("head retrained on fine-tuned model 1", ["h1ftR_s0_copy"]),
            ("head with SSIM loss, on ensemble", ["h1ssimens_s0_copy"]),
            ("small head (16 ch), on ensemble", ["h1smallens_s0_copy"])]
    base = ens["RMSE"][c]
    for lab, fs in meth:
        rs = [r for r in (load(RES, x) for x in fs) if r is not None]
        if not rs:
            P(f"| {lab} | 0 | (not run) |||||||||| ")
            continue
        cells = []
        for k, fmt in [("RMSE", ".4f"), ("MAE", ".4f"), ("PSNR", ".2f"), ("SSIM", ".3f"), ("SAM", ".2f")]:
            v = np.array([r[k][c].mean() for r in rs])
            cells.append(f"{v.mean():{fmt}}" + (f" ± {v.std():{fmt}}" if len(v) > 1 else ""))
        e = np.mean([r["RMSE"][c] for r in rs], 0)
        d = e - base
        if np.abs(d).max() > 0:
            (lo, hi), _ = boot_ci(d, roi[c])
            nz = d[np.abs(d) > 0]
            tail = (f"{d.mean():+.4f} | [{lo:+.4f}, {hi:+.4f}] | {d.mean() / base.mean() * 100:+.1f}% | "
                    f"{(d < 0).mean() * 100:.0f}% | {wilcoxon(nz).pvalue:.1e}")
        else:
            tail = "0 | | | |"
        P(f"| {lab} | {len(rs)} | " + " | ".join(cells) + f" | {tail} |")
    FT = ["ft_s0", "ft_s1", "ft_s2"]
    for a, fa, b, fb in [("head on model 1", ["h1_s0_copy", "h1_s1_copy", "h1_s2_copy"], "model 1 fine-tuned", FT),
                         ("head on ensemble", HEAD, "model 1 fine-tuned", FT),
                         ("head on fine-tuned model 1", ["h1ft0_s0_copy", "h1ft0_s1_copy", "h1ft0_s2_copy"], "fine-tuned model 1 (run 1)", ["ft_s0"]),
                         ("head retrained on fine-tuned model 1", ["h1ftR_s0_copy"], "fine-tuned model 1 (run 1)", ["ft_s0"])]:
        ra = [r for r in (load(RES, x) for x in fa) if r is not None]
        rb = [r for r in (load(RES, x) for x in fb) if r is not None]
        if ra and rb:
            d = np.mean([r["RMSE"][c] for r in ra], 0) - np.mean([r["RMSE"][c] for r in rb], 0)
            (lo, hi), _ = boot_ci(d, roi[c])
            P(f"\n{a} minus {b}: {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], "
              f"{d.mean() / np.mean([r['RMSE'][c] for r in rb]) * 100:+.1f}%, first better on {(d < 0).mean() * 100:.0f}% of patches, "
              f"Wilcoxon p {wilcoxon(d[np.abs(d) > 0]).pvalue:.1e}")

    # ---- the fine-tuned model against the head: the same robustness checks
    FTF = [x for x in ["ft_s0", "ft_s1", "ft_s2"] if load(RES, x) is not None]
    FTC = [x for x in ["ft_s0_copy", "ft_s1_copy", "ft_s2_copy"] if load(RES, x) is not None]
    if FTF:
        ft = head_mean("RMSE", FTF)
        cmp_ = [("head on ensemble", h), (f"fine-tuned ({len(FTF)} run(s))", ft)]
        if load(RES, "h1ftR_s0_copy") is not None:
            cmp_.append(("head retrained on fine-tuned", load(RES, "h1ftR_s0_copy")["RMSE"]))
        P("\n## Fine-tuned model 1 against the head: per ROI, leave one ROI out, cloud strata, error thirds (group (c), relative RMSE change vs ensemble)\n")
        P("| ROI | n | ensemble | " + " | ".join(l for l, _ in cmp_) + " |")
        P("|---|---|---|" + "---|" * len(cmp_))
        for g in sorted(set(roi[c].tolist())):
            k = c & (roi == g)
            P(f"| {g} | {k.sum()} | {ens['RMSE'][k].mean():.4f} | " +
              " | ".join(f"{(v[k].mean() / ens['RMSE'][k].mean() - 1) * 100:+.1f}%" for _, v in cmp_) + " |")
        for lab, v in cmp_:
            rr = [(v[c & (roi != g)].mean() / ens["RMSE"][c & (roi != g)].mean() - 1) * 100 for g in sorted(set(roi[c].tolist()))]
            nw = sum(v[c & (roi == g)].mean() > ens["RMSE"][c & (roi == g)].mean() for g in sorted(set(roi[c].tolist())))
            P(f"\n{lab}: leave-one-ROI-out change {min(rr):+.1f}% to {max(rr):+.1f}%; ROIs worse than ensemble: {nw}")
        P("\n| stratum (group (c)) | " + " | ".join(l for l, _ in cmp_) + " |")
        P("|---|" + "---|" * len(cmp_))
        for lab, x, edges in [("cloud fraction", cov, [0, 0.1, 0.3, 0.6, 1.0]),
                              ("offset part of ensemble error", f["ens_off"], list(np.quantile(f["ens_off"][c], [0, 1 / 3, 2 / 3, 1])))]:
            for lo, hi in zip(edges[:-1], edges[1:]):
                k = c & (x > lo if lo > 0 or lab == "cloud fraction" else x >= lo) & (x <= hi)
                P(f"| {lab} ({lo:.3g}, {hi:.3g}] n={k.sum()} | " + " | ".join(
                    f"{(v[k].mean() / ens['RMSE'][k].mean() - 1) * 100:+.1f}% ({(v[k] < ens['RMSE'][k]).mean() * 100:.0f}%)" for _, v in cmp_) + " |")
        if FTC:
            ftc = head_mean("RMSE", FTC)
            a_, b_ = ens["identical"], ens["clear_input"] & ~ens["identical"]
            P("\nFull protocol, fine-tuned with the clear-input rule: all {:.4f}, (a) {:.4f}, (b) {:.4f}, (c) {:.4f}".format(
                ftc.mean(), ftc[a_].mean(), ftc[b_].mean(), ftc[c].mean()))
            P("Fine-tuned without the rule: all {:.4f}, (a) {:.4f}, (b) {:.4f}, (c) {:.4f}".format(
                ft.mean(), ft[a_].mean(), ft[b_].mean(), ft[c].mean()))
        for k2 in ["MAE", "PSNR", "SSIM", "SAM"]:
            P(f"fine-tuned {k2} in (c): {head_mean(k2, FTF)[c].mean():.4f}")

    # ---- where the head helps / hurts
    P("\n## Relative RMSE change (head on ensemble vs ensemble) by patch property, group (c)\n")
    names = {"ens_rmse": "ensemble RMSE", "ens_off": "offset part of the ensemble error",
             "bright": "target brightness (mean reflectance)", "texture": "target texture (mean gradient)",
             "ndvi": "target NDVI", "snow": "snow fraction (NDSI > 0.4)", "cov": "cloud fraction of least cloudy input"}
    feats = {**{k: f[k] for k in names if k in f}, "cov": cov}
    P("| property | Spearman rho with relative change | p | tercile 1 | tercile 2 | tercile 3 |")
    P("|---|---|---|---|---|---|")
    for k, lab in names.items():
        x = feats[k][c]
        rho, pv = spearmanr(x, rel[c])
        qs = np.quantile(x, [1 / 3, 2 / 3])
        bins = [(-np.inf, qs[0]), (qs[0], qs[1]), (qs[1], np.inf)]
        if qs[0] == qs[1]:  # many ties (snow): none / some / more than 10%
            bins = [(-np.inf, 0), (0, 0.1), (0.1, np.inf)]
        cells = []
        for lo, hi in bins:
            k2 = (x > lo) & (x <= hi)
            cells.append(f"{(h[c][k2].mean() / ens['RMSE'][c][k2].mean() - 1) * 100:+.1f}% (≤{min(hi, x.max()):.3g}, n={k2.sum()})")
        P(f"| {lab} | {rho:+.2f} | {pv:.1e} | " + " | ".join(cells) + " |")
    off_share = (f["ens_off"] / np.maximum(f["ens_rmse"], 1e-9)) ** 2
    P(f"\nShare of the ensemble's MSE that is a per-band patch offset, group (c): median {np.median(off_share[c]):.2f}")
    P("\n## The two ROIs where the head is worse, against the other ten (group (c), medians)\n")
    P("| ROI | n | relative change | ensemble RMSE | offset share of MSE | brightness | NDVI | snow | texture |")
    P("|---|---|---|---|---|---|---|---|---|")
    rois = sorted(set(roi[c].tolist()))
    worse = [g for g in rois if h[c & (roi == g)].mean() > ens["RMSE"][c & (roi == g)].mean()]
    groups = [(g, c & (roi == g)) for g in worse] + [("other ROIs", c & ~np.isin(roi, worse))]
    for g, k in groups:
        P(f"| {g} | {k.sum()} | {(h[k].mean() / ens['RMSE'][k].mean() - 1) * 100:+.1f}% | {np.median(f['ens_rmse'][k]):.4f} | "
          f"{np.median(off_share[k]):.2f} | {np.median(f['bright'][k]):.3f} | {np.median(f['ndvi'][k]):.2f} | "
          f"{np.median(f['snow'][k]):.2f} | {np.median(f['texture'][k]):.4f} |")

    # ---- SSIM and NDVI from the extra metrics
    X = os.path.join(RES, "extra")
    ex = {n: dict(np.load(os.path.join(X, n + ".npz"))) for n in
          ["ens", "h1ens_s0_copy", "h1ens_s1_copy", "h1ens_s2_copy", "ft_s0", "h1ssimens_s0_copy", "cb_histmatch"]
          if os.path.exists(os.path.join(X, n + ".npz"))}
    if "ens" in ex:
        P("\n## SSIM terms and NDVI error, group (c) (mean over patches; head averaged over runs)\n")
        P("| method | SSIM | luminance term | contrast-structure term | NDVI MAE | NDVI bias | offset RMSE |")
        P("|---|---|---|---|---|---|---|")
        hs = [n for n in HEAD if n in ex]
        rows = [("Ensemble", ["ens"], "ens"), ("Proposed (head on ensemble)", hs, HEAD[0]),
                ("model 1 fine-tuned (run 1)", ["ft_s0"], "ft_s0"), ("head with SSIM loss (run 1)", ["h1ssimens_s0_copy"], "h1ssimens_s0_copy"),
                ("histogram matching", ["cb_histmatch"], "cb_histmatch")]
        for lab, ns, pp in rows:
            ns = [n for n in ns if n in ex]
            if not ns:
                continue
            ss = np.mean([load(X, n)["SSIM"][c] for n in ns], 0) if all(load(X, n) is not None for n in ns) else np.full(c.sum(), np.nan)
            v = {k: np.mean([ex[n][k][c] for n in ns], 0) for k in ex[ns[0]]}
            P(f"| {lab} | {ss.mean():.4f} | {v['ssim_l'].mean():.4f} | {v['ssim_cs'].mean():.4f} | {v['ndvi_mae'].mean():.4f} | "
              f"{v['ndvi_bias'].mean():+.4f} | {v['off_rmse'].mean():.4f} |")
        if hs:
            d = np.mean([ex[n]["ndvi_mae"][c] for n in hs], 0) - ex["ens"]["ndvi_mae"][c]
            (lo, hi), _ = boot_ci(d, roi[c])
            P(f"\nNDVI MAE, proposed minus ensemble: {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], "
              f"{d.mean() / ex['ens']['ndvi_mae'][c].mean() * 100:+.1f}%, lower on {(d < 0).mean() * 100:.0f}% of patches")
            dss = np.mean([load(X, n)["SSIM"][c] for n in hs], 0) - load(X, "ens")["SSIM"][c]
            tx = f["texture"][c]
            qs = np.quantile(tx, [1 / 3, 2 / 3])
            P("\nSSIM change (proposed minus ensemble) by target texture tercile: " + ", ".join(
                f"{dss[(tx > lo) & (tx <= hi)].mean():+.4f}" for lo, hi in [(-np.inf, qs[0]), (qs[0], qs[1]), (qs[1], np.inf)]))
            for k in ["ssim_l", "ssim_cs"]:
                dk = np.mean([ex[n][k][c] for n in hs], 0) - ex["ens"][k][c]
                P(f"{k} change: {dk.mean():+.4f}, higher on {(dk > 0).mean() * 100:.0f}% of patches")

    # ---- ensemble spread as an error indicator
    sp = []
    for reg in REGIONS:
        from patch_cache import find_cache
        sp.append(np.load(os.path.join(find_cache("../patch_cache", "test", reg), "unc_pred_ens_spread.npy")))
    sp = np.concatenate(sp)
    if len(sp) == len(c):
        P("\n## Ensemble spread (per patch) as an error indicator, group (c)\n")
        P(f"Spearman rho, spread vs ensemble RMSE: {spearmanr(sp[c], ens['RMSE'][c])[0]:.2f}; "
          f"spread vs proposed RMSE: {spearmanr(sp[c], h[c])[0]:.2f}")
    s = "\n".join(out)
    open(os.path.join(RES, "reviewer.md"), "w", encoding="utf-8").write(s + "\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(s)


if __name__ == "__main__":
    main()
