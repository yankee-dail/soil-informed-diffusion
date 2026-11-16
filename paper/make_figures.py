"""Figures of the paper, from the committed per-patch results and the patch caches. Drawn with
Pillow only (no matplotlib in this environment).

    .venv/Scripts/python.exe paper/make_figures.py            # all three -> paper/figures/
    .venv/Scripts/python.exe paper/make_figures.py 1 2        # only the ones that need no model

1: pipeline diagram. 2: RMSE on target-absent patches per test ROI (strongest baseline against the method).
3: examples (inputs, UnCRtainTS ensemble, method, target); runs the head (seed 2) on four patches.
"""
from __future__ import annotations

import os, sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results_diffusion", "final")
OUT = os.path.join(ROOT, "paper", "figures")
REGIONS = ["america", "africa", "asiaEast", "asiaWest", "europa"]
NAMES = {"america": "America", "africa": "Africa", "asiaEast": "Asia East", "asiaWest": "Asia West", "europa": "Europe"}
INK, GREY, BASE_C, OURS_C = (26, 26, 26), (90, 90, 90), (140, 140, 140), (31, 95, 168)
W = 2520            # 6.3 in at 400 dpi
PT = 400 / 72       # pixels per point
FONTS = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts")


def font(pt, style=""):
    name = {"": "times.ttf", "b": "timesbd.ttf", "i": "timesi.ttf"}[style]
    return ImageFont.truetype(os.path.join(FONTS, name), int(round(pt * PT)))


def load(name):
    return dict(np.load(os.path.join(RES, name + ".per_patch.npz")))


def text_c(d, xy, s, f, fill=INK, anchor="mm", spacing=1.25):
    """Multi-line text centred on xy."""
    lines = s.split("\n")
    h = f.size * spacing
    y0 = xy[1] - h * (len(lines) - 1) / 2
    for k, line in enumerate(lines):
        d.text((xy[0], y0 + k * h), line, font=f, fill=fill, anchor=anchor)


def arrow(d, p, q, w=4, head=26):
    d.line([p, q], fill=INK, width=w)
    v = np.array(q, float) - np.array(p, float)
    v /= np.linalg.norm(v)
    n = np.array([-v[1], v[0]])
    tip = np.array(q, float)
    d.polygon([tuple(tip), tuple(tip - head * v + head * 0.38 * n), tuple(tip - head * v - head * 0.38 * n)], fill=INK)


def save(im, name):
    im.save(os.path.join(OUT, name), dpi=(400, 400))


def fig_pipeline():
    H = 1080
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    f, fb, fs = font(7.5), font(9, "b"), font(7)

    def box(x, y, w, h, s, fc, fnt=f):
        d.rounded_rectangle([x, y, x + w, y + h], radius=22, fill=fc, outline=INK, width=3)
        text_c(d, (x + w / 2, y + h / 2), s, fnt)
        return x, y, w, h

    bw, bh = 520, 270
    xs = [30, 720, 1370, 1975]
    y1, y2 = 150, 720
    box(xs[0], y1 - 70, bw, bh + 140, "Inputs\n3 Sentinel-2 dates (13 bands)\n3 Sentinel-1 dates (2 bands)\ncloud and shadow masks", (242, 242, 242))
    box(xs[0], y2, bw, bh, "s2cloudless masks\nof the 3 input dates\n(recomputed)", (242, 242, 242))
    box(xs[1], y1, bw - 40, bh, "UnCRtainTS\n5 pretrained models\n(frozen), mean", (227, 227, 227))
    box(xs[2], y1, bw - 40, bh, "Correction head\nU-Net, 6.7 M parameters\n(trained)", (207, 224, 243))
    box(xs[3], y1, bw - 5, bh, "Corrected image\nclip(B + μ + σ·Z, 0, 1)", (255, 255, 255))
    box(xs[2], y2, bw - 40, bh, "Copy rule\nan input date with\nzero cloud cover?", (251, 233, 201))
    box(xs[3], y2, bw - 5, bh, "Output", (255, 255, 255), fb)
    ym = y1 + bh / 2
    arrow(d, (xs[0] + bw, ym), (xs[1], ym))
    arrow(d, (xs[1] + bw - 40, ym), (xs[2], ym))
    d.text(((xs[1] + bw - 40 + xs[2]) / 2, ym - 14), "B", font=font(8, "i"), fill=INK, anchor="ms")
    arrow(d, (xs[2] + bw - 40, ym), (xs[3], ym))
    d.text(((xs[2] + bw - 40 + xs[3]) / 2, ym - 14), "Z", font=font(8, "i"), fill=INK, anchor="ms")
    # the inputs also feed the head: a line over the top
    xa, xb, yt = xs[0] + bw / 2, xs[2] + (bw - 40) / 2, 40
    d.line([(xa, y1 - 70), (xa, yt), (xb, yt)], fill=INK, width=4)
    arrow(d, (xb, yt), (xb, y1))
    d.text(((xa + xb) / 2 + 120, yt + 14), "input dates, masks, coverage", font=fs, fill=GREY, anchor="ma")
    ym2 = y2 + bh / 2
    arrow(d, (xs[0] + bw, ym2), (xs[2], ym2))
    xo = xs[3] + (bw - 5) / 2
    arrow(d, (xo, y1 + bh), (xo, y2))
    d.text((xo + 24, (y1 + bh + y2) / 2), "no", font=f, fill=INK, anchor="lm")
    arrow(d, (xs[2] + bw - 40, ym2), (xs[3], ym2))
    d.text(((xs[2] + bw - 40 + xs[3]) / 2, ym2 - 14), "yes", font=f, fill=INK, anchor="ms")
    d.text(((xs[2] + bw - 40 + xs[3]) / 2, ym2 + 16), "copy it", font=font(6.5), fill=GREY, anchor="ma")
    save(im, "fig1_pipeline.png")


def fig_roi():
    b = load("ens_copy")
    ours = np.mean([load(f"h1ens_s{s}_copy")["RMSE"] for s in range(3)], axis=0)
    cloudy = ~b["identical"]
    rows = []
    for reg in REGIONS:
        for roi in dict.fromkeys(b["roi"][b["region"] == reg].tolist()):
            m = (b["region"] == reg) & (b["roi"] == roi) & cloudy
            rows.append((NAMES[reg], roi.replace("ROIs", "").replace("_", "/"), b["RMSE"][m].mean(), ours[m].mean(), int(m.sum())))
    H = 1060
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    f, fsm = font(8), font(6.5)
    L, R, T, B = 250, W - 20, 120, H - 190
    ymax = 0.09
    Y = lambda v: B - (B - T) * v / ymax
    for v in np.arange(0, ymax + 1e-9, 0.02):
        d.line([(L, Y(v)), (R, Y(v))], fill=(205, 205, 205) if v else INK, width=2 if v else 3)
        d.text((L - 16, Y(v)), f"{v:.2f}", font=f, fill=INK, anchor="rm")
    d.line([(L, T), (L, B)], fill=INK, width=3)
    lab = Image.new("RGBA", (900, 60), (255, 255, 255, 0))
    ImageDraw.Draw(lab).text((450, 30), "RMSE on target-absent patches", font=f, fill=INK, anchor="mm")
    lab = lab.rotate(90, expand=True)
    im.paste(lab, (30, int((T + B) / 2 - lab.size[1] / 2)), lab)
    step = (R - L) / len(rows)
    bw = step * 0.36
    for i, (reg, roi, vb, vo, n) in enumerate(rows):
        xc = L + step * (i + 0.5)
        d.rectangle([xc - bw, Y(vb), xc, B], fill=BASE_C)
        d.rectangle([xc, Y(vo), xc + bw, B], fill=OURS_C)
        d.text((xc, Y(max(vb, vo)) - 10), f"n={n}", font=fsm, fill=GREY, anchor="ms")
        d.text((xc, B + 16), reg, font=fsm, fill=INK, anchor="ma")
        d.text((xc, B + 16 + fsm.size * 1.2), roi, font=fsm, fill=INK, anchor="ma")
    # legend
    x, y, s = L + 30, 40, 34
    d.rectangle([x, y, x + s, y + s], fill=BASE_C)
    d.text((x + s + 14, y + s / 2), "UnCRtainTS ensemble + copy rule", font=f, fill=INK, anchor="lm")
    x += 900
    d.rectangle([x, y, x + s, y + s], fill=OURS_C)
    d.text((x + s + 14, y + s / 2), "Proposed", font=f, fill=INK, anchor="lm")
    save(im, "fig2_per_roi.png")


def fig_examples():
    os.chdir(os.path.join(ROOT, "diffusion"))
    sys.path[:0] = [os.path.join(ROOT, "diffusion"), os.path.join(ROOT, "sen12mscrts"), ROOT]
    os.environ.update(DIFF_CKPT="runs/uncs_terrain_america-africa-asiaEast_seed2/best.pt", DIFF_TERRAIN="terrain_cache",
                      DIFF_COPY_CLEAR="0")
    from torch.utils.data import default_collate
    from patch_cache import find_cache, CachedDataset
    import my_adapter

    b, o = load("ens_copy"), load("h1ens_s2_copy")
    gain = b["RMSE"] - o["RMSE"]
    hard = ~b["identical"] & ~b["clear_input"]
    start = {r: int(np.argmax(b["region"] == r)) for r in REGIONS}

    def pick(mask, q):
        idx = np.where(mask)[0]
        return int(idx[np.argsort(gain[idx])[int(round(q * (len(idx) - 1)))]])

    # the median-gain patch of three regions, and a failure: the 5th percentile of gain overall
    picks = [("Europe", pick(hard & (b["region"] == "europa"), 0.5)),
             ("Africa", pick(hard & (b["region"] == "africa"), 0.5)),
             ("Asia East", pick(hard & (b["region"] == "asiaEast"), 0.5)),
             ("Failure case", pick(hard, 0.05))]
    cols = ["Input, date 1", "Input, date 2", "Input, date 3", "UnCRtainTS ensemble", "Proposed", "Target"]
    left, top, gap, rowgap = 80, 70, 14, 62
    cell = (W - left - gap * 5) // 6
    H = top + len(picks) * (cell + rowgap)
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    f, fsm = font(7.5), font(7)
    for c, name in enumerate(cols):
        d.text((left + c * (cell + gap) + cell / 2, top - 14), name, font=f, fill=INK, anchor="ms")
    for r, (name, g) in enumerate(picks):
        reg = str(b["region"][g])
        i = g - start[reg]
        ds = CachedDataset(find_cache("../patch_cache", "test", reg), protocol="official", base="unc_pred_ens.npy", s2c=True)
        batch = default_collate([ds[i]])
        pred = np.asarray(my_adapter.predict(batch))[0]
        tgt = batch["target"]["S2"][0][0].numpy()
        base = np.asarray(batch["input"]["base"][0], dtype=np.float32)

        def rm(a):
            return float(np.sqrt(np.mean((a - tgt) ** 2)))

        assert abs(rm(pred) - o["RMSE"][g]) < 2e-3, (rm(pred), o["RMSE"][g])
        imgs = [batch["input"]["S2"][t][0].numpy() for t in range(3)] + [base, pred, tgt]
        hi = float(np.percentile(tgt[[3, 2, 1]], 99.5)) * 1.15
        y = top + r * (cell + rowgap)
        for c, a in enumerate(imgs):
            rgb = (np.clip(a[[3, 2, 1]].transpose(1, 2, 0) / hi, 0, 1) * 255).astype(np.uint8)
            x = left + c * (cell + gap)
            im.paste(Image.fromarray(rgb).resize((cell, cell), Image.NEAREST), (x, y))
            d.rectangle([x, y, x + cell - 1, y + cell - 1], outline=INK, width=1)
            if c in (3, 4):
                d.text((x + cell / 2, y + cell + 8), f"RMSE {rm(a):.3f}", font=fsm, fill=INK, anchor="ma")
        lab = Image.new("RGBA", (cell, 60), (255, 255, 255, 0))
        ImageDraw.Draw(lab).text((cell / 2, 30), name, font=f, fill=INK, anchor="mm")
        lab = lab.rotate(90, expand=True)
        im.paste(lab, (8, y), lab)
        print(name, reg, b["roi"][g], "index", i, "base", round(rm(base), 4), "ours", round(rm(pred), 4))
    save(im, "fig3_examples.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    which = sys.argv[1:] or ["1", "2", "3"]
    if "1" in which:
        fig_pipeline()
    if "2" in which:
        fig_roi()
    if "3" in which:
        fig_examples()
