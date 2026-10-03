"""Print a Markdown / LaTeX comparison of your results with the published reference values.
usage: python sen12mscrts/compare.py results/least_cloudy.json results/mine.json [--latex]
The 'least_cloudy' row is a REPRODUCTION CHECK: if it deviates from the published numbers by more than
the tolerance, the data pipeline or the metric convention differs and other rows are not comparable."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ["RMSE", "PSNR", "SSIM", "SAM"]
TOL = {"RMSE": 0.003, "SSIM": 0.01, "SAM": 0.5}


def main():
    latex = "--latex" in sys.argv
    files = [f for f in sys.argv[1:] if not f.startswith("--")]
    ref = json.load(open(os.path.join(HERE, "published_reference.json")))
    rows = [(k, v, "published") for k, v in ref["rows"].items()]
    check = None
    for f in files:
        r = json.load(open(f))
        rows.append((r["model"] + f" (ours, n={r['n_samples']})", r["metrics"], "ours"))
        if r["model"] == "least_cloudy":
            check = r["metrics"]
    fmt = lambda v, c: "—" if v is None else (f"{v:.3f}" if c in ("RMSE", "SSIM") else f"{v:.2f}" if c == "PSNR" else f"{v:.3f}")
    if latex:
        print("\\begin{tabular}{lcccc}\\hline Method & RMSE & PSNR & SSIM & SAM \\\\ \\hline")
        for k, m, _ in rows:
            print(k + " & " + " & ".join(fmt(m.get(c), c) for c in COLS) + " \\\\")
        print("\\hline\\end{tabular}")
    else:
        print("| Method | RMSE | PSNR, dB | SSIM | SAM, deg |\n|---|---|---|---|---|")
        for k, m, _ in rows:
            print(f"| {k} | " + " | ".join(fmt(m.get(c), c) for c in COLS) + " |")
    if check:
        pub = ref["rows"]["least_cloudy"]
        bad = [c for c in TOL if abs(check[c] - pub[c]) > TOL[c]]
        print("\nREPRODUCTION CHECK (least_cloudy vs published):", "OK" if not bad else "DEVIATES in " + ", ".join(bad))


if __name__ == "__main__":
    main()
