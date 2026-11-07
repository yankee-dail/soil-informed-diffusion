"""Add the official UnCRtainTS test protocol to an existing test (or val) patch cache.

The official test (UnCRtainTS test_reconstruct.py, fixed sampler, precomputed statistics) takes as
inputs the first T dates of each patch's series and as target the date with the lowest s2cloudless
cloud coverage of all 30. Our caches were built with the same inputs but a target chosen by
cloud_cloudshadow_mask, so only the target (and the baseline's choice of least cloudy input)
differs. This script reads the official per-date s2cloudless coverage (the precomputed
generic_<T>_test_<region>_s2cloudless_mask file, converted to JSON), checks that the cached inputs
are the official ones, reads the official target image of each patch and writes, into the cache:

  target_official.npy    (n, 13, H, W) float16, the official target
  coverage_official.npy  (n, T) float32, s2cloudless coverage of the input frames (for least_cloudy)
  official.json          per patch: official target date index, and checks

CachedDataset(root, protocol="official") then serves these. The model's own inputs (frames, masks,
its own coverage) are unchanged.

    python official_protocol.py --region america --stats D:/data/uncrtaints_precomputed_json
"""
from __future__ import annotations

import argparse, glob, json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = re.compile(r"(ROIs\d+)_(\d+)_ImgNo_(\d+)_[\d-]+_patch_(\d+)")


def key_and_date(path):
    m = KEY.search(os.path.basename(path.replace("\\", "/")))
    if not m:
        raise ValueError(f"cannot parse {path}")
    return (m.group(1), m.group(2), m.group(4)), int(m.group(3))


def official_target(coverage):
    # exactly as UnCRtainTS fixed_sampler: coverage list -> np.argsort -> first index
    return int(np.argsort([float(c[0]) if isinstance(c, list) else float(c) for c in coverage])[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--stats", default="D:/data/uncrtaints_precomputed_json")
    ap.add_argument("--data_root", default="D:/data/SEN12MSCRTS")
    ap.add_argument("--cache_dir", default=os.path.join(HERE, "..", "patch_cache"))
    ap.add_argument("--input_t", type=int, default=3)
    ap.add_argument("--repo", default=os.path.join(HERE, "..", "~", "UnCRtainTS"))
    a = ap.parse_args()

    os.environ["UNCRTAINTS_REPO"] = os.path.abspath(a.repo)
    sys.path.insert(0, os.path.join(HERE, "..", "sen12mscrts"))
    import uncrtaints_dataLoader as L

    root = glob.glob(os.path.join(a.cache_dir, f"{a.split}_{a.region}_t{a.input_t}_*"))
    if len(root) != 1:
        raise SystemExit(f"expected one {a.split} cache for {a.region}, found {root}")
    root = root[0]
    meta = json.load(open(os.path.join(root, "meta.json")))
    paths = json.load(open(os.path.join(root, "paths.json")))
    n, T = meta["n"], a.input_t

    # per-region file if published, else the all-regions one (keys are matched by tile and patch)
    gf = os.path.join(a.stats, f"generic_{T}_{a.split}_{a.region}_s2cloudless_mask.json")
    if not os.path.exists(gf):
        gf = os.path.join(a.stats, f"generic_{T}_{a.split}_all_s2cloudless_mask.json")
    gen = json.load(open(gf))
    by_key = {}
    for e in gen.values():
        k, _ = key_and_date(e["paths"]["S2"][0])
        by_key[k] = e
    # the explicit pairs file (all regions) is a second, independent statement of the targets
    pairs = {}
    pf = os.path.join(a.stats, f"{T}_{a.split}_s2cloudless_mask.json")
    if os.path.exists(pf):
        for e in json.load(open(pf)).values():
            k, _ = key_and_date(e["paths"]["input"]["S2"][0])
            pairs[k] = int(e["target"])
    print(f"{a.split} {a.region}: cache {root} n={n}; official entries {len(by_key)} ({os.path.basename(gf)}); "
          f"explicit pairs (all regions) {len(pairs)}")

    tgt = np.lib.format.open_memmap(os.path.join(root, "target_official.npy.part"), mode="w+",
                                    dtype=np.float16, shape=(n, meta["C"], meta["H"], meta["W"]))
    cov = np.zeros((n, T), np.float32)
    old_tgt = np.load(os.path.join(root, "target.npy"), mmap_mode="r")
    rows, bad_inputs, pair_mismatch, missing = [], 0, 0, 0
    for i in range(n):
        p = paths[i]
        if not p:                    # sample the cache build could not read
            rows.append(None); missing += 1
            continue
        keys_dates = [key_and_date(x) for x in p]
        k = keys_dates[0][0]
        e = by_key.get(k)
        if e is None:
            rows.append(None); missing += 1
            continue
        off_dates = [key_and_date(x)[1] for x in e["paths"]["S2"][:T]]
        if [d for _, d in keys_dates] != off_dates:
            bad_inputs += 1
        t = official_target(e["coverage"])
        if k in pairs and pairs[k] != t:
            pair_mismatch += 1
        cov[i] = [float(c[0]) if isinstance(c, list) else float(c) for c in e["coverage"][:T]]
        roi, tile, patch = k
        f = glob.glob(os.path.join(a.data_root, roi, tile, "S2", str(t), f"s2_{roi}_{tile}_ImgNo_{t}_*_patch_{patch}.tif"))
        if len(f) != 1:
            raise SystemExit(f"target image for {k} date {t} not found under {a.data_root}: {f}")
        img = L.process_MS(L.read_img(L.read_tif(f[0])), "default")
        tgt[i] = img.astype(np.float16)
        same_as_ours = bool(np.abs(tgt[i].astype(np.float32) - old_tgt[i].astype(np.float32)).max() < 1e-3)
        rows.append({"key": "/".join(k), "target": t, "target_in_inputs": t < T,
                     "target_cov_s2cloudless": float(np.asarray(e["coverage"][t]).ravel()[0]),
                     "same_target_as_cache": same_as_ours})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{n}", end="\r", flush=True)
    tgt.flush(); del tgt
    os.replace(os.path.join(root, "target_official.npy.part"), os.path.join(root, "target_official.npy"))
    np.save(os.path.join(root, "coverage_official.npy"), cov)
    ok = [r for r in rows if r]
    summary = {"n": n, "matched": len(ok), "missing": missing, "inputs_differ": bad_inputs,
               "explicit_pair_mismatch": pair_mismatch,
               "same_target_as_cache": sum(r["same_target_as_cache"] for r in ok),
               "target_in_inputs": sum(r["target_in_inputs"] for r in ok),
               "target_cov_s2cloudless_mean": float(np.mean([r["target_cov_s2cloudless"] for r in ok]))}
    json.dump({"summary": summary, "rows": rows}, open(os.path.join(root, "official.json"), "w"))
    print()
    print(json.dumps(summary, indent=1))
    if bad_inputs or pair_mismatch:
        print("WARNING: the cached inputs or the targets disagree with the official files; see official.json")


if __name__ == "__main__":
    main()
