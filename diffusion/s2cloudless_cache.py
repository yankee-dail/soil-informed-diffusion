"""Our own s2cloudless cloud masks of the cached input frames.

Runs the detector exactly as the UnCRtainTS loader does for cloud_masks="s2cloudless_mask"
(S2PixelCloudDetector(threshold=0.4, all_bands=True, average_over=4, dilation_size=2) on the 13
bands / 10000; the cache holds them as clip(img, 0, 10000) / 10000) and writes into each cache:

  masks_s2c.npy     (N, T, H, W) uint8, one row per cache row (failed rows included, all ones)
  coverage_s2c.npy  (N, T) float32, mean of each mask (the loader's coverage)

Why: the official test target is the date of lowest s2cloudless coverage among all 30, ties going to
the earliest, and the inputs are the first T dates. So whenever an input frame has s2cloudless
coverage 0, the target IS that frame. Our cloud_cloudshadow masks do not see this (they still flag
~10% of those frames), so the model needs the s2cloudless masks to know when to leave a frame alone.
Computing them ourselves (instead of reading the authors' precomputed statistics) keeps the method
self-contained; check_official() compares the two on caches that have coverage_official.npy.

    python s2cloudless_cache.py ../patch_cache            # every cache under the folder
    python s2cloudless_cache.py ../patch_cache/test_america_t3_cloud_cloudshadow_mask_n508
"""
from __future__ import annotations

import argparse, glob, json, os, sys, time
from multiprocessing import Pool

import numpy as np

_det = None


def _detector():
    global _det
    if _det is None:
        from s2cloudless import S2PixelCloudDetector
        _det = S2PixelCloudDetector(threshold=0.4, all_bands=True, average_over=4, dilation_size=2)
    return _det


class GpuForest:
    """The s2cloudless LightGBM booster evaluated on the GPU: every tree walked in parallel for every
    pixel, splits compared in float64 like LightGBM (features float32 -> double, threshold double,
    '<=' goes left; the model has no missing-value branches), leaf values summed in tree order,
    then the sigmoid. The mask is then made by the detector's own get_mask_from_prob."""

    def __init__(self, booster, device="cuda"):
        import torch
        m = booster.dump_model()
        assert m["objective"].startswith("binary sigmoid:1") and m["num_tree_per_iteration"] == 1, m["objective"]
        feat, thr, left, right, leaf, val, roots = [], [], [], [], [], [], []

        def add(n):
            k = len(feat)
            feat.append(0); thr.append(0.0); left.append(k); right.append(k); leaf.append(True); val.append(0.0)
            if "leaf_value" in n:
                val[k] = n["leaf_value"]
                return k
            assert n["decision_type"] == "<=" and n["missing_type"] == "None", n
            leaf[k] = False
            feat[k], thr[k] = n["split_feature"], n["threshold"]
            left[k] = add(n["left_child"])
            right[k] = add(n["right_child"])
            return k

        for t in m["tree_info"]:
            roots.append(add(t["tree_structure"]))
        # features are float32, so x <= t (in double) is x <= the largest float32 not above t:
        # comparing in float32 against that is exact and cheaper
        t64 = np.asarray(thr, dtype=np.float64)
        t32 = t64.astype(np.float32)
        over = t32.astype(np.float64) > t64
        t32[over] = np.nextafter(t32[over], np.float32(-np.inf))
        T = lambda x, dt: torch.tensor(x, dtype=dt, device=device)
        self.feat, self.thr = T(feat, torch.int64), torch.as_tensor(t32, device=device)
        self.left, self.right, self.leaf = T(left, torch.int64), T(right, torch.int64), T(leaf, torch.bool)
        self.val, self.roots = T(val, torch.float64), T(roots, torch.int64)
        self.device, self.torch = device, torch

    def proba(self, X):
        """X: (P, F) float32 numpy -> (P,) float32 cloud probability. Only the (pixel, tree) pairs
        still at an internal node are stepped, so the cost follows the mean depth, not the max."""
        torch = self.torch
        X = torch.as_tensor(np.ascontiguousarray(X, dtype=np.float32), device=self.device)
        P, K = X.shape[0], self.roots.numel()
        idx = self.roots.repeat(P)                      # (P*K,): pixel-major, tree-minor
        active = torch.arange(P * K, device=self.device)
        while active.numel():
            node = idx[active]
            keep = ~self.leaf[node]
            active, node = active[keep], node[keep]
            if not active.numel():
                break
            go_left = X[active // K, self.feat[node]] <= self.thr[node]
            idx[active] = torch.where(go_left, self.left[node], self.right[node])
        v = self.val[idx].view(P, K)
        score = torch.zeros(P, dtype=torch.float64, device=self.device)
        for t in range(K):  # tree order, as LightGBM accumulates
            score += v[:, t]
        return (1.0 / (1.0 + torch.exp(-score))).float().cpu().numpy()


_forest = None


def _masks(frames, device="cpu"):
    """frames: (T, 13, H, W) in [0, 1] -> (T, H, W) uint8, as get_cloud_map(..., 's2cloudless_mask')."""
    global _forest
    frames = np.asarray(frames, dtype=np.float32)
    out = np.ones((frames.shape[0],) + frames.shape[2:], dtype=np.uint8)
    det = _detector()
    for t, img in enumerate(frames):
        if img.mean() < 1e-9 and img.std() < 1e-9:  # blank frame: the loader defaults to cloudy
            continue
        x = np.moveaxis(img, 0, -1)[None]
        if device == "cpu":
            out[t] = det.get_cloud_masks(x)[0].astype(np.uint8)
            continue
        if _forest is None:
            _forest = GpuForest(det.classifier.classifier, device)
        from s2cloudless.cloud_detector import MODEL_BAND_IDS
        sel = x[..., MODEL_BAND_IDS]
        prob = _forest.proba(sel.reshape(-1, sel.shape[-1])).reshape(sel.shape[:-1])
        out[t] = det.get_mask_from_prob(prob)[0].astype(np.uint8)
    return out


def _job(args):
    root, rows = args
    s2 = np.load(os.path.join(root, "s2.npy"), mmap_mode="r")
    return rows, np.stack([_masks(s2[i]) for i in rows])


def build(root, workers=4, chunk=16, device="cpu"):
    out_m, out_c = os.path.join(root, "masks_s2c.npy"), os.path.join(root, "coverage_s2c.npy")
    if os.path.exists(out_c):
        print(f"{root}: done already")
        return
    s2 = np.load(os.path.join(root, "s2.npy"), mmap_mode="r")
    N, T, _, H, W = s2.shape
    tmp = out_m + ".part"
    masks = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(N, T, H, W))
    jobs = [(root, list(range(i, min(i + chunk, N)))) for i in range(0, N, chunk)]
    t0, n = time.time(), 0
    if device != "cpu":
        for i in range(N):
            masks[i] = _masks(s2[i], device)
            if (i + 1) % 100 == 0 or i + 1 == N:
                print(f"  {os.path.basename(root)}: {i + 1}/{N}  {time.time() - t0:.0f}s", flush=True)
    else:
        with Pool(workers) as pool:
          for rows, m in pool.imap_unordered(_job, jobs):
              masks[rows[0]:rows[-1] + 1] = m
              n += len(rows)
              if n % (chunk * 4) < chunk or n == N:
                  print(f"  {os.path.basename(root)}: {n}/{N}  {time.time() - t0:.0f}s", flush=True)
    masks.flush()
    cov = masks.reshape(N, T, -1).mean(-1).astype(np.float32)
    del masks
    os.replace(tmp, out_m)
    np.save(out_c, cov)
    check_official(root)


def check_official(root):
    """Agreement with the authors' precomputed s2cloudless input coverage, where the cache has it."""
    p = os.path.join(root, "coverage_official.npy")
    if not os.path.exists(p):
        return
    meta = json.load(open(os.path.join(root, "meta.json")))
    bad = set(meta.get("failed", []))
    idx = [i for i in range(meta["n"]) if i not in bad]
    ours, off = np.load(os.path.join(root, "coverage_s2c.npy"))[idx], np.load(p)
    z_o, z_s = off <= 0, ours <= 0
    print(f"  {os.path.basename(root)}: |ours - official| mean {np.abs(ours - off).mean():.4f}, "
          f"max {np.abs(ours - off).max():.3f}; zero-cover frames official {z_o.sum()}, ours {z_s.sum()}, "
          f"both {(z_o & z_s).sum()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="cache folders, or a folder of caches")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check", action="store_true", help="only compare with the official coverage")
    ap.add_argument("--device", default="cpu", help="cpu (LightGBM) or cuda (the same trees on the GPU)")
    a = ap.parse_args()
    roots = []
    for p in a.paths:
        roots += [p] if os.path.exists(os.path.join(p, "meta.json")) else sorted(
            d for d in glob.glob(os.path.join(p, "*")) if os.path.exists(os.path.join(d, "meta.json")))
    for r in roots:
        if a.check:
            check_official(r)
        else:
            print(f"== {r}", flush=True)
            build(r, a.workers, device=a.device)
    sys.exit(0)
