"""On-disk cache of preprocessed SEN12MS-CR-TS samples.

The UnCRtainTS loader reads several GeoTIFFs and computes cloud masks for every sample, which
keeps the GPU waiting most of each step. This writes each sample once to float16 .npy memmaps
(cloud masks as uint8) and serves the same dict structure back, so build_conditioning works
unchanged. Only the fields the diffusion model uses are kept. Building is resumable: rerun to
fill in what is missing. Caches built before masks were kept get them via add_masks().

    ds = cached(SEN12MSCRTS(...), "patch_cache/train_asiaWest_t3", num_workers=4, crop=128,
                terrain_dir="terrain_cache")
"""
from __future__ import annotations

import json, math, os, sys, time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def _identity(x):
    return x


class _Safe(Dataset):
    """Returns {"error": ...} instead of raising, so one unreadable GeoTIFF (a disk read error,
    a truncated download) skips that sample instead of ending the whole cache build."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        try:
            return self.ds[i]
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {str(exc).splitlines()[0][:300]}"}


def _paths(sample):
    return [str(p) for p in sample["input"].get("S2 path", [])]


class CachedDataset(Dataset):
    """crop: random square crop of every array, taken here so only that window is read from disk.
    terrain: also serve the covariates (added by add_terrain) as inp["terrain"] (4, h, w).
    protocol: "cache" (the target the cache was built with) or "official" (the UnCRtainTS test
    protocol, added by official_protocol.py: s2cloudless-chosen target, and the s2cloudless input
    coverage as inp["coverage_baseline"] for the least_cloudy baseline). The model's own inputs,
    including inp["coverage"], are the same under both."""

    def __init__(self, root, crop=0, terrain=False, protocol="cache", base=False, s2c=False, target_rule="cache"):
        self.root = root
        # s2c: also serve our own s2cloudless masks / coverage of the inputs (s2cloudless_cache.py) as
        # inp["masks_s2c"] / inp["coverage_s2c"]. target_rule "s2c_clear" (training): where an input
        # frame has s2cloudless coverage 0, that frame is the target, as the official test protocol
        # picks it (lowest s2cloudless coverage of all dates, ties to the earliest, inputs = the first
        # dates); otherwise the cached target is kept
        self.s2c = bool(s2c)
        if target_rule not in ("cache", "s2c_clear"):
            raise ValueError(f"unknown target_rule {target_rule}")
        self.target_rule = target_rule
        if (self.s2c or target_rule != "cache") and not os.path.exists(os.path.join(root, "coverage_s2c.npy")):
            raise RuntimeError(f"{root} has no coverage_s2c.npy; run s2cloudless_cache.py first")
        # base: also serve a base prediction (one row per served patch) as inp["base"]; residual
        # models then correct it instead of the least cloudy frame. True = unc_pred.npy (UnCRtainTS
        # model 1, written by unc_headroom.py); a file name picks another, e.g. unc_pred_ens.npy
        # (the 5-model ensemble mean, unc_ensemble.py)
        self.base_file = base if isinstance(base, str) and base else ("unc_pred.npy" if base else "")
        self.base = bool(self.base_file)
        if self.base and not os.path.exists(os.path.join(root, self.base_file)):
            raise RuntimeError(f"{root} has no {self.base_file} (run unc_headroom.py / unc_ensemble.py)")
        if protocol not in ("cache", "official"):
            raise ValueError(f"unknown protocol {protocol}")
        if protocol == "official" and not os.path.exists(os.path.join(root, "target_official.npy")):
            raise RuntimeError(f"{root} has no target_official.npy; run official_protocol.py first")
        self.protocol = protocol
        self.masks = os.path.exists(os.path.join(root, "masks.npy"))
        with open(os.path.join(root, "meta.json")) as f:
            self.meta = json.load(f)
        self.crop = crop
        self.terrain = terrain and os.path.exists(os.path.join(root, "terrain.npy"))
        if terrain and not self.terrain:
            raise RuntimeError(f"{root} has no terrain.npy; build it with add_terrain()")
        # samples the build could not read are left out
        bad = set(self.meta.get("failed", []))
        self.index = [i for i in range(self.meta["n"]) if i not in bad]
        self._arr = None

    @property
    def arr(self):
        # opened lazily in each process: a memmap pickles as its full contents, which Windows
        # DataLoader workers (spawned, so the dataset is pickled to them) cannot take
        if self._arr is None:
            keys = (("s2", "s1", "target", "coverage") + (("terrain",) if self.terrain else ())
                    + (("masks",) if self.masks else ()))
            self._arr = {k: np.load(os.path.join(self.root, f"{k}.npy"), mmap_mode="r") for k in keys}
            if getattr(self, "protocol", "cache") == "official":
                self._arr["target"] = np.load(os.path.join(self.root, "target_official.npy"), mmap_mode="r")
                self._arr["coverage_baseline"] = np.load(os.path.join(self.root, "coverage_official.npy"))
            if getattr(self, "s2c", False) or getattr(self, "target_rule", "cache") != "cache":
                self._arr["masks_s2c"] = np.load(os.path.join(self.root, "masks_s2c.npy"), mmap_mode="r")
                self._arr["coverage_s2c"] = np.load(os.path.join(self.root, "coverage_s2c.npy"))
            if getattr(self, "base", False):
                bf = getattr(self, "base_file", "unc_pred.npy")
                self._arr["base"] = np.load(os.path.join(self.root, bf), mmap_mode="r")
                if len(self._arr["base"]) != len(self.index):
                    raise RuntimeError(f"{self.root}: {bf} has {len(self._arr['base'])} rows, the cache serves {len(self.index)}")
        return self._arr

    def __getstate__(self):
        return {**self.__dict__, "_arr": None}

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        pos, i = i, self.index[i]
        H, W = self.meta["H"], self.meta["W"]
        win = (slice(None), slice(None))
        if self.crop and (H > self.crop or W > self.crop):
            y = int(torch.randint(0, H - self.crop + 1, (1,)))
            x = int(torch.randint(0, W - self.crop + 1, (1,)))
            win = (slice(y, y + self.crop), slice(x, x + self.crop))
        s2 = self.arr["s2"][i][(..., *win)]
        T = s2.shape[0]
        inp = {"S2": [s2[t].astype(np.float32) for t in range(T)],
               "coverage": [float(c) for c in self.arr["coverage"][i]]}
        if "base" in self.arr:
            inp["base"] = self.arr["base"][pos][(..., *win)].astype(np.float32)
        if "coverage_baseline" in self.arr:
            inp["coverage_baseline"] = [float(c) for c in self.arr["coverage_baseline"][i]]
        if self.meta["has_s1"]:
            s1 = self.arr["s1"][i][(..., *win)]
            inp["S1"] = [s1[t].astype(np.float32) for t in range(T)]
        else:
            inp["S1"] = []
        if self.masks:
            m = self.arr["masks"][i][(..., *win)]
            inp["masks"] = [m[t].astype(np.float32) for t in range(T)]
        if self.terrain:
            inp["terrain"] = self.arr["terrain"][i][(..., *win)].astype(np.float32)
        if getattr(self, "s2c", False):
            ms = self.arr["masks_s2c"][i][(..., *win)]
            inp["masks_s2c"] = [ms[t].astype(np.float32) for t in range(T)]
            inp["coverage_s2c"] = [float(c) for c in self.arr["coverage_s2c"][i]]
        paths = self.meta["paths"][i]
        if paths:
            inp["S2 path"] = paths
            inp["coord"] = [0.0] * T  # build_conditioning only checks that the key exists
        target = None
        if getattr(self, "target_rule", "cache") == "s2c_clear":
            clear = np.flatnonzero(self.arr["coverage_s2c"][i] <= 0)
            if len(clear):
                target = inp["S2"][int(clear[0])].copy()
        if target is None:
            target = self.arr["target"][i][(..., *win)].astype(np.float32)
        return {"input": inp, "target": {"S2": [target]}}


def add_terrain(root, terrain_dir):
    """Write terrain.npy (N, 4, H, W): standardised covariates of the full patch + validity flag,
    looked up by the first input frame's path exactly as build_conditioning does."""
    path = os.path.join(root, "terrain.npy")
    if os.path.exists(path):
        return
    from terrain import TerrainCache, _patch_key
    from data import terrain_channels
    with open(os.path.join(root, "meta.json")) as f:
        meta = json.load(f)
    n, H, W = meta["n"], meta["H"], meta["W"]
    tc = TerrainCache(terrain_dir, max_mem_items=1)
    tmp = path + ".part"
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n, 4, H, W))
    missing = 0
    for i, paths in enumerate(meta["paths"]):
        arr = tc.get(_patch_key(paths[0])) if paths else None
        if arr is None:
            out[i] = 0
            missing += 1
        else:
            out[i, :3] = terrain_channels(arr, H, W).numpy()
            out[i, 3] = 1.0
    out.flush()
    del out
    os.replace(tmp, path)
    print(f"patch cache: terrain added to {root} ({missing} of {n} patches without terrain)", flush=True)


def add_masks(root, cloud_masks="cloud_cloudshadow_mask"):
    """Write masks.npy (N, T, H, W) uint8 for a cache built without it. The masks are recomputed
    from the cached frames with the loader's own detector (the frames are the clipped raw values
    / 10000, so * 10000 restores its input up to float16 rounding); the cached coverage, which the
    loader computed from the original masks, checks the result."""
    path = os.path.join(root, "masks.npy")
    if os.path.exists(path):
        return
    if cloud_masks != "cloud_cloudshadow_mask":
        raise RuntimeError(f"add_masks only recomputes cloud_cloudshadow_mask, not {cloud_masks}; "
                           f"delete {root} to rebuild it with masks")
    import uncrtaints_dataLoader as L  # loaded by repo_loader.load_sen12mscrts beforehand
    with open(os.path.join(root, "meta.json")) as f:
        meta = json.load(f)
    s2 = np.load(os.path.join(root, "s2.npy"), mmap_mode="r")
    cov = np.load(os.path.join(root, "coverage.npy"), mmap_mode="r")
    n, T = s2.shape[:2]
    tmp = path + ".part"
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(n, T, meta["H"], meta["W"]))
    t0, dev = time.time(), []
    for i in range(n):
        for t in range(T):
            m = L.get_cloud_map(s2[i, t].astype(np.float32) * 10000.0, cloud_masks)
            out[i, t] = (m > 0.5)
            dev.append(abs(float(out[i, t].mean()) - float(cov[i, t])))
        if (i + 1) % 200 == 0 or i + 1 == n:
            print(f"  masks {i + 1}/{n}  {(time.time() - t0) / (i + 1):.2f}s/sample", flush=True)
    out.flush()
    del out
    dev = np.asarray(dev)
    print(f"patch cache: masks added to {root}; coverage vs loader: mean |diff| {dev.mean():.4f}, "
          f"max {dev.max():.4f}", flush=True)
    if dev.mean() > 0.02:
        raise RuntimeError(f"recomputed masks disagree with the cached coverage ({dev.mean():.3f}); "
                           f"{tmp} kept for inspection")
    os.replace(tmp, path)


def find_cache(cache_dir, split, region, input_t=3, cloud_masks="cloud_cloudshadow_mask"):
    """Path of the finished cache of this split and region, or None. Lets training and evaluation
    run after the raw GeoTIFFs are deleted: the UnCRtainTS loader lists the raw folders when it is
    built, so it must not be constructed when a cache exists. The newest finished one wins."""
    import glob
    hits = []
    for root in glob.glob(os.path.join(cache_dir, f"{split}_{region}_t{input_t}_{cloud_masks}_n*")):
        try:
            with open(os.path.join(root, "meta.json")) as f:
                if json.load(f).get("complete"):
                    hits.append((os.path.getmtime(os.path.join(root, "meta.json")), root))
        except (OSError, ValueError):
            pass
    return max(hits)[1] if hits else None


def _complete(root, n):
    try:
        with open(os.path.join(root, "meta.json")) as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return False
    return meta.get("n") == n and meta.get("complete", False)


def cached(ds, root, num_workers=4, crop=0, terrain_dir=None, cloud_masks="cloud_cloudshadow_mask"):
    """Return a CachedDataset for ds at root, building or finishing the cache first."""
    n = len(ds)
    if _complete(root, n):
        cds = CachedDataset(root)
        # cheap check that the cache belongs to this dataset (same ROIs, same frame choice)
        i0 = cds.index[0] if cds.index else None
        if i0 is not None and cds.meta["paths"][i0] and _paths(ds[i0]) != cds.meta["paths"][i0]:
            raise RuntimeError(f"{root} was built from a different dataset; delete it to rebuild")
        print(f"patch cache: {n} samples from {root}", flush=True)
        return _finish(root, crop, terrain_dir, cloud_masks)

    os.makedirs(root, exist_ok=True)
    first = ds[0]
    T = len(first["input"]["S2"])
    C, H, W = np.asarray(first["input"]["S2"][0]).shape
    s1_list = first["input"].get("S1", [])
    has_s1 = len(s1_list) > 0 and np.asarray(s1_list[0]).size > 0
    s1_shape = (n, T) + np.asarray(s1_list[0]).shape if has_s1 else (n, 0)
    shapes = {"s2": (n, T, C, H, W), "s1": s1_shape,
              "target": (n, C, H, W), "coverage": (n, T)}
    dtypes = {"s2": np.float16, "s1": np.float16, "target": np.float16, "coverage": np.float32}
    has_masks = len(first["input"].get("masks", [])) == T
    if has_masks:
        shapes["masks"], dtypes["masks"] = (n, T, H, W), np.uint8
    done_path = os.path.join(root, "done.npy")
    done = np.load(done_path) if os.path.exists(done_path) else np.zeros(n, dtype=bool)
    if has_masks and done.any() and not os.path.exists(os.path.join(root, "masks.npy")):
        # resuming a build started before masks were cached: add_masks() fills them in at the end
        has_masks = False
        del shapes["masks"], dtypes["masks"]
    arr = {}
    for k, shape in shapes.items():
        path = os.path.join(root, f"{k}.npy")
        if os.path.exists(path) and np.load(path, mmap_mode="r").shape == shape:
            arr[k] = np.load(path, mmap_mode="r+")
        else:
            arr[k] = np.lib.format.open_memmap(path, mode="w+", dtype=dtypes[k], shape=shape)
    failed_path = os.path.join(root, "failed.npy")
    # delete failed.npy to retry those samples (e.g. after re-downloading the bad files)
    failed = np.load(failed_path) if os.path.exists(failed_path) else np.zeros(n, dtype=bool)
    paths_path = os.path.join(root, "paths.json")
    paths = json.load(open(paths_path)) if os.path.exists(paths_path) else [[] for _ in range(n)]

    todo = [int(i) for i in np.flatnonzero(~done & ~failed)]
    gb = sum(math.prod(s) * np.dtype(dtypes[k]).itemsize for k, s in shapes.items()) / 1e9
    print(f"patch cache: writing {len(todo)} of {n} samples to {root} ({gb:.1f} GB in total)",
          flush=True)

    loader = DataLoader(torch.utils.data.Subset(_Safe(ds), todo), batch_size=None, shuffle=False,
                        num_workers=num_workers, collate_fn=_identity)
    t0 = time.time()
    for j, (i, s) in enumerate(zip(todo, loader)):
        if "error" in s:
            failed[i] = True
            print(f"  [patch_cache] sample {i} skipped: {s['error']}", flush=True)
            with open(os.path.join(root, "failed.log"), "a") as f:
                f.write(f"{i}\t{s['error']}\n")
            continue
        inp = s["input"]
        arr["s2"][i] = np.stack([np.asarray(f) for f in inp["S2"]])
        if has_s1:
            arr["s1"][i] = np.stack([np.asarray(f) for f in inp["S1"]])
        arr["target"][i] = np.asarray(s["target"]["S2"][0])
        arr["coverage"][i] = [float(c) for c in inp["coverage"]]
        if has_masks:
            arr["masks"][i] = np.stack([np.asarray(m) > 0.5 for m in inp["masks"]])
        paths[i] = _paths(s)
        done[i] = True
        if (j + 1) % 200 == 0 or j + 1 == len(todo):
            for a in arr.values():
                a.flush()
            np.save(done_path, done)
            np.save(failed_path, failed)
            with open(paths_path, "w") as f:
                json.dump(paths, f)
            el = time.time() - t0
            print(f"  cached {j + 1}/{len(todo)}  {el / (j + 1):.2f}s/sample  "
                  f"eta {(len(todo) - j - 1) * el / (j + 1) / 60:.0f}m", flush=True)

    for a in arr.values():
        a.flush()
    del arr
    np.save(done_path, done)
    np.save(failed_path, failed)
    with open(os.path.join(root, "meta.json"), "w") as f:
        json.dump({"n": n, "T": T, "C": C, "H": H, "W": W, "has_s1": bool(has_s1),
                   "complete": bool((done | failed).all()),
                   "failed": [int(i) for i in np.flatnonzero(failed)], "paths": paths}, f)
    if failed.any():
        print(f"[patch_cache] {int(failed.sum())} unreadable samples left out of {root} "
              f"(see failed.log)", file=sys.stderr)
    if not (done | failed).all():
        print(f"[patch_cache] {int((~done & ~failed).sum())} samples missing in {root}", file=sys.stderr)
    return _finish(root, crop, terrain_dir, cloud_masks)


def _finish(root, crop, terrain_dir, cloud_masks="cloud_cloudshadow_mask", base=False, s2c=False,
            target_rule="cache", protocol="cache"):
    if not os.path.exists(os.path.join(root, "masks.npy")):
        add_masks(root, cloud_masks)
    if terrain_dir:
        add_terrain(root, terrain_dir)
    return CachedDataset(root, crop=crop, terrain=bool(terrain_dir), base=base, s2c=s2c,
                         target_rule=target_rule, protocol=protocol)
