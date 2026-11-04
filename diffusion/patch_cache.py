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


def _paths(sample):
    return [str(p) for p in sample["input"].get("S2 path", [])]


class CachedDataset(Dataset):
    """crop: random square crop of every array, taken here so only that window is read from disk.
    terrain: also serve the covariates (added by add_terrain) as inp["terrain"] (4, h, w)."""

    def __init__(self, root, crop=0, terrain=False):
        self.root = root
        self.masks = os.path.exists(os.path.join(root, "masks.npy"))
        with open(os.path.join(root, "meta.json")) as f:
            self.meta = json.load(f)
        self.crop = crop
        self.terrain = terrain and os.path.exists(os.path.join(root, "terrain.npy"))
        if terrain and not self.terrain:
            raise RuntimeError(f"{root} has no terrain.npy; build it with add_terrain()")
        self._arr = None

    @property
    def arr(self):
        # opened lazily in each process: a memmap pickles as its full contents, which Windows
        # DataLoader workers (spawned, so the dataset is pickled to them) cannot take
        if self._arr is None:
            keys = (("s2", "s1", "target", "coverage") + (("terrain",) if self.terrain else ())
                    + (("masks",) if self.masks else ()))
            self._arr = {k: np.load(os.path.join(self.root, f"{k}.npy"), mmap_mode="r") for k in keys}
        return self._arr

    def __getstate__(self):
        return {**self.__dict__, "_arr": None}

    def __len__(self):
        return self.meta["n"]

    def __getitem__(self, i):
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
        paths = self.meta["paths"][i]
        if paths:
            inp["S2 path"] = paths
            inp["coord"] = [0.0] * T  # build_conditioning only checks that the key exists
        return {"input": inp, "target": {"S2": [self.arr["target"][i][(..., *win)].astype(np.float32)]}}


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
        if cds.meta["paths"] and _paths(ds[0]) != cds.meta["paths"][0]:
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
    paths_path = os.path.join(root, "paths.json")
    paths = json.load(open(paths_path)) if os.path.exists(paths_path) else [[] for _ in range(n)]

    todo = [int(i) for i in np.flatnonzero(~done)]
    gb = sum(math.prod(s) * np.dtype(dtypes[k]).itemsize for k, s in shapes.items()) / 1e9
    print(f"patch cache: writing {len(todo)} of {n} samples to {root} ({gb:.1f} GB in total)",
          flush=True)

    loader = DataLoader(torch.utils.data.Subset(ds, todo), batch_size=None, shuffle=False,
                        num_workers=num_workers, collate_fn=_identity)
    t0 = time.time()
    for j, (i, s) in enumerate(zip(todo, loader)):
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
            with open(paths_path, "w") as f:
                json.dump(paths, f)
            el = time.time() - t0
            print(f"  cached {j + 1}/{len(todo)}  {el / (j + 1):.2f}s/sample  "
                  f"eta {(len(todo) - j - 1) * el / (j + 1) / 60:.0f}m", flush=True)

    for a in arr.values():
        a.flush()
    del arr
    np.save(done_path, done)
    with open(os.path.join(root, "meta.json"), "w") as f:
        json.dump({"n": n, "T": T, "C": C, "H": H, "W": W, "has_s1": bool(has_s1),
                   "complete": bool(done.all()), "paths": paths}, f)
    if not done.all():
        print(f"[patch_cache] {int((~done).sum())} samples missing in {root}", file=sys.stderr)
    return _finish(root, crop, terrain_dir, cloud_masks)


def _finish(root, crop, terrain_dir, cloud_masks="cloud_cloudshadow_mask"):
    if not os.path.exists(os.path.join(root, "masks.npy")):
        add_masks(root, cloud_masks)
    if terrain_dir:
        add_terrain(root, terrain_dir)
    return CachedDataset(root, crop=crop, terrain=bool(terrain_dir))
