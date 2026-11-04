"""Elevation, slope and a TWI proxy from SRTM, cached per patch."""
from __future__ import annotations

import argparse, glob, gzip, hashlib, os, re, shutil, urllib.error, urllib.request
from collections import OrderedDict
import numpy as np


def _tile_key(path: str) -> str:
    return hashlib.sha1(path.encode()).hexdigest()[:16]


def _patch_key(path: str) -> str:
    m = re.search(r"(ROIs\d+)_(\d+)_ImgNo_\d+_[\d-]+_patch_(\d+)", os.path.basename(path))
    return f"{m.group(1)}_{m.group(2)}_patch{m.group(3)}" if m else _tile_key(path)


SRTM_URL = "https://elevation-tiles-prod.s3.amazonaws.com/skadi"


def srtm_tile(lat_i, lon_i, cache_dir):
    ns, ew = ("N" if lat_i >= 0 else "S"), ("E" if lon_i >= 0 else "W")
    name = f"{ns}{abs(lat_i):02d}{ew}{abs(lon_i):03d}"
    dest = os.path.join(cache_dir, f"{name}.hgt.gz")
    if not os.path.exists(dest):
        os.makedirs(cache_dir, exist_ok=True)
        url = f"{SRTM_URL}/{ns}{abs(lat_i):02d}/{name}.hgt.gz"
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(dest + ".part", "wb") as f:
                shutil.copyfileobj(r, f)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise
        os.replace(dest + ".part", dest)
    with gzip.open(dest, "rb") as f:
        buf = f.read()
    n = int(round((len(buf) / 2) ** 0.5))
    if n * n * 2 != len(buf):
        raise ValueError(f"{dest}: unexpected size {len(buf)} bytes")
    return np.frombuffer(buf, dtype=">i2").astype("float32").reshape(n, n)


def srtm_mosaic(bounds_latlon, cache_dir):
    from rasterio.transform import Affine

    lo, la, hi, ha = bounds_latlon
    lat_lo, lat_hi = int(np.floor(la)), int(np.floor(ha))
    lon_lo, lon_hi = int(np.floor(lo)), int(np.floor(hi))
    tiles, size = {}, None
    for lat_i in range(lat_lo, lat_hi + 1):
        for lon_i in range(lon_lo, lon_hi + 1):
            t = srtm_tile(lat_i, lon_i, cache_dir)
            if t is None:
                continue
            tiles[(lat_i, lon_i)] = t
            size = t.shape[0] - 1
    if not tiles:
        return None, None

    nlat, nlon = lat_hi - lat_lo + 1, lon_hi - lon_lo + 1
    mosaic = np.full((nlat * size, nlon * size), np.nan, dtype="float32")
    for (lat_i, lon_i), t in tiles.items():
        r0 = (lat_hi - lat_i) * size
        c0 = (lon_i - lon_lo) * size
        mosaic[r0:r0 + size, c0:c0 + size] = t[:-1, :-1]
    px = 1.0 / size
    transform = Affine(px, 0, lon_lo - px / 2, 0, -px, lat_hi + 1 + px / 2)
    return mosaic, transform


def dem_covariates_for_bounds(bounds_latlon, out_size, cache_dir, key, buffer_deg=0.01):
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_bounds
    from scipy.ndimage import gaussian_filter

    lo, la, hi, ha = bounds_latlon
    dem, src_transform = srtm_mosaic((lo - buffer_deg, la - buffer_deg,
                                      hi + buffer_deg, ha + buffer_deg), cache_dir)
    if dem is None:
        return None
    src_crs = "EPSG:4326"
    dem[dem < -1000] = np.nan
    if np.isnan(dem).all():
        return None
    mean_val = float(np.nanmean(dem))
    dem = np.where(np.isnan(dem), mean_val, dem)

    H, W = out_size
    dst_transform = from_bounds(*bounds_latlon, W, H)
    dst = np.zeros((H, W), dtype="float32")
    reproject(
        dem,
        dst,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs="EPSG:4326",
        resampling=Resampling.bilinear,
    )

    if np.isnan(dst).any():
        dst = np.nan_to_num(dst, nan=mean_val)

    lat_mid = 0.5 * (bounds_latlon[1] + bounds_latlon[3])
    m_per_deg_lat = 111320.0
    m_per_deg_lon = max(111320.0 * float(np.cos(np.deg2rad(lat_mid))), 1.0)
    px_h = abs(bounds_latlon[3] - bounds_latlon[1]) / H * m_per_deg_lat
    px_w = abs(bounds_latlon[2] - bounds_latlon[0]) / W * m_per_deg_lon
    gy, gx = np.gradient(dst, max(px_h, 1e-6), max(px_w, 1e-6))
    slope = np.sqrt(gx ** 2 + gy ** 2)

    curvature = gaussian_filter(dst, 2) - dst
    twi = np.log1p(np.maximum(curvature, 0) + 1.0) - np.log1p(slope + 1e-3)

    cov = np.stack([dst, slope, twi], axis=0).astype("float32")
    if not np.isfinite(cov).all():
        cov = np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
    return cov


class TerrainCache:
    def __init__(self, cache_dir, max_mem_items: int = 512):
        self.cache_dir = cache_dir
        self.max_mem_items = max_mem_items
        self.mem: OrderedDict[str, np.ndarray] = OrderedDict()

    def _remember(self, key: str, arr: np.ndarray):
        if key in self.mem:
            self.mem.move_to_end(key)
        self.mem[key] = arr
        if len(self.mem) > self.max_mem_items:
            self.mem.popitem(last=False)

    def get(self, key):
        if key in self.mem:
            self.mem.move_to_end(key)
            return self.mem[key]
        p = os.path.join(self.cache_dir, f"{key}_cov.npy")
        if os.path.exists(p):
            arr = np.load(p)
            self._remember(key, arr)
            return arr
        return None

    def put(self, key, arr):
        os.makedirs(self.cache_dir, exist_ok=True)
        np.save(os.path.join(self.cache_dir, f"{key}_cov.npy"), arr)
        self._remember(key, arr)


def bounds_to_latlon(bounds, crs):
    from pyproj import Transformer
    tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lo, la = tr.transform(bounds[0], bounds[1])
    hi, ha = tr.transform(bounds[2], bounds[3])
    return (min(lo, hi), min(la, ha), max(lo, hi), max(la, ha))


def precompute(data_root, cache_dir, patch_hw=(256, 256), limit=None, force=False):
    import rasterio
    os.makedirs(cache_dir, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(data_root, "**", "*.tif"), recursive=True))
    paths = [p for p in paths if "/S2/" in p or "\\S2\\" in p]
    n_all = len(paths)
    uniq = {}
    for p in paths:
        uniq.setdefault(_patch_key(p), p)
    paths = sorted(uniq.values())
    if limit:
        paths = paths[:limit]
    print(f"{n_all} S2 tiles under {data_root} -> {len(uniq)} distinct patches"
          f"{f', processing {len(paths)}' if limit else ''} at {patch_hw[0]}x{patch_hw[1]}")
    n_ok = n_skip = n_fail = 0
    for i, p in enumerate(paths):
        key = _patch_key(p)
        out_file = os.path.join(cache_dir, f"{key}_cov.npy")
        if not force and os.path.exists(out_file):
            n_skip += 1
            continue
        try:
            with rasterio.open(p) as src:
                bounds, crs = list(src.bounds), src.crs
            ll = bounds_to_latlon(bounds, crs)
            cov = dem_covariates_for_bounds(ll, patch_hw, os.path.join(cache_dir, "srtm"), key)
            if cov is None:
                n_fail += 1
                continue
            np.save(out_file, cov)
            n_ok += 1
        except Exception as e:
            print(f"  [warn] {p}: {e}")
            n_fail += 1
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(paths)}  ok={n_ok} skip={n_skip} fail={n_fail}", flush=True)
    print(f"done. ok={n_ok} skip={n_skip} fail={n_fail}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--patch_h", type=int, default=256)
    ap.add_argument("--patch_w", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="overwrite existing cached .npy files")
    a = ap.parse_args()
    precompute(a.data_root, a.cache, (a.patch_h, a.patch_w), a.limit, force=a.force)
