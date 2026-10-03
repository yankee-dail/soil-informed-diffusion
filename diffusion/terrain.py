"""Elevation, slope and a TWI proxy from SRTM, cached per patch.

    python terrain.py --data_root /data/SEN12MSCRTS --cache terrain_cache/

"""
from __future__ import annotations

import argparse, glob, gzip, hashlib, os, re, shutil, urllib.error, urllib.request
import numpy as np


def _tile_key(path: str) -> str:
    return hashlib.sha1(path.encode()).hexdigest()[:16]


def _patch_key(path: str) -> str:
    """Cache key for the ground patch behind an S2 file (ROI + patch number)."""
    m = re.search(r"(ROIs\d+)_(\d+)_ImgNo_\d+_[\d-]+_patch_(\d+)", os.path.basename(path))
    return f"{m.group(1)}_{m.group(2)}_patch{m.group(3)}" if m else _tile_key(path)


SRTM_URL = "https://elevation-tiles-prod.s3.amazonaws.com/skadi"


def srtm_tile(lat_i, lon_i, cache_dir):
    """One 1x1 degree SRTM1 tile as (n, n) float32, or None over ocean."""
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
    """Stitch the SRTM tiles covering bounds_latlon into one array plus its transform."""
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
    """bounds_latlon: (lon_min, lat_min, lon_max, lat_max). Returns (3, H, W) array
    [elevation_m, slope_m_per_m, twi] resampled to out_size=(H, W), or None on failure."""
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_bounds

    lo, la, hi, ha = bounds_latlon
    dem, src_transform = srtm_mosaic((lo - buffer_deg, la - buffer_deg,
                                      hi + buffer_deg, ha + buffer_deg), cache_dir)
    if dem is None:
        return None
    src_crs = "EPSG:4326"
    dem[dem < -1000] = np.nan
    if np.isnan(dem).all():
        return None
    dem = np.where(np.isnan(dem), np.nanmean(dem), dem)


    H, W = out_size
    dst_transform = from_bounds(*bounds_latlon, W, H)
    dst = np.zeros((H, W), dtype="float32")
    reproject(dem, dst, src_transform=src_transform, src_crs=src_crs,
              dst_transform=dst_transform, dst_crs="EPSG:4326", resampling=Resampling.bilinear)


    lat_mid = 0.5 * (bounds_latlon[1] + bounds_latlon[3])
    m_per_deg_lat = 111320.0
    m_per_deg_lon = 111320.0 * np.cos(np.deg2rad(lat_mid))
    px_h = (bounds_latlon[3] - bounds_latlon[1]) / H * m_per_deg_lat
    px_w = (bounds_latlon[2] - bounds_latlon[0]) / W * m_per_deg_lon
    gy, gx = np.gradient(dst, max(px_h, 1e-6), max(px_w, 1e-6))
    slope = np.sqrt(gx ** 2 + gy ** 2)


    from scipy.ndimage import gaussian_filter
    curvature = gaussian_filter(dst, 2) - dst
    twi = np.log1p(np.maximum(curvature, 0) + 1.0) - np.log1p(slope + 1e-3)

    return np.stack([dst, slope, twi], axis=0).astype("float32")


class TerrainCache:
    """Loads/derives (3, H, W) terrain covariates for a batch, keyed by the dataset's own
    'coord' field (WGS84 bounds per the authors' loader once reprojected; see precompute()).
    If a tile isn't cached, returns None (caller should zero-fill and mask the channels off)."""

    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        self.mem = {}

    def get(self, key):
        if key in self.mem:
            return self.mem[key]
        p = os.path.join(self.cache_dir, f"{key}_cov.npy")
        if os.path.exists(p):
            arr = np.load(p)
            self.mem[key] = arr
            return arr
        return None

    def put(self, key, arr):
        np.save(os.path.join(self.cache_dir, f"{key}_cov.npy"), arr)
        self.mem[key] = arr


def bounds_to_latlon(bounds, crs):
    from pyproj import Transformer
    tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lo, la = tr.transform(bounds[0], bounds[1])
    hi, ha = tr.transform(bounds[2], bounds[3])
    return (min(lo, hi), min(la, ha), max(lo, hi), max(la, ha))


def precompute(data_root, cache_dir, patch_hw=(128, 128), limit=None):
    """Scan every S2 GeoTIFF under data_root, fetch/derive terrain covariates for its bounds,
    cache as <sha1(path)>_cov.npy. Safe to re-run (skips files already cached)."""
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
          f"{f', processing {len(paths)}' if limit else ''}")
    n_ok = n_skip = n_fail = 0
    for i, p in enumerate(paths):
        key = _patch_key(p)
        if os.path.exists(os.path.join(cache_dir, f"{key}_cov.npy")):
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
            np.save(os.path.join(cache_dir, f"{key}_cov.npy"), cov)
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
    ap.add_argument("--patch_h", type=int, default=128)
    ap.add_argument("--patch_w", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    precompute(a.data_root, a.cache, (a.patch_h, a.patch_w), a.limit)
