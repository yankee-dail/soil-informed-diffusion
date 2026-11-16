"""Synthetic test site: DEM, flow routing (D8), TWI, correlated random fields,
sensor layout and four 'ground-truth' generators.

Site geometry (matches the paper's protocol, at 50 m resolution to stay tractable on a CPU):
  240 x 240 cells x 50 m = 12 km x 12 km = 14,400 ha (~15,000 ha),
  600 sensors on a jittered quasi-regular grid (~500 m spacing, one per ~24 ha),
  40 spatial blocks (5 columns x 8 rows, 48 x 30 cells = 2.4 x 1.5 km = 360 ha each).
"""
from __future__ import annotations

import heapq
import numpy as np

CELL = 50.0            # metres
NX, NY = 240, 240
BLOCKS_X, BLOCKS_Y = 5, 8
N_SENS_X, N_SENS_Y = 24, 25   # 600 sensors


# ----------------------------------------------------------------- random fields
def _freq_grid(ny, nx):
    fy = np.fft.fftfreq(ny)[:, None]
    fx = np.fft.fftfreq(nx)[None, :]
    return np.sqrt(fx ** 2 + fy ** 2)


def gaussian_field(rng, corr_len_m: float, shape=(NY, NX), power=2.0):
    """Stationary Gaussian random field with a Matern-like spectrum, unit variance."""
    k = _freq_grid(*shape)
    L = corr_len_m / CELL
    amp = (1.0 + (2 * np.pi * k * L) ** 2) ** (-power / 2.0)
    amp[0, 0] = 0.0
    noise = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    f = np.real(np.fft.ifft2(np.fft.fft2(noise) * amp))
    return (f - f.mean()) / f.std()


def make_dem(rng, relief_sd_m: float = 8.0):
    """Fractal DEM (spectral synthesis, k^-(beta/2) amplitude), gentle Forest-Steppe relief."""
    k = _freq_grid(NY, NX)
    k[0, 0] = 1.0
    beta = 3.2
    amp = k ** (-beta / 2.0)
    amp[0, 0] = 0.0
    kmin = 1.0 / (NX * 0.9)
    amp[k < kmin] *= 0.3
    noise = rng.normal(size=(NY, NX)) + 1j * rng.normal(size=(NY, NX))
    z = np.real(np.fft.ifft2(np.fft.fft2(noise) * amp))
    z = (z - z.mean()) / z.std() * relief_sd_m
    return z


# ----------------------------------------------------------------- hydrology
_D8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def fill_pits(z):
    """Priority-flood depression filling (epsilon gradient so every cell drains)."""
    ny, nx = z.shape
    filled = np.full_like(z, np.inf)
    seen = np.zeros(z.shape, bool)
    pq = []
    for i in range(ny):
        for j in (0, nx - 1):
            heapq.heappush(pq, (z[i, j], i, j)); seen[i, j] = True; filled[i, j] = z[i, j]
    for j in range(nx):
        for i in (0, ny - 1):
            if not seen[i, j]:
                heapq.heappush(pq, (z[i, j], i, j)); seen[i, j] = True; filled[i, j] = z[i, j]
    eps = 1e-3
    while pq:
        h, i, j = heapq.heappop(pq)
        for di, dj in _D8:
            a, b = i + di, j + dj
            if 0 <= a < ny and 0 <= b < nx and not seen[a, b]:
                seen[a, b] = True
                filled[a, b] = max(z[a, b], h + eps)
                heapq.heappush(pq, (filled[a, b], a, b))
    return filled


def d8_receivers(z):
    """Flat index of the steepest-descent neighbour for each cell (-1 for outlets)."""
    ny, nx = z.shape
    zp = np.pad(z, 1, constant_values=np.inf)
    rec = -np.ones((ny, nx), dtype=np.int64)
    best = np.zeros((ny, nx))
    ii = np.arange(ny)[:, None]
    jj = np.arange(nx)[None, :]
    for di, dj in _D8:
        d = CELL * (np.sqrt(2) if di and dj else 1.0)
        nb = zp[1 + di:ny + 1 + di, 1 + dj:nx + 1 + dj]
        drop = (z - nb) / d
        drop[~np.isfinite(nb)] = -np.inf
        better = drop > best
        idx = (ii + di) * nx + (jj + dj)
        rec[better] = idx[better]
        best[better] = drop[better]
    return rec


def flow_accumulation(z, rec):
    ny, nx = z.shape
    order = np.argsort(-z.ravel())
    acc = np.ones(ny * nx)
    r = rec.ravel()
    for c in order:
        t = r[c]
        if t >= 0:
            acc[t] += acc[c]
    return acc.reshape(ny, nx)


def terrain_covariates(z):
    """elevation, slope (m/m), TWI = ln(a / tan(beta)) from a D8 routing of the filled DEM."""
    zf = fill_pits(z)
    rec = d8_receivers(zf)
    acc = flow_accumulation(zf, rec)
    gy, gx = np.gradient(z, CELL)
    slope = np.sqrt(gx ** 2 + gy ** 2)
    a = acc * CELL  # specific catchment area per unit contour width (m)
    twi = np.log(a / np.maximum(slope, 1e-3))
    return dict(elev=z, slope=slope, twi=twi, rec=rec, zf=zf, acc=acc)


def route_downslope(z_filled, rec, source, rho):
    """Propagate a source field downslope: out[c] = source[c] + rho * mean(out of upslope donors)."""
    ny, nx = source.shape
    n = ny * nx
    order = np.argsort(-z_filled.ravel())
    out = source.ravel().copy()
    carry_sum = np.zeros(n)
    carry_cnt = np.zeros(n)
    r = rec.ravel()
    for c in order:
        if carry_cnt[c] > 0:
            out[c] = source.ravel()[c] + rho * carry_sum[c] / carry_cnt[c]
        t = r[c]
        if t >= 0:
            carry_sum[t] += out[c]
            carry_cnt[t] += 1
    return out.reshape(ny, nx)


def standardize(f):
    return (f - f.mean()) / f.std()


# ----------------------------------------------------------------- truth generators
SCENARIOS = {
    "G1_terrain_driven": "TWI-driven field + small correlated residual (terrain matters, covariates suffice)",
    "G2_mixed": "half TWI-driven, half independent smooth soil field",
    "G3_null": "spatially correlated field independent of terrain (terrain term should not help)",
    "G4_flow_routed": "local source routed downslope along D8 flow paths (direction matters beyond TWI)",
    "G5_directional_long": "sanity check: long-range downslope routing (rho=0.99, 500 m source), most favourable to directional weights",
}


def make_truth(name, rng, cov):
    if name == "G1_terrain_driven":
        f = 0.9 * standardize(cov["twi"]) + 0.35 * gaussian_field(rng, 300.0)
    elif name == "G2_mixed":
        f = 0.6 * standardize(cov["twi"]) + 0.7 * gaussian_field(rng, 1500.0) + 0.25 * gaussian_field(rng, 250.0)
    elif name == "G3_null":
        f = 0.8 * gaussian_field(rng, 1200.0) + 0.5 * gaussian_field(rng, 300.0)
    elif name == "G4_flow_routed":
        src = gaussian_field(rng, 250.0)
        f = route_downslope(cov["zf"], cov["rec"], src, rho=0.95) + 0.3 * gaussian_field(rng, 250.0)
    elif name == "G5_directional_long":
        f = route_downslope(cov["zf"], cov["rec"], gaussian_field(rng, 500.0), rho=0.99)
    else:
        raise KeyError(name)
    return standardize(f)


# ----------------------------------------------------------------- sensors and blocks
def sensor_layout(rng, jitter_cells=2.0):
    xs = (np.arange(N_SENS_X) + 0.5) * (NX / N_SENS_X)
    ys = (np.arange(N_SENS_Y) + 0.5) * (NY / N_SENS_Y)
    X, Y = np.meshgrid(xs, ys)
    X = X.ravel() + rng.uniform(-jitter_cells, jitter_cells, X.size)
    Y = Y.ravel() + rng.uniform(-jitter_cells, jitter_cells, Y.size)
    X = np.clip(X, 0, NX - 1); Y = np.clip(Y, 0, NY - 1)
    return np.stack([X, Y], 1)          # cell coordinates (x, y)


def block_id_of(cell_xy):
    bx = np.minimum((cell_xy[:, 0] // (NX / BLOCKS_X)).astype(int), BLOCKS_X - 1)
    by = np.minimum((cell_xy[:, 1] // (NY / BLOCKS_Y)).astype(int), BLOCKS_Y - 1)
    return by * BLOCKS_X + bx


def cell_block_map():
    yy, xx = np.mgrid[0:NY, 0:NX]
    xy = np.stack([xx.ravel(), yy.ravel()], 1).astype(float)
    return block_id_of(xy).reshape(NY, NX)


def sample_at(field, xy):
    """Nearest-cell sampling of a raster at fractional cell coordinates."""
    i = np.clip(np.round(xy[:, 1]).astype(int), 0, NY - 1)
    j = np.clip(np.round(xy[:, 0]).astype(int), 0, NX - 1)
    return field[i, j]


def make_folds(rng, n_blocks=BLOCKS_X * BLOCKS_Y, n_folds=5):
    """5 folds; per fold 8 test blocks, 8 validation blocks, 24 training blocks (every block tests once)."""
    perm = rng.permutation(n_blocks)
    test_sets = np.array_split(perm, n_folds)
    folds = []
    for f in range(n_folds):
        test = test_sets[f]
        rest = np.array([b for b in perm if b not in set(test)])
        val = rng.choice(rest, size=len(test), replace=False)
        train = np.array([b for b in rest if b not in set(val)])
        folds.append(dict(train=train, val=val, test=test))
    return folds
