"""Classical baselines: ordinary kriging, regression kriging (elevation, slope, TWI), Random Forest, IDW.
All work in cell coordinates internally and convert to metres (CELL = 50 m)."""
from __future__ import annotations
import numpy as np
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestRegressor

CELL = 50.0


def _exp_variogram(h, nugget, psill, rng_m):
    return nugget + psill * (1.0 - np.exp(-h / rng_m))


def fit_variogram(xy_m, y, max_lag=3000.0, nbins=18):
    """Exponential variogram fitted to a binned empirical semivariogram."""
    n = len(y)
    iu = np.triu_indices(n, 1)
    d = np.hypot(xy_m[iu[0], 0] - xy_m[iu[1], 0], xy_m[iu[0], 1] - xy_m[iu[1], 1])
    g = 0.5 * (y[iu[0]] - y[iu[1]]) ** 2
    m = d < max_lag
    d, g = d[m], g[m]
    edges = np.linspace(0, max_lag, nbins + 1)
    idx = np.digitize(d, edges) - 1
    h = np.array([d[idx == k].mean() for k in range(nbins) if (idx == k).sum() > 10])
    gam = np.array([g[idx == k].mean() for k in range(nbins) if (idx == k).sum() > 10])
    var = float(np.var(y)) + 1e-9
    p0 = [0.1 * var, 0.9 * var, 600.0]
    try:
        p, _ = curve_fit(_exp_variogram, h, gam, p0=p0,
                         bounds=([0, 1e-9, 50.0], [2 * var, 3 * var, 8000.0]), maxfev=5000)
    except Exception:
        p = p0
    return p


def ordinary_kriging(xy_obs_m, y_obs, xy_q_m, params=None, k=12):
    """Local ordinary kriging with the k nearest observations."""
    if params is None:
        params = fit_variogram(xy_obs_m, y_obs)
    nug, ps, rg = params
    tree = cKDTree(xy_obs_m)
    dq, iq = tree.query(xy_q_m, k=k)
    out = np.empty(len(xy_q_m))
    B = 4000
    for s in range(0, len(xy_q_m), B):
        idx = iq[s:s + B]; dd = dq[s:s + B]
        P = xy_obs_m[idx]                                    # (b,k,2)
        H = np.linalg.norm(P[:, :, None, :] - P[:, None, :, :], axis=-1)
        G = _exp_variogram(H, nug, ps, rg) - nug * (H == 0)  # gamma(0)=0 on the diagonal
        A = np.zeros((len(idx), k + 1, k + 1))
        A[:, :k, :k] = G
        A[:, :k, k] = 1.0; A[:, k, :k] = 1.0
        A[:, :k, :k] += 1e-9 * np.eye(k)
        r = np.zeros((len(idx), k + 1))
        r[:, :k] = _exp_variogram(dd, nug, ps, rg)
        r[:, k] = 1.0
        w = np.linalg.solve(A, r[..., None])[..., 0][:, :k]
        out[s:s + B] = np.einsum('bk,bk->b', w, y_obs[idx])
    return out


def regression_kriging(xy_obs_m, y_obs, cov_obs, xy_q_m, cov_q, k=12):
    """OLS trend on terrain covariates (elevation, slope, TWI) + ordinary kriging of the residuals."""
    mu, sd = cov_obs.mean(0), cov_obs.std(0) + 1e-9
    Xo = np.c_[np.ones(len(y_obs)), (cov_obs - mu) / sd]
    Xq = np.c_[np.ones(len(xy_q_m)), (cov_q - mu) / sd]
    beta, *_ = np.linalg.lstsq(Xo, y_obs, rcond=None)
    res = y_obs - Xo @ beta
    return Xq @ beta + ordinary_kriging(xy_obs_m, res, xy_q_m, k=k)


def random_forest(xy_obs_m, y_obs, cov_obs, xy_q_m, cov_q, seed=0):
    Xo = np.c_[xy_obs_m, cov_obs]
    Xq = np.c_[xy_q_m, cov_q]
    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=int(__import__("os").environ.get("TB_THREADS", "2")), random_state=seed)
    rf.fit(Xo, y_obs)
    return rf.predict(Xq)


def idw(xy_obs_m, y_obs, xy_q_m, k=12, power=2.0):
    tree = cKDTree(xy_obs_m)
    d, i = tree.query(xy_q_m, k=k)
    w = 1.0 / np.maximum(d, 1.0) ** power
    return (w * y_obs[i]).sum(1) / w.sum(1)
