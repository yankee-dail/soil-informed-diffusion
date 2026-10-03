import os, sys
import numpy as np
HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, '..', 'sim'))
import terrain as T, methods as M, graph_torch as G
import torch


def test_flow_goes_downhill_and_accumulates():
    rng = np.random.default_rng(0)
    cov = T.terrain_covariates(T.make_dem(rng))
    rec, zf = cov['rec'].ravel(), cov['zf'].ravel()
    m = rec >= 0
    assert np.all(zf[rec[m]] <= zf[m] + 1e-9)
    assert cov['acc'].max() > 1000 and cov['acc'].min() >= 1


def test_geometry_matches_protocol():
    assert T.NX * T.NY * T.CELL ** 2 / 1e4 == 14400.0                # ha (~15,000)
    assert T.N_SENS_X * T.N_SENS_Y == 600
    folds = T.make_folds(np.random.default_rng(0))
    assert sorted(np.concatenate([f['test'] for f in folds])) == list(range(40))
    for f in folds:
        assert len(f['test']) == len(f['val']) == 8 and len(f['train']) == 24
        assert not (set(f['train']) & set(f['val']) or set(f['train']) & set(f['test']) or set(f['val']) & set(f['test']))


def test_kriging_reproduces_data_and_is_bounded():
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 5000, (150, 2)); y = np.sin(xy[:, 0] / 900.0) + 0.1 * rng.normal(size=150)
    p = M.ordinary_kriging(xy, y, xy[:20], params=(1e-6, 1.0, 900.0))    # near-zero nugget -> exact interpolator
    assert np.abs(p - y[:20]).max() < 1e-3


def test_edge_weights_flat_terrain_reduce_to_distance_and_bounds():
    d = torch.tensor([[100., 300., 600.]]); s0 = torch.zeros_like(d)
    w_tw = G.edge_weight(d, s0, 'tw', gamma=0.2)
    w_dist = G.edge_weight(d, s0, 'dist')
    a_tw, a_dist = w_tw / w_tw.sum(), w_dist / w_dist.sum()
    assert torch.allclose(a_tw, a_dist, atol=1e-6)                        # flat: normalised weights identical
    up, down = torch.tensor([[300.]]), torch.tensor([[300.]])
    w_up = G.edge_weight(up, torch.tensor([[0.05]]), 'tw'); w_dn = G.edge_weight(down, torch.tensor([[-0.05]]), 'tw')
    assert w_up > 4 * w_dn and 0 < w_dn <= w_up <= 1                     # upslope source dominates, weights bounded
    w_rev = G.edge_weight(up, torch.tensor([[0.05]]), 'rev')
    assert torch.allclose(w_rev, w_dn)                                    # 'rev' swaps direction


def test_graph_model_learns_smooth_field():
    rng = np.random.default_rng(2)
    n = 200; xy = rng.uniform(0, 4000, (n, 2)); f = lambda p: np.sin(p[:, 0] / 700) + np.cos(p[:, 1] / 900)
    def pack(p):
        return dict(xy=p, elev=np.zeros(len(p)), slope=np.zeros(len(p)), twi=np.zeros(len(p)))
    tr = pack(xy[:150]); tr['y'] = f(xy[:150]); va = pack(xy[150:]); va['y'] = f(xy[150:])
    m = G.GraphInterpolator(mode='tw', epochs=60).fit(tr, va)
    q = rng.uniform(500, 3500, (300, 2)); ob = pack(xy); ob['y'] = f(xy)
    err = np.sqrt(np.mean((m.predict(ob, pack(q)) - f(q)) ** 2))
    assert err < 0.5 * f(q).std(), err


if __name__ == '__main__':
    for k, fn in list(globals().items()):
        if k.startswith('test_'):
            fn(); print('ok', k)
