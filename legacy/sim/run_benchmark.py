"""Stage-1 benchmark on the synthetic site: soil-raster interpolation from 600 sensors with
spatial block cross-validation (40 blocks, 5 folds: 8 test / 8 validation / 24 training blocks).

usage: python sim/run_benchmark.py --seeds 100 101 --scenarios G1_terrain_driven G3_null --out results_a.csv
Output: one row per (scenario, seed, fold, test block, method) with the block RMSE (standardised units).
"""
import argparse, os, sys, time, csv
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import terrain as T, methods as Mth, graph_torch as G

METHODS = ['OK', 'RK_TWI', 'RF_TWI', 'IDW', 'GNN_dist', 'GNN_tw', 'GNN_rev']
SENSOR_NOISE = 0.10   # sd of the sensor measurement error, in units of the field's sd


def pack(cov, a, mask=None):
    a = a if mask is None else a[mask]
    return dict(xy=a * T.CELL, elev=T.sample_at(cov['elev'], a), slope=T.sample_at(cov['slope'], a), twi=T.sample_at(cov['twi'], a))


def cov_mat(d):
    return np.c_[d['elev'], d['slope'], d['twi']]


def one_realisation(scn, seed, epochs, writer, fh):
    rng = np.random.default_rng(seed)
    z = T.make_dem(rng); cov = T.terrain_covariates(z)
    truth = T.make_truth(scn, rng, cov)
    xy = T.sensor_layout(rng)
    y = T.sample_at(truth, xy) + rng.normal(0, SENSOR_NOISE, len(xy))
    bid = T.block_id_of(xy)
    cmap = T.cell_block_map()
    folds = T.make_folds(np.random.default_rng(seed + 10_000))
    for fi, f in enumerate(folds):
        trm, vam, tem = (np.isin(bid, f[k]) for k in ('train', 'val', 'test'))
        obs = ~tem                                        # sensors available at test time (train + val)
        qmask = np.isin(cmap, f['test'])
        yy, xx = np.nonzero(qmask)
        qxy = np.c_[xx, yy].astype(float)
        tr, va, ob, q = pack(cov, xy, trm), pack(cov, xy, vam), pack(cov, xy, obs), pack(cov, qxy)
        tr['y'], va['y'], ob['y'] = y[trm], y[vam], y[obs]
        t = truth[qmask]
        preds = {}
        preds['OK'] = Mth.ordinary_kriging(ob['xy'], ob['y'], q['xy'])
        preds['RK_TWI'] = Mth.regression_kriging(ob['xy'], ob['y'], cov_mat(ob), q['xy'], cov_mat(q))
        preds['RF_TWI'] = Mth.random_forest(ob['xy'], ob['y'], cov_mat(ob), q['xy'], cov_mat(q), seed=seed)
        preds['IDW'] = Mth.idw(ob['xy'], ob['y'], q['xy'])
        for mode in ('dist', 'tw', 'rev'):
            m = G.GraphInterpolator(mode=mode, seed=seed, epochs=epochs).fit(tr, va)
            preds['GNN_' + mode] = m.predict(ob, q)
        blk = cmap[qmask]
        slope_q = q['slope']
        for b in f['test']:
            sel = blk == b
            for name, p in preds.items():
                writer.writerow([scn, seed, fi, int(b), name, float(np.sqrt(np.mean((p[sel] - t[sel]) ** 2))),
                                 float(slope_q[sel].mean()), int(sel.sum())])
        fh.flush()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--scenarios', nargs='+', default=list(T.SCENARIOS))
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    new = not os.path.exists(a.out)
    with open(a.out, 'a', newline='') as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(['scenario', 'seed', 'fold', 'block', 'method', 'rmse', 'mean_slope', 'n_cells'])
        for scn in a.scenarios:
            for sd in a.seeds:
                t0 = time.time()
                one_realisation(scn, sd, a.epochs, w, fh)
                print(f'{scn} seed {sd} done in {time.time() - t0:.0f}s', flush=True)
