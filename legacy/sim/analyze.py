"""Summarise results/bench_*.csv: block-level RMSE, paired comparisons with sign-flip permutation tests
over the 40 spatial blocks, slope stratification, and a figure."""
import glob, os, sys
import numpy as np, pandas as pd

R = os.path.join(os.path.dirname(__file__), '..', 'results')
df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(R, 'bench_*.csv')))], ignore_index=True)
df = df.drop_duplicates(['scenario', 'seed', 'fold', 'block', 'method'])
SC = [s for s in ['G1_terrain_driven', 'G2_mixed', 'G3_null', 'G4_flow_routed', 'G5_directional_long'] if s in set(df.scenario)]
ORDER = ['OK', 'RK_TWI', 'RF_TWI', 'IDW', 'GNN_dist', 'GNN_tw', 'GNN_rev']
rng = np.random.default_rng(0)


def perm_p(d, n=10000):
    """two-sided paired sign-flip permutation test on block-level differences"""
    obs = abs(d.mean()); s = rng.choice([-1, 1], size=(n, len(d)))
    return float(((np.abs((s * d).mean(1)) >= obs - 1e-15).sum() + 1) / (n + 1))


out = []
# 1. mean RMSE per scenario x method: mean over blocks within a realisation, then mean/sd over realisations
per_real = df.groupby(['scenario', 'seed', 'method']).rmse.mean().reset_index()
summ = per_real.groupby(['scenario', 'method']).rmse.agg(['mean', 'std', 'count']).reset_index()
tab = summ.pivot(index='method', columns='scenario', values='mean').reindex(ORDER)[SC]
sd = summ.pivot(index='method', columns='scenario', values='std').reindex(ORDER)[SC]
n_real = summ.groupby('scenario')['count'].first()
out.append('## Block-mean RMSE (standardised units; mean ± SD over realisations)\n')
out.append('| method | ' + ' | '.join(f'{s} (n={int(n_real[s])})' for s in SC) + ' |')
out.append('|---|' + '---|' * len(SC))
for m in ORDER:
    out.append(f'| {m} | ' + ' | '.join(f'{tab.loc[m, s]:.3f} ± {sd.loc[m, s]:.3f}' for s in SC) + ' |')

# 2. paired comparisons on block-level errors (averaged over realisations -> 40 blocks)
blk = df.groupby(['scenario', 'block', 'method']).rmse.mean().reset_index()
def cmp(a, b):
    rows = []
    for s in SC:
        x = blk[(blk.scenario == s) & (blk.method == a)].set_index('block').rmse
        y = blk[(blk.scenario == s) & (blk.method == b)].set_index('block').rmse
        d = (x - y).dropna()
        pr = per_real[(per_real.scenario == s)].pivot(index='seed', columns='method', values='rmse')
        wins = int((pr[a] < pr[b]).sum())
        rows.append((s, d.mean(), perm_p(d.values), wins, len(pr)))
    return rows
out.append('\n## Paired comparisons (negative difference = first method better); permutation test over 40 blocks\n')
out.append('| comparison | scenario | mean ΔRMSE | p (perm., 10k) | realisations won |\n|---|---|---|---|---|')
for a, b in [('GNN_tw', 'GNN_dist'), ('GNN_tw', 'GNN_rev'), ('GNN_tw', 'RK_TWI'), ('GNN_tw', 'OK'), ('RK_TWI', 'OK')]:
    for s, dm, p, w, n in cmp(a, b):
        out.append(f'| {a} − {b} | {s} | {dm:+.3f} | {p:.4f} | {w}/{n} |')

# 3. slope stratification of GNN_tw - GNN_dist and GNN_tw - RK_TWI (block terciles of mean slope within a realisation)
out.append('\n## Stratification by block slope (tercile within each realisation); mean ΔRMSE\n')
out.append('| scenario | tercile | GNN_tw − GNN_dist | GNN_tw − RK_TWI |\n|---|---|---|---|')
for s in SC:
    d = df[df.scenario == s].copy()
    d['terc'] = d.groupby('seed').mean_slope.transform(lambda v: pd.qcut(v.rank(method='first'), 3, labels=['flat', 'mid', 'steep']))
    wide = d.pivot_table(index=['seed', 'block', 'terc'], columns='method', values='rmse', observed=True).reset_index()
    for t in ['flat', 'mid', 'steep']:
        w = wide[wide.terc == t]
        out.append(f'| {s} | {t} | {(w.GNN_tw - w.GNN_dist).mean():+.3f} | {(w.GNN_tw - w.RK_TWI).mean():+.3f} |')

open(os.path.join(R, 'summary.md'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))

# 4. figure: grouped bars of five methods (validated categorical slots 1-5), value labels give the required relief
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
meths = ['OK', 'RK_TWI', 'RF_TWI', 'GNN_dist', 'GNN_tw']
labels = ['Ordinary kriging', 'Regression kriging (TWI)', 'Random forest (TWI)', 'Graph, distance only', 'Graph, terrain-weighted']
cols = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']
fig, ax = plt.subplots(figsize=(11, 4.8), facecolor='#fcfcfb'); ax.set_facecolor('#fcfcfb')
w = 0.16; x = np.arange(len(SC))
for i, (m, lab, c) in enumerate(zip(meths, labels, cols)):
    v = [tab.loc[m, s] for s in SC]; e = [sd.loc[m, s] for s in SC]
    xs = x + (i - 2) * (w + 0.015)
    ax.bar(xs, v, w, color=c, edgecolor='#fcfcfb', linewidth=1.5, label=lab)
    ax.errorbar(xs, v, yerr=e, fmt='none', ecolor='#52514e', elinewidth=1, capsize=2)
    for xi, vi in zip(xs, v):
        ax.text(xi, vi + 0.03, f'{vi:.2f}', ha='center', va='bottom', fontsize=7.5, color='#0b0b0b')
ax.set_xticks(x); ax.set_xticklabels([s.replace('_', ' ', 1).replace('_', ' ') for s in SC], fontsize=9, color='#0b0b0b')
ax.set_ylabel('Block-mean RMSE (standardised units)', color='#52514e', fontsize=9)
ax.yaxis.grid(True, color='#e6e5e1', linewidth=0.8); ax.set_axisbelow(True)
for sp in ('top', 'right', 'left'): ax.spines[sp].set_visible(False)
ax.spines['bottom'].set_color('#c9c8c2'); ax.tick_params(axis='y', colors='#52514e', labelsize=8, length=0)
ax.set_title('Synthetic site, spatial block CV: soil-raster error by interpolator', loc='left', fontsize=11, color='#0b0b0b')
ax.legend(frameon=False, ncol=3, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.12))
fig.text(0.01, 0.005, 'Lower is better. Bars: mean over realisations; whiskers: ±1 SD across realisations. Synthetic data - not a result on real sensors.', fontsize=7.5, color='#52514e')
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(R, 'stage1_benchmark.png'), dpi=160)
