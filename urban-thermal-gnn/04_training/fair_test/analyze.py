"""Aggregate fair-test results (HANDOFF tasks 6-7).
Writes results/summary.csv, results/summary.md, results/analysis/*.csv|png.
Truth is read from ground_truth_v5.h5 (utci, shape [11, N] per scene) and transposed to the npz layout [N, 11];
a consistency check against each run's JSON RMSE guards against an order mismatch."""
import json, pickle, glob
from pathlib import Path
import numpy as np, h5py
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent; RES = ROOT / 'results'; AN = RES / 'analysis'; AN.mkdir(exist_ok=True)
D = ROOT.parent.parent / '01_data_generation' / 'outputs' / 'real_simulations_v5'
h = h5py.File(D / 'ground_truth_v5.h5', 'r')
test_ids = [int(x) for x in h['splits/test_ids'][()]]
hours = h['metadata/sim_hours'][()].tolist()
Y = [h[f'scenarios/{s}/utci'][()].T.astype(np.float64) for s in test_ids]          # [N, 11]
XY = [h[f'scenarios/{s}/sensor_pts'][()] for s in test_ids]
sc = {int(s['scenario_id']): s for s in pickle.load(open(D / 'scenarios_v5_subset.pkl', 'rb'))}
y_all = np.concatenate([y.ravel() for y in Y])

def metrics(p, y):
    return dict(R2=1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum(), RMSE=np.sqrt(((p - y) ** 2).mean()), MAE=np.abs(p - y).mean())

def load_pred(tag):
    z = np.load(RES / f'{tag}_test.npz'); return [z[f'arr_{i}'].astype(np.float64) for i in range(len(z.files))]

# ---- runs ---------------------------------------------------------------------------------------
runs = {}
for jf in sorted(glob.glob(str(RES / '*_s*.json'))):
    r = json.load(open(jf)); tag = Path(jf).stem
    if not r.get('finished'): print('SKIP unfinished', tag); continue
    P = load_pred(tag); p = np.concatenate([x.ravel() for x in P]); m = metrics(p, y_all)
    assert abs(m['RMSE'] - r['RMSE']) < 1e-3, f'order mismatch {tag}: {m["RMSE"]} vs {r["RMSE"]}'
    runs[tag] = dict(r=r, P=P, p=p)

groups = {}
for tag, d in runs.items(): groups.setdefault(tag.rsplit('_s', 1)[0], []).append(tag)

rows = []
f = json.load(open(RES / 'formula.json'))
rows.append(('formula_est', 'UTCI formula on estimated MRT, no training', 0, f['R2'], 0, f['RMSE'], 0, f['MAE'], 0))
label = {'mlp_est': 'MLP, estimated MRT', 'gnn_est': 'GNN, estimated MRT',
         'mlp_sim': 'Reference: MLP, simulated MRT', 'gnn_sim': 'Reference: GNN, simulated MRT'}
for g in ['mlp_est', 'gnn_est', 'mlp_sim', 'gnn_sim']:
    if g not in groups: continue
    a = np.array([[runs[t]['r'][k] for k in ('R2', 'RMSE', 'MAE')] for t in groups[g]])
    sd = a.std(0, ddof=1) if len(a) > 1 else np.zeros(3)
    rows.append((g, label[g], len(a), a[:, 0].mean(), sd[0], a[:, 1].mean(), sd[1], a[:, 2].mean(), sd[2]))

with open(RES / 'summary.csv', 'w') as fo:
    fo.write('group,label,n_seeds,R2_mean,R2_sd,RMSE_mean,RMSE_sd,MAE_mean,MAE_sd\n')
    for r in rows: fo.write(','.join([r[0], f'"{r[1]}"', str(r[2])] + [f'{v:.4f}' for v in r[3:]]) + '\n')
md = ['| Method | seeds | R² | RMSE (°C) | MAE (°C) |', '|---|---|---|---|---|']
for r in rows:
    pm = (lambda m, s: f'{m:.3f} ± {s:.3f}') if r[2] > 1 else (lambda m, s: f'{m:.3f}')
    md.append(f'| {r[1]} | {r[2] or "–"} | {pm(r[3], r[4])} | {pm(r[5], r[6])} | {pm(r[7], r[8])} |')
for g in groups:
    md.append(f'\nPer-seed {g}: ' + ', '.join(f'{t}: R² {runs[t]["r"]["R2"]:.3f} / RMSE {runs[t]["r"]["RMSE"]:.3f}' for t in sorted(groups[g])))

# ---- paired per-scene comparison (est MRT) -------------------------------------------------------
def scene_rmse(tags):   # mean over seeds of per-scene RMSE
    return np.mean([[np.sqrt(((P - y) ** 2).mean()) for P, y in zip(runs[t]['P'], Y)] for t in tags], 0)
def seedmean_pred(tags): return [np.mean([runs[t]['P'][i] for t in tags], 0) for i in range(len(Y))]

if 'mlp_est' in groups and 'gnn_est' in groups:
    rm, rg = scene_rmse(groups['mlp_est']), scene_rmse(groups['gnn_est'])
    diff = rg - rm; wins = int((diff < 0).sum())
    try:
        from scipy.stats import wilcoxon; pval = float(wilcoxon(rg, rm).pvalue)
    except Exception: pval = float('nan')
    md += ['', '## Paired per-scene comparison (estimated MRT, seed-mean per-scene RMSE, 45 test scenes)',
           f'- GNN lower RMSE on {wins}/45 scenes; median diff (GNN − MLP) {np.median(diff):+.3f} °C; mean {diff.mean():+.3f} °C; Wilcoxon p = {pval:.3g}']
    bh = []
    for s in test_ids:
        b = sc[s]['buildings']; bh.append(1 - sum(bool(x.get('height_from_tag')) for x in b) / max(len(b), 1))
    bh = np.array(bh)
    with open(AN / 'per_scene.csv', 'w') as fo:
        fo.write('scenario_id,n_air,share_default_height,rmse_mlp,rmse_gnn,diff_gnn_minus_mlp\n')
        for i, s in enumerate(test_ids): fo.write(f'{s},{Y[i].shape[0]},{bh[i]:.3f},{rm[i]:.4f},{rg[i]:.4f},{diff[i]:+.4f}\n')

    PM, PG = seedmean_pred(groups['mlp_est']), seedmean_pred(groups['gnn_est'])
    # worst 5 (by mean of both models)
    order = np.argsort(-(rm + rg) / 2); worst = order[:5]
    md += ['', '## Worst 5 test scenes (seed-mean RMSE °C)', '| scene | MLP | GNN | share default-height bldgs |', '|---|---|---|---|']
    md += [f'| {test_ids[i]} | {rm[i]:.2f} | {rg[i]:.2f} | {bh[i]:.0%} |' for i in worst]
    # error by hour
    eh = lambda P: [np.sqrt(np.mean(np.concatenate([(p[:, t] - y[:, t]) ** 2 for p, y in zip(P, Y)]))) for t in range(len(hours))]
    hm, hg = eh(PM), eh(PG)
    with open(AN / 'error_by_hour.csv', 'w') as fo:
        fo.write('hour,rmse_mlp,rmse_gnn\n'); [fo.write(f'{hr},{a:.4f},{b:.4f}\n') for hr, a, b in zip(hours, hm, hg)]
    # hot tail
    pm_, pg_ = np.concatenate([x.ravel() for x in PM]), np.concatenate([x.ravel() for x in PG])
    q = np.quantile(y_all, 0.9); hot = y_all >= q
    tm, tg = metrics(pm_[hot], y_all[hot]), metrics(pg_[hot], y_all[hot])
    md += ['', f'## Hot tail (truth UTCI ≥ {q:.1f} °C, top 10%, n={hot.sum()})',
           f'- MLP RMSE {tm["RMSE"]:.2f}, bias {np.mean(pm_[hot]-y_all[hot]):+.2f} °C; GNN RMSE {tg["RMSE"]:.2f}, bias {np.mean(pg_[hot]-y_all[hot]):+.2f} °C',
           '', '## Error by hour (RMSE °C)', '| hour | MLP | GNN |', '|---|---|---|']
    md += [f'| {hr}:00 | {a:.2f} | {b:.2f} |' for hr, a, b in zip(hours, hm, hg)]
    rc = np.corrcoef(bh, rm)[0, 1], np.corrcoef(bh, rg)[0, 1]
    md += ['', f'## Default-height share vs scene RMSE: Pearson r = {rc[0]:+.2f} (MLP), {rc[1]:+.2f} (GNN)']

    # ---- figures --------------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].scatter(rm, rg, s=18, c='#4C72B0'); lim = [0, max(rm.max(), rg.max()) * 1.05]; ax[0].plot(lim, lim, 'k--', lw=.8)
    ax[0].set(xlabel='MLP per-scene RMSE (°C)', ylabel='GNN per-scene RMSE (°C)', title=f'Paired, 45 test scenes (GNN better on {wins})', xlim=lim, ylim=lim)
    ax[1].plot(hours, hm, 'o-', label='MLP'); ax[1].plot(hours, hg, 's-', label='GNN'); ax[1].legend()
    ax[1].set(xlabel='Hour', ylabel='RMSE (°C)', title='Error by hour (estimated MRT)')
    ax[2].scatter(bh, rm, s=16, label='MLP'); ax[2].scatter(bh, rg, s=16, marker='s', label='GNN'); ax[2].legend()
    ax[2].set(xlabel='Share of buildings with default height', ylabel='Scene RMSE (°C)', title='Error vs untagged building heights')
    fig.tight_layout(); fig.savefig(AN / 'overview.png', dpi=160); plt.close(fig)

    typical = order[len(order) // 2]
    sel = list(worst[:3]) + [typical]
    tmax = int(np.argmax(np.mean(np.stack([y.mean(0) for y in Y]), 0)))   # hottest hour on average
    fig, ax = plt.subplots(len(sel), 3, figsize=(13, 4 * len(sel)))
    for r_, i in enumerate(sel):
        xy, y = XY[i], Y[i][:, tmax]
        e_m, e_g = PM[i][:, tmax] - y, PG[i][:, tmax] - y; v = max(np.abs(e_m).max(), np.abs(e_g).max())
        a0 = ax[r_, 0].scatter(xy[:, 0], xy[:, 1], c=y, cmap='inferno', s=10); plt.colorbar(a0, ax=ax[r_, 0])
        ax[r_, 0].set_title(f'scene {test_ids[i]} truth UTCI {hours[tmax]}:00' + (' (typical)' if i == typical else ' (worst)'))
        for c, e, nm in ((1, e_m, 'MLP'), (2, e_g, 'GNN')):
            a1 = ax[r_, c].scatter(xy[:, 0], xy[:, 1], c=e, cmap='RdBu_r', vmin=-v, vmax=v, s=10); plt.colorbar(a1, ax=ax[r_, c])
            ax[r_, c].set_title(f'{nm} pred − truth (RMSE {np.sqrt((e**2).mean()):.2f} °C)')
        for c in range(3): ax[r_, c].set_aspect('equal'); ax[r_, c].set_xticks([]); ax[r_, c].set_yticks([])
    fig.tight_layout(); fig.savefig(AN / 'error_maps.png', dpi=130); plt.close(fig)

(RES / 'summary.md').write_text('\n'.join(md), encoding='utf-8'); print('\n'.join(md))
