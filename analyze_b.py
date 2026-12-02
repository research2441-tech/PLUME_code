import pickle, json, numpy as np
from scipy.stats import wilcoxon
L = lambda n: pickle.load(open(n, 'rb'))
out = {}
S1 = L('results/s1.pkl')
out['s1'] = {}
for name in ['prior', 'gbr', 'mlp', 'mlp_phys', 'plume']:
    ks = [k for k in S1 if k[0] == name]
    out['s1'][name] = {sp: {m: float(np.mean([S1[k]['res'][sp][m] for k in ks])) for m in S1[ks[0]]['res'][sp]} for sp in ['test', 'extrap_wind', 'extrap_dense']}
    out['s1'][name]['sd'] = {sp: float(np.std([S1[k]['res'][sp]['log_mae'] for k in ks])) for sp in ['test', 'extrap_wind', 'extrap_dense']}
    out['s1'][name]['ttrain'] = float(np.mean([S1[k]['ttrain'] for k in ks]))
E = L('results/s1_eff.pkl')
out['eff'] = {name: {str(n): {sp: [float(np.mean([E[(name, n, s, sp)]['log_mae'] for s in range(3)])), float(np.std([E[(name, n, s, sp)]['log_mae'] for s in range(3)]))] for sp in ['test', 'extrap_wind']} for n in [250, 500, 1000, 2000, 3000]} for name in ['mlp_phys', 'plume']}
S2 = L('results/s2.pkl')
names = ['fixed', 'nominal', 'robust_prior', 'robust_mlp', 'mlp_cal', 'plume_uncal', 'plume_nocvar', 'plume', 'eps=0.05', 'eps=0.2', 'cap=0.2', 'cap=0.5', 'S=8', 'S=16']
out['s2'] = {}
for rg in ['calm', 'moderate', 'gusty', 'all']:
    rs = [s for s in S2 if s['regime'] == rg or rg == 'all']
    out['s2'][rg] = {}
    for n in names:
        out['s2'][rg][n] = dict(success=float(np.mean([r['res'][n]['success'] for r in rs])), Q=float(np.mean([min(r['res'][n]['Q'], 1000) for r in rs])),
                               Qmed=float(np.median([r['res'][n]['Q'] for r in rs])), drift_mass=float(np.mean([r['res'][n]['drift_mass'] for r in rs])),
                               eta=float(np.mean([np.mean(r['res'][n]['eta']) for r in rs])), drift=float(np.mean([np.mean(r['res'][n]['drift']) for r in rs])),
                               canopy=float(np.mean([r['res'][n]['canopy'] for r in rs])),
                               Qtrue=float(np.median([1 / max(np.quantile(r['res'][n]['eta'], 0.1), 1e-3) for r in rs])),
                               cvar_drift=float(np.mean([np.mean(np.sort(r['res'][n]['drift'])[-2:]) for r in rs])))
# paired tests over 90 cluster-regime cases
tests = {}
for other in ['mlp_cal', 'robust_mlp', 'robust_prior', 'fixed', 'plume_nocvar']:
    a = np.array([min(r['res']['plume']['Q'], 1000) for r in S2]); b = np.array([min(r['res'][other]['Q'], 1000) for r in S2])
    d = b - a
    w = wilcoxon(a, b) if np.any(d != 0) else None
    tests[other] = dict(Q_ratio=float(np.median(a / b)), p=float(w.pvalue) if w else 1.0, wins=int((d > 0).sum()), n=len(d))
a = np.array([r['res']['plume']['drift_mass'] for r in S2]); b = np.array([r['res']['plume_nocvar']['drift_mass'] for r in S2])
tests['cvar_drift'] = dict(p=float(wilcoxon(a, b).pvalue) if np.any(a != b) else 1.0, mean_a=float(a.mean()), mean_b=float(b.mean()), changed=int((a != b).sum()))
a = np.array([r['res']['plume']['Qtrue'] if 'Qtrue' in r['res']['plume'] else 1 / max(np.quantile(r['res']['plume']['eta'], 0.1), 1e-3) for r in S2])
b = np.array([1 / max(np.quantile(r['res']['mlp_cal']['eta'], 0.1), 1e-3) for r in S2])
tests['Qtrue_vs_mlp'] = dict(p=float(wilcoxon(a, b).pvalue), med_a=float(np.median(a)), med_b=float(np.median(b)), wins=int((b > a).sum()))
out['tests'] = tests
# chosen pose statistics
poses = {}
for rg in ['calm', 'moderate', 'gusty']:
    P = np.array([r['res']['plume']['pose'] for r in S2 if r['regime'] == rg])
    poses[rg] = dict(h=float(P[:, 0].mean()), s=float(P[:, 1].mean()), tilt=float(P[:, 2].mean()), vmd=float(P[:, 3].mean()),
                     vmd_counts={str(v): int((P[:, 3] == v).sum()) for v in [80, 120, 170, 230]}, tilt_counts={str(v): int((P[:, 2] == v).sum()) for v in [0, 8, 16, 24]})
out['poses'] = poses
out['time'] = dict(feat=float(np.mean([s['t']['feat'] for s in S2])), pred_plume=float(np.mean([s['t']['pred']['plume'] for s in S2])),
                   pred_mlp=float(np.mean([s['t']['pred']['mlp'] for s in S2])), dec=float(np.mean([s['t']['dec'] for s in S2])))
out['eta_fix'] = float(L('results/eta_fix.pkl'))
S4 = L('results/s4.pkl')
out['trend'] = {f'{k[0]}_{k[1]}' + (f'_{k[2]}' if len(k) > 2 else ''): v.tolist() for k, v in S4.items()}
R = L('results/resid.pkl')
out['resid'] = {k: dict(n=len(v), q10=float(np.quantile(v, 0.1)), q50=float(np.median(v)), sd=float(np.std(v))) for k, v in R.items()}
json.dump(out, open('numbers_b.json', 'w'), indent=1, default=float)
print(json.dumps(out['tests'], indent=1)); print(out['poses']); print(out['time']); print(out['resid'])
