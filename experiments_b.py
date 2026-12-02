"""PLUME experiments: surrogate accuracy (S1), data efficiency, gust-robust decisions (S2), sensitivity (S3), trends (S4)."""
import numpy as np, pickle, time, sys, os
from multiprocessing import Pool
from scipy.stats import spearmanr
from plume import *

L = lambda n: pickle.load(open(n, 'rb'))


def arr(D):
    R = np.array([d['raw'] for d in D]); Fe = np.array([d['feats'] for d in D]); P0 = np.array([d['prior'] for d in D])
    C = np.array([d['counts'] for d in D], float)
    return R, Fe, P0, C


def metrics(pred, C):
    F = C / C.sum(1, keepdims=True)
    t, tp = F[:, 0], pred[:, 0]
    lerr = np.abs(np.log10(np.maximum(tp, 1e-3)) - np.log10(np.maximum(t, 1e-3)))
    rel = np.abs(tp - t) / np.maximum(t, 0.01)
    dev = -(C * np.log(np.maximum(pred / np.maximum(pred.sum(1, keepdims=True), 1e-12), 1e-12))).sum() / C.sum()
    ent = -(C * np.log(np.maximum(F, 1e-12))).sum() / C.sum()
    return dict(log_mae=float(lerr.mean()), rel_med=float(np.median(rel)), mae_t=float(np.abs(tp - t).mean()),
                mae_fates=float(np.abs(pred - F).mean()), rho=float(spearmanr(tp, t).correlation),
                rho_drift=float(spearmanr(pred[:, 3], F[:, 3]).correlation), excess_nll=float(dev - ent),
                cons=float(np.abs(pred.sum(1) - 1).mean()), mae_drift=float(np.abs(pred[:, 3] - F[:, 3]).mean()))


def make_model(name, seed=0):
    return {'prior': PriorOnly(), 'mlp': FateSurrogate('mlp', seed=seed), 'mlp_phys': FateSurrogate('mlp_phys', seed=seed),
            'gbr': IndepRegressor(), 'plume': FateSurrogate('plume', seed=seed)}[name]


def s1():
    tr, va = L('data_train.pkl'), L('data_val.pkl')
    tests = {k: L(f'data_{k}.pkl') for k in ['test', 'extrap_wind', 'extrap_dense']}
    Rt, Ft, Pt, Ct = arr(tr); Rv, Fv, Pv, Cv = arr(va)
    out = {}
    models = {}
    for name in ['prior', 'gbr', 'mlp', 'mlp_phys', 'plume']:
        for seed in ([0] if name in ('prior', 'gbr') else [0, 1, 2]):
            t0 = time.time()
            m = make_model(name, seed).fit(Rt, Ft, Pt, Ct, Rv, Fv, Pv, Cv)
            ttrain = time.time() - t0
            res = {}
            for k, D in tests.items():
                R, Fe, P0, C = arr(D)
                t0 = time.time(); pr = m.predict(R, Fe, P0); tpred = (time.time() - t0) / len(R)
                res[k] = metrics(pr, C); res[k]['lat_us'] = tpred * 1e6
            out[(name, seed)] = dict(res=res, ttrain=ttrain)
            models[(name, seed)] = m
            print(name, seed, {k: round(v['log_mae'], 3) for k, v in res.items()}, flush=True)
    pickle.dump(out, open('results/s1.pkl', 'wb'))
    pickle.dump(models, open('results/models.pkl', 'wb'))
    # data efficiency
    eff = {}
    for n in [250, 500, 1000, 2000, 3000]:
        for name in ['mlp_phys', 'plume']:
            for seed in [0, 1, 2]:
                idx = np.random.default_rng(seed).permutation(len(Rt))[:n]
                m = make_model(name, seed).fit(Rt[idx], Ft[idx], Pt[idx], Ct[idx], Rv, Fv, Pv, Cv)
                for k in ['test', 'extrap_wind']:
                    R, Fe, P0, C = arr(tests[k])
                    eff[(name, n, seed, k)] = metrics(m.predict(R, Fe, P0), C)
        print('eff', n, flush=True)
    pickle.dump(eff, open('results/s1_eff.pkl', 'wb'))


REGIMES = {'calm': (0.8, 0.4), 'moderate': (2.0, 0.7), 'gusty': (3.0, 1.2)}
FIXED_POSE = (0.7, 0.2, 8, 150)


def calib_fixed():
    """Offline calibration of the fixed-parameter practice: median efficiency of the fixed pose in calm air."""
    eff = []
    for s in range(10):
        rng = np.random.default_rng(500 + s)
        sc = Scene(9000 + s, rng.uniform(0.6, 1.4), rng.uniform(0.7, 0.97), rng.uniform(0, 2 * np.pi), rng.uniform(-0.3, 0.5))
        for r in range(4):
            w = wind_samples(0.8, rng.uniform(0, 2 * np.pi), 0.4, 0.4, 1, rng)[0]
            c = simulate(sc, FIXED_POSE, w, n=1500, seed=r)
            eff.append(c[0] / c.sum())
    return float(np.median(eff))


def residuals():
    """Empirical log-residuals of target efficiency on the validation set (configurations whose
    predicted efficiency exceeds 0.05), used to widen the predictive distribution."""
    models = L('results/models.pkl'); va = L('data_val.pkl')
    R, Fe, P0, C = arr(va); F = C / C.sum(1, keepdims=True)
    out = {}
    for name in ['mlp', 'plume']:
        pr = models[(name, 0)].predict(R, Fe, P0)[:, 0]
        sel = pr > 0.05
        out[name] = np.log(F[sel, 0] + 2e-3) - np.log(pr[sel] + 2e-3)
    pickle.dump(out, open('results/resid.pkl', 'wb'))
    return out


def calibrated_choice(pred, resid, eps=0.1, rng=None, draws=200, alpha=0.9, drift_cap=0.30):
    """eps-quantile of eta_hat(theta, w) * exp(r) with w over wind samples and r over residuals,
    maximised over poses whose CVaR_alpha of predicted drift stays below the cap."""
    rng = np.random.default_rng(0) if rng is None else rng
    r = rng.choice(resid, (draws,))
    tg = pred[:, :, 0][:, :, None] * np.exp(r)[None, None, :]
    q = np.quantile(tg.reshape(len(pred), -1), eps, axis=1)
    dr = np.sort(pred[:, :, 3], axis=1); kk = int(np.ceil(alpha * dr.shape[1]))
    cvar = dr[:, kk:].mean(1) if kk < dr.shape[1] else dr[:, -1]
    if (cvar <= drift_cap).any():
        q = np.where(cvar <= drift_cap, q, -1)
    k = int(np.argmax(q)); return k, q[k]


def s2_job(args):
    ci, regime = args
    models = L('results/models.pkl')
    resid = L('results/resid.pkl')
    eta_fix = L('results/eta_fix.pkl')
    rng = np.random.default_rng(1000 + ci)
    sc = Scene(7000 + ci, rng.uniform(0.6, 1.4), rng.uniform(0.7, 0.97), rng.uniform(0, 2 * np.pi), rng.uniform(-0.3, 0.5))
    wbar, sw = REGIMES[regime]
    psi = rng.uniform(0, 2 * np.pi)
    S = 32
    winds = wind_samples(wbar, psi, sw, 0.4, S - 1, rng)
    winds = np.vstack([[wbar * np.cos(psi), wbar * np.sin(psi)], winds])       # first sample = mean wind
    t0 = time.time()
    R, Fe, P0 = [], [], []
    for pose in POSE_GRID:
        for w in winds:
            p0, fe = physics_features(sc, pose, w); R.append(raw_inputs(sc, pose, w)); Fe.append(fe); P0.append(p0)
    R, Fe, P0 = np.array(R), np.array(Fe), np.array(P0)
    tfeat = time.time() - t0
    preds, tpred = {}, {}
    for name in ['prior', 'mlp', 'plume']:
        t0 = time.time(); preds[name] = models[(name, 0)].predict(R, Fe, P0).reshape(len(POSE_GRID), S, 4); tpred[name] = time.time() - t0
    decisions = {}
    decisions['fixed'] = (FIXED_POSE, eta_fix)
    k, q = choose_pose(preds['plume'], 'nominal'); decisions['nominal'] = (tuple(POSE_GRID[k]), preds['plume'][k, 0, 0])
    k, q = choose_pose(preds['prior'], 'robust'); decisions['robust_prior'] = (tuple(POSE_GRID[k]), q)
    k, q = choose_pose(preds['mlp'], 'robust'); decisions['robust_mlp'] = (tuple(POSE_GRID[k]), q)
    k, q = choose_pose(preds['plume'], 'robust_nocvar'); decisions['plume_nocvar'] = (tuple(POSE_GRID[k]), q)
    t0 = time.time(); k, q = choose_pose(preds['plume'], 'robust'); tdec = time.time() - t0
    decisions['plume_uncal'] = (tuple(POSE_GRID[k]), q)
    k, q = calibrated_choice(preds['plume'], resid['plume']); decisions['plume'] = (tuple(POSE_GRID[k]), q)
    k, q = calibrated_choice(preds['mlp'], resid['mlp']); decisions['mlp_cal'] = (tuple(POSE_GRID[k]), q)
    # sensitivity variants of the PLUME rule
    sens = {}
    for eps in [0.05, 0.2]:
        k, q = calibrated_choice(preds['plume'], resid['plume'], eps=eps); sens[f'eps={eps}'] = (tuple(POSE_GRID[k]), q)
    for cap in [0.2, 0.5]:
        k, q = calibrated_choice(preds['plume'], resid['plume'], drift_cap=cap); sens[f'cap={cap}'] = (tuple(POSE_GRID[k]), q)
    k, q = calibrated_choice(preds['plume'], resid['plume'], drift_cap=10.0); decisions['plume_nocvar'] = (tuple(POSE_GRID[k]), q)
    for Ssub in [8, 16]:
        k, q = calibrated_choice(preds['plume'][:, :Ssub], resid['plume']); sens[f'S={Ssub}'] = (tuple(POSE_GRID[k]), q)
    # evaluate with the teacher under fresh gust draws
    ev_rng = np.random.default_rng(5000 + ci)
    wev = wind_samples(wbar, psi, sw, 0.4, 12, ev_rng)
    cache = {}
    def ev(pose):
        if pose not in cache:
            cache[pose] = np.array([simulate(sc, pose, w, n=1500, seed=i) for i, w in enumerate(wev)], float)
        return cache[pose]
    res = {}
    for name, (pose, eta_hat) in list(decisions.items()) + list(sens.items()):
        C = ev(pose); F = C / C.sum(1, keepdims=True)
        Q = 1.0 / max(eta_hat, 1e-3)
        res[name] = dict(pose=pose, eta_hat=float(eta_hat), Q=float(Q), eta=F[:, 0].tolist(), drift=F[:, 3].tolist(),
                         success=float(np.mean(Q * F[:, 0] >= 1.0)), drift_mass=float(Q * F[:, 3].mean()), canopy=float(F[:, 1].mean()))
    return dict(ci=ci, regime=regime, depth=sc.depth, density=sc.density, res=res, t=dict(feat=tfeat, pred=tpred, dec=tdec))


def s2():
    residuals()
    if not os.path.exists('results/eta_fix.pkl'):
        pickle.dump(calib_fixed(), open('results/eta_fix.pkl', 'wb'))
    jobs = [(ci, rg) for ci in range(30) for rg in REGIMES]
    t0 = time.time()
    with Pool(2) as p:
        out = p.map(s2_job, jobs, chunksize=1)
    pickle.dump(out, open('results/s2.pkl', 'wb'))
    print('s2', len(out), round(time.time() - t0), 's')


def s4():
    """Physical trend checks of the teacher: drift vs wind and droplet size, efficiency vs height."""
    out = {}
    rng = np.random.default_rng(3)
    scs = [Scene(8000 + s, 1.0, 0.85, rng.uniform(0, 6.28), 0.15) for s in range(6)]
    for w in [0, 1, 2, 3, 4]:
        for d in [80, 150, 230]:
            F = np.array([simulate(sc, (0.7, 0.2, 8, d), (w, 0.0), n=1500, seed=k) for k, sc in enumerate(scs)], float)
            out[('wind', w, d)] = (F / F.sum(1, keepdims=True)).mean(0)
    for h in [0.3, 0.5, 0.7, 0.9, 1.2, 1.5]:
        for s_, t_ in [(0.05, 8), (0.2, 24)]:
            F = np.array([simulate(sc, (h, s_, t_, 150), (0.0, 0.0), n=1500, seed=k) for k, sc in enumerate(scs)], float)
            out[('height', h, s_)] = (F / F.sum(1, keepdims=True)).mean(0)
    pickle.dump(out, open('results/s4.pkl', 'wb'))
    print('s4 done')


if __name__ == '__main__':
    os.makedirs('results', exist_ok=True)
    for w in sys.argv[1:]:
        globals()[w]()
