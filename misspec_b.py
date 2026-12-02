import numpy as np, pickle, time
from multiprocessing import Pool
from plume import *
from experiments_b import L, REGIMES, FIXED_POSE, calibrated_choice

def job(args):
    ci, plan, true = args
    models = L('results/models.pkl'); resid = L('results/resid.pkl'); eta_fix = L('results/eta_fix.pkl')
    rng = np.random.default_rng(1000 + ci)
    sc = Scene(7000 + ci, rng.uniform(0.6, 1.4), rng.uniform(0.7, 0.97), rng.uniform(0, 2 * np.pi), rng.uniform(-0.3, 0.5))
    psi = rng.uniform(0, 2 * np.pi)
    wbar, sw = REGIMES[plan]
    winds = np.vstack([[wbar * np.cos(psi), wbar * np.sin(psi)], wind_samples(wbar, psi, sw, 0.4, 31, rng)])
    R, Fe, P0 = [], [], []
    for pose in POSE_GRID:
        for w in winds:
            p0, fe = physics_features(sc, pose, w); R.append(raw_inputs(sc, pose, w)); Fe.append(fe); P0.append(p0)
    R, Fe, P0 = np.array(R), np.array(Fe), np.array(P0)
    dec = {'fixed': (FIXED_POSE, eta_fix)}
    for name, key in [('mlp_cal', 'mlp'), ('plume', 'plume')]:
        pr = models[(key, 0)].predict(R, Fe, P0).reshape(len(POSE_GRID), 32, 4)
        k, q = calibrated_choice(pr, resid[key]); dec[name] = (tuple(POSE_GRID[k]), q)
    tw, tsw = REGIMES[true]
    wev = wind_samples(tw, psi, tsw, 0.4, 12, np.random.default_rng(5000 + ci))
    res = {}
    for name, (pose, eh) in dec.items():
        C = np.array([simulate(sc, pose, w, n=1500, seed=i) for i, w in enumerate(wev)], float); F = C / C.sum(1, keepdims=True)
        Q = 1 / max(eh, 1e-3)
        res[name] = dict(success=float(np.mean(Q * F[:, 0] >= 1)), Q=float(Q), drift_mass=float(Q * F[:, 3].mean()))
    return dict(ci=ci, plan=plan, true=true, res=res)

if __name__ == '__main__':
    jobs = [(ci, p, t) for ci in range(20) for p, t in [('calm', 'gusty'), ('moderate', 'gusty'), ('gusty', 'calm')]]
    t0 = time.time()
    with Pool(2) as p:
        out = p.map(job, jobs, chunksize=1)
    pickle.dump(out, open('results/misspec.pkl', 'wb')); print('misspec', round(time.time() - t0))
