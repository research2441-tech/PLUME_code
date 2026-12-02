import numpy as np, pickle, time
from multiprocessing import Pool
from plume import *
from experiments_b import arr, make_model, L, metrics

def conv_job(i):
    rng = np.random.default_rng(300 + i)
    sc = Scene(6000 + i, rng.uniform(0.6, 1.4), rng.uniform(0.7, 0.97), rng.uniform(0, 6.28), rng.uniform(-0.3, 0.5))
    pose = (rng.choice([0.3, 0.5, 0.7]), rng.choice([0.05, 0.2]), rng.choice([8, 24]), rng.choice([120, 170, 230]))
    w = (rng.uniform(-2, 2), rng.uniform(-2, 2))
    out = {}
    for n in [500, 1000, 2000, 4000]:
        e = [simulate(sc, pose, w, n=n, seed=s)[0] / n for s in range(6)]
        out[n] = (np.mean(e), np.std(e, ddof=1))
    return out

if __name__ == '__main__':
    t0 = time.time()
    with Pool(2) as p:
        conv = p.map(conv_job, range(12))
    pickle.dump(conv, open('results/conv.pkl', 'wb')); print('conv', round(time.time() - t0))
    # network width sensitivity
    tr, va, te, ew = L('data_train.pkl'), L('data_val.pkl'), L('data_test.pkl'), L('data_extrap_wind.pkl')
    Rt, Ft, Pt, Ct = arr(tr); Rv, Fv, Pv, Cv = arr(va)
    from plume import FateSurrogate
    width = {}
    for hid in [(32, 32), (64, 64), (128, 128), (64, 64, 64)]:
        for seed in [0, 1]:
            t0 = time.time(); m = FateSurrogate('plume', hidden=hid, seed=seed).fit(Rt, Ft, Pt, Ct, Rv, Fv, Pv, Cv); tt = time.time() - t0
            for k, D in [('test', te), ('extrap_wind', ew)]:
                R, Fe, P0, C = arr(D); width[(hid, seed, k)] = dict(**metrics(m.predict(R, Fe, P0), C), ttrain=tt, params=sum(w.size for w in m.net.W) + sum(b.size for b in m.net.b))
        print('width', hid, flush=True)
    pickle.dump(width, open('results/width.pkl', 'wb'))
    # error breakdown by wind speed and droplet size on test + extrap_wind
    models = L('results/models.pkl')
    D = te + ew
    R, Fe, P0, C = arr(D); F = C / C.sum(1, keepdims=True)
    ws = np.hypot(R[:, 4], R[:, 5]); vmd = R[:, 3] * 150
    brk = {}
    for name in ['mlp', 'mlp_phys', 'plume', 'gbr']:
        pr = models[(name, 0)].predict(R, Fe, P0)[:, 0]
        le = np.abs(np.log10(np.maximum(pr, 1e-3)) - np.log10(np.maximum(F[:, 0], 1e-3)))
        brk[name] = dict(wind=[float(le[(ws >= a) & (ws < b)].mean()) for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5.1)]],
                         vmd=[float(le[(vmd >= a) & (vmd < b)].mean()) for a, b in [(70, 110), (110, 150), (150, 190), (190, 241)]],
                         drift_mae=[float(np.abs(models[(name, 0)].predict(R, Fe, P0)[:, 3] - F[:, 3])[(ws >= a) & (ws < b)].mean()) for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5.1)]])
    pickle.dump(brk, open('results/breakdown.pkl', 'wb')); print('breakdown done')
