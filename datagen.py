import numpy as np, pickle, sys, time
from multiprocessing import Pool
from plume import *

def sample_cfg(rng, split):
    if split == 'extrap_wind':
        dens = rng.uniform(0.6, 1.4); wsp = rng.uniform(3.0, 5.0)
    elif split == 'extrap_dense':
        dens = rng.uniform(1.4, 2.0); wsp = rng.uniform(0.0, 3.0)
    else:
        dens = rng.uniform(0.6, 1.4); wsp = rng.uniform(0.0, 3.0)
    ang = rng.uniform(0, 2 * np.pi)
    return dict(tree=int(rng.integers(0, 10 ** 6)), density=dens, depth=rng.uniform(0.7, 0.97), azim=rng.uniform(0, 2 * np.pi),
                elev=rng.uniform(-0.3, 0.5), pose=(rng.uniform(0.3, 1.5), rng.uniform(-0.1, 0.5), rng.uniform(0, 25), rng.uniform(70, 240)),
                wind=(wsp * np.cos(ang), wsp * np.sin(ang)), seed=int(rng.integers(0, 10 ** 6)))

def run(job):
    cfg, n = job
    sc = Scene(cfg['tree'], cfg['density'], cfg['depth'], cfg['azim'], cfg['elev'])
    c = simulate(sc, cfg['pose'], cfg['wind'], n=n, seed=cfg['seed'])
    p0, fe = physics_features(sc, cfg['pose'], cfg['wind'])
    return dict(cfg=cfg, counts=c, prior=p0, feats=fe, raw=raw_inputs(sc, cfg['pose'], cfg['wind']))

if __name__ == '__main__':
    rng = np.random.default_rng(2026)
    plan = [('train', 3000, 2000), ('val', 500, 2000), ('test', 600, 4000), ('extrap_wind', 400, 4000), ('extrap_dense', 400, 4000)]
    for split, k, n in plan:
        t0 = time.time()
        jobs = [(sample_cfg(rng, split), n) for _ in range(k)]
        with Pool(2) as p:
            out = p.map(run, jobs, chunksize=8)
        pickle.dump(out, open(f'data_{split}.pkl', 'wb'))
        print(split, len(out), round(time.time() - t0), 's', flush=True)
