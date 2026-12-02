"""Reliability of the residual-calibrated lower quantile of target efficiency on held-out releases."""
import numpy as np, pickle
from experiments_b import arr, L

def run():
    models = L('results/models.pkl'); resid = L('results/resid.pkl')
    eps_grid = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
    out = {}
    for split in ['test', 'extrap_wind', 'extrap_dense']:
        R, Fe, P0, C = arr(L(f'data_{split}.pkl')); F = C / C.sum(1, keepdims=True)
        for name in ['mlp', 'plume']:
            pr = models[(name, 0)].predict(R, Fe, P0)[:, 0]
            sel = pr > 0.05
            t = F[sel, 0]; p = pr[sel]
            miss_cal, miss_unc = [], []
            for e in eps_grid:
                qr = np.quantile(resid[name], e)
                lb = (p + 2e-3) * np.exp(qr) - 2e-3
                miss_cal.append(float(np.mean(t < lb)))
                miss_unc.append(float(np.mean(t < p)))
            out[(split, name)] = dict(n=int(sel.sum()), eps=eps_grid, cal=miss_cal, unc=miss_unc)
            print(split, name, int(sel.sum()), [round(x, 3) for x in miss_cal])
    pickle.dump(out, open('results/reliab.pkl', 'wb'))

if __name__ == '__main__':
    run()
