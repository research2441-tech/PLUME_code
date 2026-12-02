"""PLUME: physics-anchored downwash-pollen plume surrogate and gust-robust hover-pose optimisation.
Reduced-order Lagrangian teacher simulator, analytic plume prior, hybrid surrogate, robust optimiser."""
import numpy as np
from scipy.special import expit, logsumexp

RHO_A, MU_A, G = 1.2, 1.8e-5, 9.81
RHO_P = 1000.0                      # aqueous pollen suspension droplets
R_ROT = 0.35                        # equivalent actuator-disc radius (m)
MASS = 5.0                          # take-off mass (kg)
V_H = np.sqrt(MASS * G / (2 * RHO_A * np.pi * R_ROT ** 2))   # momentum-theory induced velocity
CD = 0.25                           # canopy drag coefficient
GPROJ = 0.5
R_CL = 0.035                        # flower-cluster capture radius (m)
A_FL = 70.0                         # petal area density inside a cluster (m^2/m^3)
VOX = 0.05
FATES = ['target', 'canopy', 'ground', 'drift']


def impaction(stk):
    return (stk / (stk + 0.5)) ** 2


def tau_p(d):
    return RHO_P * d ** 2 / (18 * MU_A)


# ------------------------------------------------------------------ canopy and cluster scene
class Scene:
    """Single tree canopy (ellipsoid leaf-area field) with one target cluster."""

    def __init__(self, seed, density=1.0, depth=0.85, azim=0.0, elev=0.15):
        rng = np.random.default_rng(seed)
        self.c = np.array([0.0, 0.0, 1.75]); self.ax = np.array([0.8, 0.75, 0.95]) * rng.uniform(0.92, 1.08, 3)
        n = [int(2 * 1.25 / VOX), int(2 * 1.25 / VOX), int(3.2 / VOX)]
        self.org = np.array([-1.25, -1.25, 0.0])
        g = [self.org[i] + (np.arange(n[i]) + 0.5) * VOX for i in range(3)]
        X, Y, Z = np.meshgrid(*g, indexing='ij')
        rho = np.sqrt(((X - self.c[0]) / self.ax[0]) ** 2 + ((Y - self.c[1]) / self.ax[1]) ** 2 + ((Z - self.c[2]) / self.ax[2]) ** 2)
        lad = density * 2.2 * (0.55 + 0.9 * np.clip(rho, 0, 1) ** 2) * rng.lognormal(0, 0.35, X.shape)
        self.lad = np.where(rho < 1.0, lad, 0.0)
        self.density, self.depth = density, depth
        d = np.array([np.cos(azim) * np.cos(elev), np.sin(azim) * np.cos(elev), np.sin(elev)])
        self.cluster = self.c + depth * self.ax * d
        h = np.array([d[0], d[1], 0.0]); self.radial_h = h / np.linalg.norm(h)

    def lad_at(self, x):
        idx = np.floor((x - self.org) / VOX).astype(int)
        n = self.lad.shape
        ok = np.all((idx >= 0) & (idx < np.array(n)), axis=-1)
        idx = np.clip(idx, 0, np.array(n) - 1)
        return np.where(ok, self.lad[idx[..., 0], idx[..., 1], idx[..., 2]], 0.0)

    def inside_depth(self, x):
        rho = np.sqrt((((x - self.c) / self.ax) ** 2).sum(-1))
        return np.clip(1 - rho, 0, 1) * self.ax.mean()


# ------------------------------------------------------------------ pose geometry
def pose_geometry(sc, pose):
    """pose = (h above cluster, s horizontal outward offset, tilt deg toward cluster, droplet VMD um)."""
    h, s, tilt, vmd = pose
    rotor = sc.cluster + sc.radial_h * s + np.array([0, 0, h + 0.1])
    t = np.radians(tilt)
    axis = -np.cos(t) * np.array([0, 0, 1.0]) - np.sin(t) * sc.radial_h
    axis /= np.linalg.norm(axis)
    nozzle = rotor + 0.1 * axis
    return nozzle, axis


def axis_leaf_profile(sc, nozzle, axis, L=3.0, n=300):
    z = np.linspace(0, L, n)
    pts = nozzle[None] + z[:, None] * axis[None]
    a = sc.lad_at(pts)
    cum = np.concatenate([[0], np.cumsum(0.5 * (a[1:] + a[:-1]) * np.diff(z))])
    return z, cum


def jet_speed(zeta):
    v_j, x0 = 1.4 * V_H, 2.5 * R_ROT
    return np.where(zeta < x0, v_j, v_j * x0 / np.maximum(zeta, 1e-6))


def jet_width(zeta):
    return 0.8 * R_ROT + 0.12 * np.maximum(zeta, 0)


# ------------------------------------------------------------------ Lagrangian teacher
def simulate(sc, pose, wind, n=2000, dt=0.002, T=1.6, seed=0, return_tracks=False):
    """wind = (w_par, w_perp): horizontal wind along the outward approach direction and across it.
    Returns fate counts (target, canopy, ground, drift)."""
    rng = np.random.default_rng(seed)
    h, s, tilt, vmd = pose
    nozzle, axis = pose_geometry(sc, pose)
    zgrid, cum = axis_leaf_profile(sc, nozzle, axis)
    perp_h = np.cross(np.array([0, 0, 1.0]), sc.radial_h)
    W = wind[0] * sc.radial_h + wind[1] * perp_h
    d = np.exp(np.log(vmd * 1e-6) + 0.34 * rng.normal(size=n))           # GSD 1.4
    tp = tau_p(d)
    x = nozzle[None] + rng.normal(0, 0.03, (n, 3))
    v = jet_speed(0.0) * axis[None] * rng.uniform(0.7, 1.0, (n, 1))
    turb = np.zeros((n, 3))
    alive = np.ones(n, bool); fate = np.full(n, 3)
    steps = int(T / dt)
    trk = []
    for it in range(steps):
        idx = np.where(alive)[0]
        if len(idx) == 0:
            break
        xa, va = x[idx], v[idx]
        rel = xa - nozzle
        zeta = rel @ axis
        rvec = rel - zeta[:, None] * axis[None]
        r2 = (rvec ** 2).sum(1)
        b = jet_width(zeta)
        Lam = np.interp(np.clip(zeta, 0, zgrid[-1]), zgrid, cum)
        Uc = jet_speed(zeta) * np.exp(-0.5 * CD * Lam) * (zeta > -0.05)
        u = (Uc * np.exp(-r2 / b ** 2))[:, None] * axis[None]
        din = sc.inside_depth(xa)
        lad_here = sc.lad_at(xa)
        u = u + W[None] * np.exp(-0.5 * CD * 2.2 * sc.density * din)[:, None]
        speed = np.linalg.norm(u, axis=1)
        sig = 0.15 * speed + 0.25
        TL = 0.05
        turb[idx] = turb[idx] * np.exp(-dt / TL) + sig[:, None] * np.sqrt(1 - np.exp(-2 * dt / TL)) * rng.normal(size=(len(idx), 3))
        ueff = u + turb[idx] - np.array([0, 0, G]) * tp[idx][:, None]
        f = np.exp(-dt / tp[idx])[:, None]
        vn = ueff + (va - ueff) * f
        xn = xa + 0.5 * (va + vn) * dt
        x[idx], v[idx] = xn, vn
        sp = np.linalg.norm(vn, axis=1)
        relv = np.linalg.norm(vn - u, axis=1) + 0.3 * sp
        # target cluster capture
        dcl = np.linalg.norm(xn - sc.cluster, axis=1)
        inc = dcl < R_CL
        if inc.any():
            stk = tp[idx] * relv / 0.01
            pc = 1 - np.exp(-A_FL * (impaction(stk) + 0.03) * sp * dt)
            hit = inc & (rng.random(len(idx)) < pc)
            fate[idx[hit]] = 0; alive[idx[hit]] = False
        # leaves
        stl = tp[idx] * relv / 0.025
        pl = 1 - np.exp(-GPROJ * lad_here * (impaction(stl) + 0.02) * sp * dt)
        lhit = alive[idx] & (rng.random(len(idx)) < pl)
        fate[idx[lhit]] = 1; alive[idx[lhit]] = False
        gr = alive[idx] & (xn[:, 2] < 0.02)
        fate[idx[gr]] = 2; alive[idx[gr]] = False
        out = alive[idx] & ((np.abs(xn[:, :2] - sc.c[:2]).max(1) > 3.0) | (xn[:, 2] > 4.5))
        fate[idx[out]] = 3; alive[idx[out]] = False
        if return_tracks and it % 10 == 0:
            trk.append(x[:200].copy())
    counts = np.bincount(fate, minlength=4)
    return (counts, np.array(trk)) if return_tracks else counts


# ------------------------------------------------------------------ physics features and analytic prior
def physics_features(sc, pose, wind):
    """Closed-form plume quantities used both as the analytic prior and as surrogate inputs."""
    h, s, tilt, vmd = pose
    nozzle, axis = pose_geometry(sc, pose)
    zgrid, cum = axis_leaf_profile(sc, nozzle, axis)
    rel = sc.cluster - nozzle
    zc = max(rel @ axis, 0.05)
    roff = rel - zc * axis
    Lam_c = np.interp(zc, zgrid, cum)
    Lam_tot = cum[-1]
    Ucl = jet_speed(zc) * np.exp(-0.5 * CD * Lam_c)
    zz = np.linspace(0, zc, 40)
    Umean = np.mean(jet_speed(zz) * np.exp(-0.5 * CD * np.interp(zz, zgrid, cum))) + 1e-3
    ttrav = zc / Umean
    perp_h = np.cross(np.array([0, 0, 1.0]), sc.radial_h)
    W = wind[0] * sc.radial_h + wind[1] * perp_h
    Wp = W - (W @ axis) * axis
    tpv = tau_p(vmd * 1e-6)
    vs = tpv * G
    defl = Wp * ttrav * np.exp(-0.5 * CD * 2.2 * sc.density * 0.3) - np.array([0, 0, vs * ttrav])
    dperp = np.linalg.norm(roff - (defl - (defl @ axis) * axis))
    b = jet_width(zc)
    stk_c = tpv * Ucl / 0.01
    stk_l = tpv * Umean / 0.025
    screen = np.exp(-GPROJ * (impaction(stk_l) + 0.02) * Lam_c)
    f_int = min(1.0, (R_CL / b) ** 2 * 4.0) * np.exp(-dperp ** 2 / b ** 2)
    tgt = np.clip(f_int * screen * (impaction(stk_c) + 0.03) * 2.0, 1e-4, 0.5)
    can = np.clip((1 - np.exp(-GPROJ * (impaction(stk_l) + 0.02) * Lam_tot)) * (1 - tgt), 1e-3, 0.98)
    wmag = np.linalg.norm(W)
    rest = max(1 - tgt - can, 1e-3)
    drift_share = wmag / (wmag + 0.6 + 4 * vs)
    dr = max(rest * drift_share, 1e-4); gr = max(rest - dr, 1e-4)
    prior = np.array([tgt, can, gr, dr]); prior /= prior.sum()
    feats = np.array([np.log(zc), np.log1p(Lam_c), np.log1p(Lam_tot), np.log(Ucl + 1e-3), np.log(stk_c + 1e-4), np.log(stk_l + 1e-4),
                      dperp / b, np.log(b), np.log(vs + 1e-5), wmag])
    return prior, feats


def raw_inputs(sc, pose, wind):
    h, s, tilt, vmd = pose
    return np.array([h, s, tilt / 25, vmd / 150, wind[0], wind[1], sc.depth, sc.density])


# ------------------------------------------------------------------ small NumPy MLP with Adam
class MLP:
    def __init__(self, din, dout, hidden=(64, 64), seed=0, l2=1e-4):
        rng = np.random.default_rng(seed)
        dims = [din] + list(hidden) + [dout]
        self.W = [rng.normal(0, np.sqrt(2 / dims[i]), (dims[i], dims[i + 1])) for i in range(len(dims) - 1)]
        self.b = [np.zeros(dims[i + 1]) for i in range(len(dims) - 1)]
        if dout:
            self.W[-1] *= 0.1
        self.l2 = l2

    def forward(self, X):
        hs = [X]
        h = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            h = np.tanh(z) if i < len(self.W) - 1 else z
            hs.append(h)
        self.hs = hs
        return h

    def backward(self, g):
        gW, gb = [], []
        for i in reversed(range(len(self.W))):
            h_in = self.hs[i]
            gW.insert(0, h_in.T @ g + self.l2 * self.W[i]); gb.insert(0, g.sum(0))
            if i:
                g = (g @ self.W[i].T) * (1 - self.hs[i] ** 2)
        return gW, gb

    def params(self):
        return self.W + self.b


def train(model_fn, loss_grad, params, X, Y, Xv, Yv, epochs=3000, lr=3e-3, bs=256, seed=0, patience=300):
    rng = np.random.default_rng(seed)
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    best, best_p, bad, t = np.inf, None, 0, 0
    for ep in range(epochs):
        perm = rng.permutation(len(X))
        for k in range(0, len(X), bs):
            sl = perm[k:k + bs]
            grads = loss_grad(X[sl], Y[sl])
            t += 1
            for p, g, mi, vi in zip(params, grads, m, v):
                mi *= 0.9; mi += 0.1 * g; vi *= 0.999; vi += 0.001 * g * g
                p -= lr * (mi / (1 - 0.9 ** t)) / (np.sqrt(vi / (1 - 0.999 ** t)) + 1e-8)
        if ep % 20 == 0:
            vl = model_fn(Xv, Yv)
            if vl < best - 1e-6:
                best, best_p, bad = vl, [p.copy() for p in params], 0
            else:
                bad += 20
                if bad > patience:
                    break
    for p, bp in zip(params, best_p):
        p[...] = bp
    return best


class FateSurrogate:
    """Softmax over fates.  mode='plume': logits = log(prior) + MLP(raw, physics);
    'mlp': logits = MLP(raw); 'mlp_phys': MLP(raw, physics) without prior offset."""

    def __init__(self, mode='plume', hidden=(64, 64), seed=0):
        self.mode, self.hidden, self.seed = mode, hidden, seed

    def _X(self, R, Fe):
        X = R if self.mode == 'mlp' else np.c_[R, Fe]
        return (X - self.mu) / self.sd

    def fit(self, R, Fe, P0, C, Rv, Fev, P0v, Cv):
        X = R if self.mode == 'mlp' else np.c_[R, Fe]
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Xt, Xv = self._X(R, Fe), self._X(Rv, Fev)
        off = np.log(P0) if self.mode == 'plume' else np.zeros_like(P0)
        offv = np.log(P0v) if self.mode == 'plume' else np.zeros_like(P0v)
        self.net = MLP(Xt.shape[1], 4, self.hidden, self.seed)
        Y = np.c_[C, off]; Yv = np.c_[Cv, offv]
        def loss(Xb, Yb):
            z = self.net.forward(Xb) + Yb[:, 4:]
            lp = z - logsumexp(z, axis=1, keepdims=True)
            return -(Yb[:, :4] * lp).sum() / Yb[:, :4].sum()
        def lg(Xb, Yb):
            z = self.net.forward(Xb) + Yb[:, 4:]
            p = np.exp(z - logsumexp(z, axis=1, keepdims=True))
            n = Yb[:, :4].sum(1, keepdims=True)
            g = (p * n - Yb[:, :4]) / Yb[:, :4].sum()
            gW, gb = self.net.backward(g)
            return gW + gb
        train(loss, lg, self.net.params(), Xt, Y, Xv, Yv, seed=self.seed)
        return self

    def predict(self, R, Fe, P0):
        z = self.net.forward(self._X(R, Fe)) + (np.log(P0) if self.mode == 'plume' else 0)
        return np.exp(z - logsumexp(z, axis=1, keepdims=True))


class IndepRegressor:
    """Strong non-conservative baseline: gradient-boosted trees, one per fate, on logit fractions."""

    def fit(self, R, Fe, P0, C, *a):
        from sklearn.ensemble import HistGradientBoostingRegressor
        X = np.c_[R, Fe]; frac = (C + 0.5) / (C.sum(1, keepdims=True) + 2)
        self.m = [HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=0).fit(X, np.log(frac[:, k] / (1 - frac[:, k]))) for k in range(4)]
        return self

    def predict(self, R, Fe, P0):
        X = np.c_[R, Fe]
        return np.stack([expit(m.predict(X)) for m in self.m], 1)


class PriorOnly:
    def fit(self, *a): return self
    def predict(self, R, Fe, P0): return P0


# ------------------------------------------------------------------ gust-robust pose selection
POSE_GRID = np.array([(h, s, t, d) for h in [0.3, 0.5, 0.7, 0.9, 1.2, 1.5] for s in [-0.1, 0.05, 0.2, 0.35, 0.5]
                      for t in [0, 8, 16, 24] for d in [80, 120, 170, 230]], float)


def wind_samples(wbar, psi, sw, spsi, n, rng):
    sp = np.maximum(rng.normal(wbar, sw, n), 0.0)
    an = psi + rng.normal(0, spsi, n)
    return np.c_[sp * np.cos(an), sp * np.sin(an)]


def evaluate_grid(sc, model, winds, grid=POSE_GRID):
    """Predicted fate fractions for every pose x wind sample: array (P, S, 4)."""
    R, Fe, P0 = [], [], []
    for pose in grid:
        for w in winds:
            p0, fe = physics_features(sc, pose, w)
            R.append(raw_inputs(sc, pose, w)); Fe.append(fe); P0.append(p0)
    pr = model.predict(np.array(R), np.array(Fe), np.array(P0))
    return pr.reshape(len(grid), len(winds), -1)


def choose_pose(pred, rule, eps=0.1, alpha=0.9, drift_cap=0.30):
    """rule: 'robust' (max eps-quantile of target efficiency s.t. CVaR_alpha(drift) <= cap),
    'robust_nocvar', 'nominal' (max mean efficiency at the first, mean-wind sample)."""
    tgt = pred[:, :, 0]; dr = pred[:, :, 3]
    if rule == 'nominal':
        k = int(np.argmax(tgt[:, 0])); return k, tgt[k, 0]
    q = np.quantile(tgt, eps, axis=1)
    if rule == 'robust':
        srt = np.sort(dr, axis=1)
        kk = int(np.ceil(alpha * dr.shape[1]))
        cvar = srt[:, kk:].mean(1) if kk < dr.shape[1] else srt[:, -1]
        ok = cvar <= drift_cap
        if ok.any():
            q = np.where(ok, q, -1)
    k = int(np.argmax(q)); return k, q[k]
