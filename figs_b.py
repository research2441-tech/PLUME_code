import json, pickle, os, sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
sys.path.insert(0, '.')
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'], 'font.size': 8, 'axes.linewidth': 0.6,
                     'axes.labelsize': 8, 'legend.fontsize': 7, 'legend.frameon': False, 'mathtext.fontset': 'stix'})
N = json.load(open('numbers_b.json')) if os.path.exists('numbers_b.json') else {}
GR = ['0.0', '0.3', '0.5', '0.65', '0.8']
MK = ['o', 's', '^', 'D', 'v', 'P']
LS = ['-', '--', '-.', ':', (0, (5, 1))]


def box(ax, x, y, w, h, text, fill='white', bold=False, fs=6.7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.06', fc=fill, ec='black', lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal', linespacing=1.15)
    return dict(l=(x, y + h / 2), r=(x + w, y + h / 2), t=(x + w / 2, y + h), b=(x + w / 2, y))


def arrow(ax, p, q, dashed=False):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=8, lw=0.8, color='black',
                                 linestyle=(0, (4, 2)) if dashed else '-', shrinkA=0, shrinkB=0))


def line(ax, pts, dashed=False):
    xs, ys = zip(*pts); ax.plot(xs, ys, color='black', lw=0.8, linestyle=(0, (4, 2)) if dashed else '-')


def fig_arch():
    fig = plt.figure(figsize=(7.0, 3.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 14); ax.set_ylim(0, 7.2); ax.axis('off')
    W, H = 2.75, 0.95; xs = [0.45, 3.85, 7.25, 10.65]
    a1 = box(ax, xs[0], 5.75, W, H, 'Scene sampler: canopy,\ncluster, pose, wind', fill='0.92')
    a2 = box(ax, xs[1], 5.75, W, H, 'Lagrangian teacher:\ndownwash jet + droplets')
    a3 = box(ax, xs[2], 5.75, W, H, 'Fate counts: target,\ncanopy, ground, drift')
    a4 = box(ax, xs[3], 5.75, W, H, 'Multinomial deviance\nloss (training only)')
    b1 = box(ax, xs[0], 3.6, W, H, 'Closed-form plume\nfeatures (Stokes, $\\Lambda$, $U$)')
    b2 = box(ax, xs[1], 3.6, W, H, 'Analytic prior\nlogits $\\log\\mathbf{p}_0$')
    b3 = box(ax, xs[2], 3.6, W, H, 'Prior + residual logits\n$\\log\\mathbf{p}_0+g_\\psi(\\mathbf{x})$')
    b4 = box(ax, xs[3], 3.6, W, H, 'Softmax over four fates\n(exact mass balance)', fill='0.85', bold=True)
    c4 = box(ax, xs[3], 1.45, W, H, 'Calibrated predictive\nquantile of $\\eta$')
    c3 = box(ax, xs[2], 1.45, W, H, 'CVaR drift screen\nover gust samples')
    c2 = box(ax, xs[1], 1.45, W, H, 'Pose and droplet choice\n$\\theta^*$, pollen $Q^*$', fill='0.92')
    c1 = box(ax, xs[0], 1.45, W, H, 'Drone release at\ncluster $k$')
    arrow(ax, a1['r'], a2['l']); arrow(ax, a2['r'], a3['l']); arrow(ax, a3['r'], a4['l'])
    arrow(ax, a1['b'], b1['t']); arrow(ax, b1['r'], b2['l']); arrow(ax, b2['r'], b3['l']); arrow(ax, b3['r'], b4['l'])
    arrow(ax, b4['t'], a4['b'])
    # dashed reverse-mode gradient from the loss to the residual network only
    line(ax, [(a4['l'][0] + 0.25, a4['b'][1]), (a4['l'][0] + 0.25, 5.2), (b3['t'][0], 5.2)], dashed=True)
    arrow(ax, (b3['t'][0], 5.2), b3['t'], dashed=True)
    ax.text(10.0, 5.32, '$\\partial\\mathcal{L}/\\partial\\psi$', fontsize=6.8, ha='center')
    # deployment chain
    arrow(ax, b4['b'], c4['t']); arrow(ax, c4['l'], c3['r']); arrow(ax, c3['l'], c2['r']); arrow(ax, c2['l'], c1['r'])
    ax.text(7.0, 6.95, '(a) teacher simulation and training targets', ha='center', fontsize=7, style='italic')
    ax.text(5.2, 4.86, '(b) physics-anchored surrogate', ha='center', fontsize=7, style='italic')
    ax.text(7.0, 0.4, '(c) gust-robust decision at deployment', ha='center', fontsize=7, style='italic')
    fig.savefig('figs/fig1_arch.png', dpi=300); plt.close(fig)


def fig_scene():
    from plume import Scene, simulate, jet_speed, jet_width, V_H, R_ROT
    sc = Scene(8001, 1.0, 0.85, 0.0, 0.15)
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.35), gridspec_kw=dict(wspace=0.33, left=0.07, right=0.99, bottom=0.19, top=0.88))
    for ax, wind, title in [(axs[0], (0.0, 0.0), '(a) calm air'), (axs[1], (2.5, 0.0), '(b) 2.5 m s$^{-1}$ outward wind')]:
        c, trk = simulate(sc, (0.6, 0.2, 8, 150), wind, n=1500, seed=3, return_tracks=True)
        # canopy outline (x-z plane through the tree centre)
        t = np.linspace(0, 2 * np.pi, 200)
        ax.plot(sc.c[0] + sc.ax[0] * np.cos(t), sc.c[2] + sc.ax[2] * np.sin(t), color='0.5', lw=0.8)
        for i in range(0, 200, 4):
            ax.plot(trk[:, i, 0], trk[:, i, 2], color='0.25', lw=0.35, alpha=0.6)
        ax.plot(*sc.cluster[[0, 2]], marker='o', ms=6, mfc='white', mec='black', mew=1.0)
        ax.set_xlim(-1.0, 2.2); ax.set_ylim(0, 3.3); ax.set_aspect('equal')
        ax.set_xlabel('x (m)'); ax.set_ylabel('z (m)'); ax.set_title(title + f'  (target {100 * c[0] / c.sum():.1f}%)', fontsize=7.5)
    z = np.linspace(0, 2.5, 200)
    axs[2].plot(z, jet_speed(z), 'k-', lw=1.2, label='centre-line speed $U_c$')
    axs[2].plot(z, jet_width(z) * 10, color='0.5', ls='--', lw=1.0, label='jet half-width $b$ ($\\times$10)')
    axs[2].axhline(V_H, color='0.3', ls=':', lw=0.8); axs[2].text(1.6, V_H + 0.3, '$v_h$', fontsize=7)
    axs[2].set_xlabel('axial distance $\\zeta$ (m)'); axs[2].set_ylabel('m s$^{-1}$ / m'); axs[2].set_title('(c) free downwash jet model', fontsize=7.5)
    axs[2].legend(loc='upper right', fontsize=6.4)
    fig.savefig('figs/fig2_scene.png', dpi=300); plt.close(fig)


def fig_trend():
    T = N['trend']
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.25), gridspec_kw=dict(wspace=0.27, left=0.075, right=0.99, bottom=0.2, top=0.85))
    for i, d in enumerate([80, 150, 230]):
        y = [100 * T[f'wind_{w}_{d}'][3] for w in range(5)]
        axs[0].plot(range(5), y, color=GR[i], marker=MK[i], ms=3.5, ls=LS[i], lw=1.0, mfc='white', label=f'VMD {d} $\\mu$m')
    axs[0].set_xlabel('outward wind speed (m s$^{-1}$)'); axs[0].set_ylabel('drift fraction (%)'); axs[0].set_title('(a) drift against wind and droplet size', fontsize=7.5)
    axs[0].legend(loc='upper left', fontsize=6.6)
    hs = [0.3, 0.5, 0.7, 0.9, 1.2, 1.5]
    for k, (s_, t_, lab) in enumerate([(0.05, 8, 'near overhead ($s$=0.05 m, 8°)'), (0.2, 24, 'offset ($s$=0.2 m, 24°)')]):
        axs[1].plot(hs, [100 * T[f'height_{h}_{s_}'][0] for h in hs], color=GR[k], marker=MK[k], ms=3.5, ls=LS[k], lw=1.1, mfc='white', label='target, ' + lab)
        axs[1].plot(hs, [100 * T[f'height_{h}_{s_}'][1] for h in hs], color=GR[k], marker=MK[k + 2], ms=3.0, ls=':', lw=0.8, mfc='white', label='canopy, ' + lab)
    axs[1].set_xlabel('hover height above cluster $h$ (m)'); axs[1].set_ylabel('fraction (%)')
    axs[1].set_title('(b) fate against hover height (calm air)', fontsize=7.5); axs[1].legend(loc='center right', fontsize=6.0)
    fig.savefig('figs/fig3_trend.png', dpi=300); plt.close(fig)


def fig_scatter():
    from experiments_b import arr, L as LL
    models = LL('results/models.pkl')
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4), gridspec_kw=dict(wspace=0.3, left=0.07, right=0.99, bottom=0.18, top=0.87))
    for ax, (name, split, title) in zip(axs, [('mlp', 'test', '(a) raw MLP, in-range test'), ('plume', 'test', '(b) PLUME, in-range test'), ('plume', 'extrap_wind', '(c) PLUME, 3–5 m s$^{-1}$ wind')]):
        D = LL(f'data_{split}.pkl'); R, Fe, P0, C = arr(D)
        pr = models[(name, 0)].predict(R, Fe, P0)[:, 0]; t = C[:, 0] / C.sum(1)
        ax.loglog(np.maximum(t, 1e-3), np.maximum(pr, 1e-3), '.', ms=2.2, color='0.2', alpha=0.6)
        ax.plot([1e-3, 1], [1e-3, 1], 'k--', lw=0.7)
        ax.set_xlim(8e-4, 0.8); ax.set_ylim(8e-4, 0.8); ax.set_xlabel('simulated target efficiency'); ax.set_title(title, fontsize=7.5)
        if ax is axs[0]: ax.set_ylabel('predicted target efficiency')
    fig.savefig('figs/fig4_scatter.png', dpi=300); plt.close(fig)


def fig_eff():
    E = N['eff']; ns = [250, 500, 1000, 2000, 3000]
    fig, ax = plt.subplots(figsize=(3.4, 2.4)); fig.subplots_adjust(left=0.16, right=0.98, bottom=0.18, top=0.97)
    for i, (name, lab) in enumerate([('mlp_phys', 'physics features'), ('plume', 'PLUME (features + prior)')]):
        for j, (sp, ls) in enumerate([('test', '-'), ('extrap_wind', '--')]):
            y = [E[name][str(n)][sp][0] for n in ns]; e = [E[name][str(n)][sp][1] for n in ns]
            ax.errorbar(ns, y, yerr=e, color='black' if name == 'plume' else '0.55', ls=ls, marker=MK[i], ms=3.2, lw=1.0, capsize=1.5, mfc='white' if j else None,
                        label=f'{lab}, {"in-range" if sp == "test" else "strong wind"}')
    ax.set_xscale('log'); ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns]); ax.minorticks_off()
    ax.set_xlabel('training simulations'); ax.set_ylabel('log$_{10}$ MAE of target efficiency')
    ax.legend(loc='upper right', ncol=1, fontsize=6.0)
    fig.savefig('figs/fig5_eff.png', dpi=300); plt.close(fig)


def fig_frontier():
    S = N['s2']
    meth = [('fixed', 'fixed practice'), ('robust_prior', 'robust, analytic prior'), ('robust_mlp', 'robust, raw MLP'), ('mlp_cal', 'robust, MLP + residuals'),
            ('nominal', 'nominal PLUME'), ('plume_uncal', 'robust PLUME, no residuals'), ('plume', 'PLUME (calibrated)')]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True, gridspec_kw=dict(wspace=0.12, left=0.07, right=0.99, bottom=0.17, top=0.72))
    for ax, rg in zip(axs, ['calm', 'moderate', 'gusty']):
        for i, (m, lab) in enumerate(meth):
            ax.plot(S[rg][m]['Q'], S[rg][m]['success'], marker=['o', 's', '^', 'D', 'v', 'P', '*'][i], ms=6 if m == 'plume' else 4.5,
                    color='black' if m == 'plume' else str(0.15 + 0.11 * i), mfc='black' if m == 'plume' else 'white', ls='none', label=lab)
        epsl = [('eps=0.2', 0.2), ('plume', 0.1), ('eps=0.05', 0.05)]
        ax.plot([S[rg][k]['Q'] for k, _ in epsl], [S[rg][k]['success'] for k, _ in epsl], 'k-', lw=0.6)
        ax.axhline(0.9, color='black', lw=0.5, ls=':')
        ax.set_xscale('log'); ax.set_xticks([3, 5, 10, 20, 40]); ax.set_xticklabels(['3', '5', '10', '20', '40']); ax.minorticks_off(); ax.set_xlim(2.5, 50)
        ax.set_xlabel('pollen released per cluster (dose units)'); ax.set_title(f'({"abc"[["calm","moderate","gusty"].index(rg)]}) {rg}', fontsize=7.5)
    axs[0].set_ylabel('dose success rate'); axs[0].set_ylim(0, 1.05)
    axs[0].legend(ncol=4, loc='lower left', bbox_to_anchor=(0.0, 1.12), fontsize=6.4, columnspacing=0.9, handletextpad=0.3)
    fig.savefig('figs/fig6_frontier.png', dpi=300); plt.close(fig)


def fig_drift():
    S = N['s2']; P = N['poses']
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw=dict(wspace=0.3, left=0.075, right=0.99, bottom=0.2, top=0.8))
    meth = [('robust_mlp', 'raw MLP'), ('mlp_cal', 'MLP + residuals'), ('plume_nocvar', 'PLUME, no CVaR'), ('plume', 'PLUME'), ('cap=0.2', 'PLUME, cap 0.2')]
    x = np.arange(3); w = 0.16
    for i, (m, lab) in enumerate(meth):
        axs[0].bar(x + (i - 2) * w, [S[rg][m]['drift_mass'] for rg in ['calm', 'moderate', 'gusty']], w * 0.9, color=['white', '0.8', '0.6', '0.3', '0.1'][i], ec='black', lw=0.6,
                   hatch='///' if i == 0 else None, label=lab)
    axs[0].set_xticks(x); axs[0].set_xticklabels(['calm', 'moderate', 'gusty']); axs[0].set_ylabel('drifted pollen per cluster (dose units)')
    axs[0].set_title('(a) drift mass', fontsize=7.5); axs[0].legend(ncol=3, loc='lower left', bbox_to_anchor=(0.0, 1.08), fontsize=6.3, columnspacing=0.8)
    vm = [80, 120, 170, 230]
    for i, rg in enumerate(['calm', 'moderate', 'gusty']):
        axs[1].bar(np.arange(4) + (i - 1) * 0.26, [P[rg]['vmd_counts'][str(v)] for v in vm], 0.24, color=['white', '0.6', '0.2'][i], ec='black', lw=0.6, label=rg)
    axs[1].set_xticks(range(4)); axs[1].set_xticklabels([f'{v} $\\mu$m' for v in vm]); axs[1].set_ylabel('clusters (of 30)')
    axs[1].set_title('(b) droplet size chosen by PLUME', fontsize=7.5); axs[1].legend(loc='upper left', fontsize=6.6)
    fig.savefig('figs/fig7_drift.png', dpi=300); plt.close(fig)


def fig_break():
    B = N['breakdown']
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.25), gridspec_kw=dict(wspace=0.27, left=0.075, right=0.99, bottom=0.2, top=0.8))
    xw = [0.5, 1.5, 2.5, 3.5, 4.5]
    lab = {'mlp': 'raw-input network', 'gbr': 'boosted trees', 'mlp_phys': 'physics-feature network', 'plume': 'PLUME'}
    for i, m in enumerate(['mlp', 'gbr', 'mlp_phys', 'plume']):
        st = dict(color='black' if m == 'plume' else GR[i + 1], marker=MK[i], ms=3.5, lw=1.3 if m == 'plume' else 0.9, ls='-' if m == 'plume' else LS[i + 1], mfc='black' if m == 'plume' else 'white', label=lab[m])
        axs[0].plot(xw, B[m]['wind'], **st); axs[1].plot(xw, B[m]['drift_mae'], **st)
    for ax in axs:
        ax.axvspan(3.0, 5.0, color='0.92', zorder=0); ax.set_xlabel('wind speed (m s$^{-1}$)')
    axs[0].text(4.0, 0.075, 'outside training range', ha='center', va='bottom', fontsize=6.4)
    axs[0].set_ylabel('log$_{10}$ MAE of $\\eta$'); axs[0].set_title('(a) target-efficiency error', fontsize=7.5)
    axs[1].set_ylabel('MAE of drift fraction'); axs[1].set_title('(b) drift-fraction error', fontsize=7.5)
    axs[0].legend(ncol=4, loc='lower left', bbox_to_anchor=(0.0, 1.12), fontsize=6.6, columnspacing=1.0, handlelength=2.2)
    fig.savefig('figs/fig8_break.png', dpi=300); plt.close(fig)


def fig_land():
    """Predicted calibrated 10% quantile of efficiency over height and offset for one cluster."""
    from experiments_b import L as LL
    from plume import Scene, physics_features, raw_inputs, wind_samples
    models = LL('results/models.pkl'); resid = LL('results/resid.pkl')['plume']
    rng = np.random.default_rng(1003)
    sc = Scene(7003, rng.uniform(0.6, 1.4), rng.uniform(0.7, 0.97), rng.uniform(0, 2 * np.pi), rng.uniform(-0.3, 0.5))
    psi = rng.uniform(0, 2 * np.pi)
    hs = np.linspace(0.3, 1.5, 13); ss = np.linspace(-0.1, 0.5, 13)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(wspace=0.32, left=0.07, right=0.95, bottom=0.17, top=0.88))
    r = np.random.default_rng(0).choice(resid, 100)
    for ax, (wbar, sw, lab, d) in zip(axs, [(0.8, 0.4, '(a) calm, 120 μm droplets', 120), (3.0, 1.2, '(b) gusty, 230 μm droplets', 230)]):
        winds = wind_samples(wbar, psi, sw, 0.4, 24, np.random.default_rng(1))
        Z = np.zeros((len(hs), len(ss)))
        for i, h in enumerate(hs):
            Rr, Fe, P0 = [], [], []
            for s_ in ss:
                for w in winds:
                    p0, fe = physics_features(sc, (h, s_, 8, d), w); Rr.append(raw_inputs(sc, (h, s_, 8, d), w)); Fe.append(fe); P0.append(p0)
            pr = models[('plume', 0)].predict(np.array(Rr), np.array(Fe), np.array(P0))[:, 0].reshape(len(ss), len(winds))
            Z[i] = np.quantile((pr[:, :, None] * np.exp(r)[None, None]).reshape(len(ss), -1), 0.1, axis=1)
        im = ax.contourf(ss, hs, Z, levels=12, cmap='Greys')
        cs = ax.contour(ss, hs, Z, levels=6, colors='black', linewidths=0.4)
        k = np.unravel_index(np.argmax(Z), Z.shape)
        ax.plot(ss[k[1]], hs[k[0]], marker='*', ms=10, mfc='white', mec='black')
        ax.set_xlabel('outward offset $s$ (m)'); ax.set_ylabel('hover height $h$ (m)'); ax.set_title(lab + ', tilt 8°', fontsize=7.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02); cb.ax.tick_params(labelsize=6); cb.set_label('calibrated $q_{0.1}(\\eta)$', fontsize=6.5)
    fig.savefig('figs/fig9_land.png', dpi=300); plt.close(fig)


def fig_reliab():
    Rb = pickle.load(open('results/reliab.pkl', 'rb'))
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.45), sharey=True); fig.subplots_adjust(left=0.07, right=0.99, bottom=0.19, top=0.90, wspace=0.12)
    titles = {'test': '(a) in range', 'extrap_wind': '(b) strong wind', 'extrap_dense': '(c) dense canopies'}
    for ax, sp in zip(axs, ['test', 'extrap_wind', 'extrap_dense']):
        ax.plot([0, 0.55], [0, 0.55], color='0.6', lw=0.8, ls=':', label='nominal')
        for i, (name, lab, col) in enumerate([('plume', 'PLUME', 'black'), ('mlp', 'network', '0.5')]):
            d = Rb[(sp, name)]
            ax.plot(d['eps'], d['cal'], color=col, marker=MK[i], ms=3.2, lw=1.0, label=f'{lab} (n = {d["n"]})')
        ax.set_xlim(0, 0.55); ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8]); ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
        ax.set_title(titles[sp], fontsize=8); ax.set_xlabel(r'nominal miss rate $\varepsilon$')
        ax.legend(loc='upper left', fontsize=6.0, handlelength=1.8, ncol=1, borderaxespad=0.3)
    axs[0].set_ylabel('observed miss rate')
    fig.savefig('figs/fig10_reliab.png', dpi=300); plt.close(fig)


def fig_poses():
    Pz = N['poses']
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.3)); fig.subplots_adjust(left=0.13, right=0.99, bottom=0.30, top=0.90, wspace=0.38)
    regs = ['calm', 'moderate', 'gusty']; hatch = ['', '////', '....']; fills = ['white', '0.75', '0.35']
    for ax, key, cats, xl, tt in [(axs[0], 'vmd_counts', ['80', '120', '170', '230'], r'droplet VMD ($\mu$m)', '(a)'),
                                  (axs[1], 'tilt_counts', ['0', '8', '16', '24'], r'tilt ($^\circ$)', '(b)')]:
        x = np.arange(len(cats)); w = 0.26
        for i, rg in enumerate(regs):
            ax.bar(x + (i - 1) * w, [Pz[rg][key][c] for c in cats], w, color=fills[i], edgecolor='black', lw=0.6, label=rg)
        ax.set_xticks(x); ax.set_xticklabels(cats); ax.set_xlabel(xl); ax.set_ylim(0, 34); ax.set_title(tt, fontsize=8)
    axs[0].set_ylabel('clusters (of 30)')
    axs[0].legend(loc='upper center', bbox_to_anchor=(1.15, -0.30), ncol=3, fontsize=6.5)
    fig.savefig('figs/fig11_poses.png', dpi=300); plt.close(fig)


if __name__ == '__main__':
    os.makedirs('figs', exist_ok=True)
    for f in (sys.argv[1:] or ['arch', 'scene', 'trend', 'scatter', 'eff', 'frontier', 'drift']):
        globals()['fig_' + f](); print('fig', f)


