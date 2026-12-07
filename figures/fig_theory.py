"""Main-text figure: numerical checks of four theoretical statements (data from theory_sims.py)."""
import json
import numpy as np
import matplotlib.pyplot as plt
from style import setup, COLOR, FULL, panel_label
setup()
D = json.load(open('data/theory_sims.json'))
fig, axes = plt.subplots(1, 4, figsize=(FULL, 1.62))
kw_leg = dict(fontsize=5.9, handletextpad=0.5, labelspacing=0.3, borderaxespad=0.2)

# (a) assignment gap of the rounded iterate, lines labelled directly
ax = axes[0]; A = D['assignment']; it = np.array(A['iters'])
for key in ['ours_uniform', 'md', 'logit_adam', 'ours']:
    c = A['curves'][key]
    ax.plot(it, np.maximum(np.array(c['mean']), 1e-2), color=COLOR[key], lw=1.4 if key == 'ours' else 1.0,
            zorder=3 if key == 'ours' else 2)
fin = {k: A['curves'][k]['final_opt'] for k in A['curves']}
K = A['K']
ax.text(it[-1], 190, f"uniform gauge, {fin['ours_uniform']}/{K} solved", ha='right', va='bottom', fontsize=6, color=COLOR['ours_uniform'])
ax.text(it[-1], 9, f"mirror descent, {fin['md']}/{K}", ha='right', va='bottom', fontsize=6, color=COLOR['md'])
ax.text(it[-1], 0.25, f"Sinkhorn logits, {fin['logit_adam']}/{K}", ha='right', va='bottom', fontsize=6, color=COLOR['logit_adam'])
ax.text(it[-1], 0.045, f"Fisher gauge (ours), {fin['ours']}/{K}", ha='right', va='bottom', fontsize=6, color=COLOR['ours'])
ax.set_yscale('log'); ax.set_xlabel('Iteration'); ax.set_ylabel('Assignment gap (%)')
ax.set_ylim(5e-3, 900)
panel_label(ax, '(a) Gauge and optimality')

# (b) largest entrywise log-change per step, lines labelled directly
ax = axes[1]; S = D['steps']
for key, lab, col in [('radam', r'Riemannian Adam, $\eta=10^{-2}$', COLOR['radam']),
                      ('radam_small', r'Riemannian Adam, $\eta=10^{-3}$', '#c7a6e0'),
                      ('ours', r'ours, $\eta=10^{-2}$', COLOR['ours'])]:
    y = np.array(S['curves'][key], float)
    fin_ = np.isfinite(y)
    xs = np.arange(1, len(y) + 1)
    ax.plot(xs[fin_], y[fin_], color=col, lw=1.4 if key == 'ours' else 1.0, label=lab)
    if not fin_.all():
        k = int(np.argmin(fin_)); ax.plot([k], [y[fin_][-1]], 'x', color=col, ms=5, mew=1.2)
bound = 2 * 30 * S['kappa'] * 0.01
ax.axhline(bound, color=COLOR['ours'], ls='--', lw=0.8)
ax.text(len(S['curves']['ours']), bound * 1.35, r'bound $2p\kappa\eta$', ha='right', fontsize=6, color=COLOR['ours'])
ax.legend(loc='center right', bbox_to_anchor=(1.0, 0.36), handlelength=1.2, **kw_leg)
ax.set_yscale('log'); ax.set_xlabel('Step'); ax.set_ylabel('Largest log-change of an entry')
panel_label(ax, '(b) Size of a step')

# (c) curvature against the spectral gap, with the two proven bounds
ax = axes[2]; P = D['curvature']
gap = np.array([p['gap'] for p in P]); kmin = np.array([p['kmin'] for p in P]); kmax = np.array([p['kmax'] for p in P])
amin = np.array([p['amin'] for p in P])
neg = kmin < 0
ax.loglog(gap[neg], -kmin[neg], 'o', ms=2.6, color=COLOR['ours_uniform'], mfc='none', mew=0.7, label=r'$-\min K$')
ax.loglog(gap[kmax > 0], kmax[kmax > 0], 'o', ms=2.2, color=COLOR['logit_adam'], label=r'$\max K$')
gg = np.logspace(np.log10(gap.min()), 0, 50)
ax.loglog(gg, 1 / (amin.min() * gg), '-', color='#555555', lw=0.9, label=r'$1/(a_{\min}\mathrm{gap})$')
ax.loglog(gg, 1 / (2 * amin.min() * gg), '--', color='#555555', lw=0.9, label=r'$1/(2a_{\min}\mathrm{gap})$')
ax.set_xlabel(r'Spectral gap $\mathrm{gap}(X)$'); ax.set_ylabel(r'$|K|$')
panel_label(ax, '(c) Curvature near vertices')

# (d) alternating centring converges at rate sigma_2^2, lines labelled at their ends
ax = axes[3]
for c, col in zip(D['centring'], ['#7fc99a', COLOR['ours'], '#05501f']):
    e = np.array(c['errs']); k = np.arange(1, len(e) + 1)
    keep = e > 1e-14
    ax.semilogy(k[keep], e[keep], 'o', ms=2.2, color=col)
    ax.semilogy(k, e[4] * (c['sigma2'] ** 2) ** (k - 5), '-', lw=0.8, color=col)
    kl = k[keep][-1]; el = e[keep][-1]
    if kl < len(e):
        ax.text(kl + 1.5, el * 3, rf"$\sigma_2={c['sigma2']:.2f}$", fontsize=6, color=col, va='bottom')
    elif c['sigma2'] > 0.8:
        ax.text(kl, el * 30, rf"$\sigma_2={c['sigma2']:.2f}$", fontsize=6, color=col, ha='right', va='bottom')
    else:
        ax.text(kl, el / 40, rf"$\sigma_2={c['sigma2']:.2f}$", fontsize=6, color=col, ha='right', va='top')
ax.set_ylim(1e-14, 10)
ax.set_xlabel('Sweep'); ax.set_ylabel('Gauge error')
panel_label(ax, '(d) Centring rate')
fig.tight_layout(w_pad=0.6)
fig.savefig('output/fig_theory.pdf'); fig.savefig('output/fig_theory.png', dpi=200)
print('saved')
