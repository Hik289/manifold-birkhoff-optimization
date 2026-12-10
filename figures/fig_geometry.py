"""Appendix figure: curvature against the spectral gap and the rate of the centring sweeps
(data/theory_sims.json from theory_sims.py)."""
import json
import numpy as np
import matplotlib.pyplot as plt
from style import setup, FULL, panel_label
setup()
D = json.load(open('data/theory_sims.json'))
fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.05))
GREY, DARK = '#9a9a9a', '#222222'

# (a) sectional curvature against the spectral gap, with the bounds of the curvature proposition
ax = axes[0]; P = D['curvature']
gap = np.array([p['gap'] for p in P]); kmin = np.array([p['kmin'] for p in P]); kmax = np.array([p['kmax'] for p in P])
amin = np.array([p['amin'] for p in P])
neg = kmin < 0
ax.loglog(gap[neg], -kmin[neg], 'o', ms=2.7, color='#4d4d4d', mfc='none', mew=0.7,
          label=r'$-\min\,\mathrm{sec}_X$ over planes')
ax.loglog(gap[kmax > 0], kmax[kmax > 0], 'o', ms=2.3, color='#4d4d4d', mew=0, alpha=0.75,
          label=r'$\max\,\mathrm{sec}_X$ over planes')
gg = np.logspace(np.log10(gap.min()), 0, 50)
ax.loglog(gg, 1 / (amin.min() * gg), '-', color=DARK, lw=0.9, label=r'$1/(a_{\min}\,\mathrm{gap}(X))$')
ax.loglog(gg, 1 / (2 * amin.min() * gg), '--', color=GREY, lw=0.9, label=r'$1/(2a_{\min}\,\mathrm{gap}(X))$')
ax.set_xlabel(r'Spectral gap $\mathrm{gap}(X)$'); ax.set_ylabel(r'$|\mathrm{sec}_X|$')
ax.legend(loc='upper right', fontsize=6.5, handlelength=1.5, ncol=2, columnspacing=0.9, borderaxespad=0.1,
          labelspacing=0.3)
ax.set_ylim(top=1e11)
panel_label(ax, '(a) Curvature')

# (b) alternating weighted centring converges at the rate sigma_2^2
ax = axes[1]
cols = ['#7fc99a', '#0b8a3c', '#05501f']
for c, col in zip(D['centring'], cols):
    e = np.array(c['errs']); k = np.arange(1, len(e) + 1)
    keep = e > 1e-14
    ax.semilogy(k[keep], e[keep], 'o', ms=2.4, color=col)
    ax.semilogy(k, e[4] * (c['sigma2'] ** 2) ** (k - 5), '-', lw=0.8, color=col)
    lab = rf"$\sigma_2(X)={c['sigma2']:.2f}$"
    if keep.all():
        j = int(0.6 * len(e))
        ax.text(k[j], e[j] * 25, lab, color=col, ha='left', va='bottom', fontsize=6.8)
    else:
        kl = k[keep][-1]; ax.text(kl + 1.2, e[keep][-1], lab, color=col, ha='left', va='center', fontsize=6.8)
ax.set_ylim(1e-14, 10); ax.set_xlim(0, len(D['centring'][0]['errs']) + 1)
ax.set_xlabel('Sweep'); ax.set_ylabel('Error of the gauge')
panel_label(ax, '(b) Centring sweeps')
fig.tight_layout(w_pad=1.4)
fig.savefig('output/fig_geometry.pdf'); fig.savefig('output/fig_geometry.png', dpi=200)
print('saved')
