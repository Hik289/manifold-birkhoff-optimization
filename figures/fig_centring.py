"""Appendix figure: own-marginal versus target-marginal centring inside OddsAdam on a linear assignment problem,
deterministic gradients (data/centring_sims.json from centring_sims.py). Curves end at the collapse step (first
non-finite entry of the optimizer state), marked by a cross."""
import json, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from style import setup, COLOR, COL, panel_label
setup()
HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, 'data', 'centring_sims.json')))
COLS = {'own': COLOR['ours'], 'target': COLOR['radam']}
LAB = {'own': 'own marginals', 'target': 'target marginals'}
LS = {0.1: '-', 0.3: '--'}
LW = {'own': 1.3, 'target': 1.0}

fig, axes = plt.subplots(1, 2, figsize=(COL, 1.7))
for centring in ['target', 'own']:
    for lr in D['lrs']:
        r = D['runs'][f'det/{centring}/{lr:g}']
        s = np.array(r['rec']['step'], float)
        pot = np.array(r['rec']['potential']); ratio = np.array(r['rec']['cost_ratio'])
        end = r['collapse'] if r['collapse'] is not None else np.inf
        keep = (s <= end) & np.isfinite(pot) & np.isfinite(ratio)
        kw = dict(color=COLS[centring], ls=LS[lr], lw=LW[centring], zorder=3 if centring == 'own' else 2)
        axes[0].plot(s[keep], pot[keep], **kw)
        axes[1].plot(np.r_[0, s[keep]], np.r_[D['start_ratio'], ratio[keep]], **kw)   # step 0: barycentre
        if r['collapse'] is not None:
            for ax, y in [(axes[0], pot[keep][-1]), (axes[1], ratio[keep][-1])]:
                ax.plot([s[keep][-1]], [y], 'x', color=COLS[centring], ms=4, mew=1.0, zorder=4)

ax = axes[0]
ax.set_yscale('log'); ax.set_ylim(1e-12, 1e175)
ax.yaxis.set_major_locator(FixedLocator([1e0, 1e50, 1e100, 1e150]))
ax.yaxis.set_major_formatter(FixedFormatter([r'$10^{0}$', r'$10^{50}$', r'$10^{100}$', r'$10^{150}$']))
ax.yaxis.set_minor_locator(NullLocator())
ax.set_ylabel(r'$\max(\Vert\alpha\Vert_\infty,\Vert\beta\Vert_\infty)$')
panel_label(ax, '(a) Potentials')

ax = axes[1]
ax.set_yscale('log'); ax.set_ylim(0.85, 30)
ax.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20]))
ax.yaxis.set_major_formatter(FixedFormatter(['1', '2', '5', '10', '20']))
ax.yaxis.set_minor_locator(NullLocator())
ax.set_ylabel(r'$\langle C,X\rangle/\langle C,P^\star\rangle$')
panel_label(ax, '(b) Cost ratio')

for ax in axes:
    ax.set_xlim(0, D['T']); ax.set_xticks([0, 2000, 4000]); ax.set_xlabel('Step')
GREY = '#555555'
handles = ([Line2D([], [], color=COLS[c], lw=LW[c]) for c in ['own', 'target']]
           + [Line2D([], [], color=GREY, ls=LS[lr], lw=1.0) for lr in D['lrs']]
           + [Line2D([], [], color=GREY, ls='none', marker='x', ms=4, mew=1.0)])
labels = [LAB[c] for c in ['own', 'target']] + [rf'$\eta={lr:g}$' for lr in D['lrs']] + ['overflow']
fig.legend(handles, labels, loc='lower center', ncol=len(labels), bbox_to_anchor=(0.5, -0.02), fontsize=6,
           handlelength=1.6, handletextpad=0.35, columnspacing=0.9, borderaxespad=0.0)
fig.tight_layout(w_pad=0.5, rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(HERE, 'output', 'fig_centring.pdf'))
fig.savefig(os.path.join(HERE, 'output', 'fig_centring.png'), dpi=200)
print('saved')
