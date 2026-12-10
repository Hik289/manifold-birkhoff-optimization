"""Appendix figure: test accuracy of the rounded permutation during training, on the three large problems of Table 2
(top) and the three problems with n = 64 of Table 13 (bottom)."""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import setup, FULL
import results_v3 as R
import fig_curves_v3 as F     # colours, names and helpers (also redraws the main figure)

setup()
fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.6), gridspec_kw=dict(wspace=0.25, hspace=0.5))
ORDER_SET = [s for s in R.SETTINGS if s[1] > 8] + [s for s in R.SETTINGS if s[1] == 8]     # large problems on top
for ax, (d, g) in zip(axes.flat, ORDER_SET):
    F.shade(ax)
    for m in F.ORDER:
        s = F.series(m, d, g, 'test_hard')
        if s is None:
            continue
        ep, acc, b = s
        ax.plot(ep, acc, color=F.COLOR[m], lw=1.6 if m == 'ours' else 0.8, zorder=5 if m == 'ours' else 3)
        ax.plot([b['epoch']], [b['test']], marker='o', ms=2.5 if m == 'ours' else 1.9, color=F.COLOR[m], zorder=6)
    o = F.oracle(d, g)
    if o is not None:
        ax.axhline(o, color='#444444', ls=(0, (3, 2)), lw=0.7, zorder=2)
    ax.set_xlim(0, 2000); ax.set_xticks([0, 500, 1000, 1500, 2000]); ax.set_xticklabels(['0', '', '1000', '', '2000'])
    ax.set_xlabel('Epoch', labelpad=1)
    F.panel_label(ax, f'{R.DATA_NAME[d]}, $n={g * g}$')
for ax in axes[:, 0]:
    ax.set_ylabel('Test accuracy (%)', labelpad=2)
hs = [Line2D([], [], color=F.COLOR[m], lw=1.6 if m == 'ours' else 1.0) for m in F.ORDER]
labels = [F.SHORT[m] for m in F.ORDER]
hs.append(Line2D([], [], color='#444444', ls=(0, (3, 2)), lw=0.7)); labels.append('True permutation')
fig.legend(hs, labels, loc='lower center', ncol=5, fontsize=6.6, handlelength=1.6, columnspacing=1.0,
           bbox_to_anchor=(0.5, -0.03))
fig.subplots_adjust(bottom=0.17, top=0.95, left=0.07, right=0.99)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', 'fig_curves_all')
fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=200)
print('saved')
