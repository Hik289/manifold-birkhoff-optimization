"""Appendix figure: off-support mass on linear assignment problems (data/vertex_sims.json from vertex_sims.py)."""
import json
import numpy as np
import matplotlib.pyplot as plt
from style import setup, COLOR, FULL, panel_label
setup()
D = json.load(open('data/vertex_sims.json'))
T = D['T']; it = np.arange(1, T + 1)
NAMES = {'ours': 'BirkhoffAdam (ours)', 'logit_adam': 'Sinkhorn logits + Adam', 'md': 'Mirror descent'}
fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.0))
ax = axes[0]
key = lambda m, c: f'md_exact@{c}' if m == 'md' and f'md_exact@{c}' in D['mass'] else f'{m}@{c}'
for m in ['md', 'logit_adam', 'ours']:
    y = np.array(D['mass'][key(m, 1.0)])
    ax.semilogy(it, y, color=COLOR[m], lw=1.5 if m == 'ours' else 1.1, label=NAMES[m])
ax.set_xlabel('Iteration'); ax.set_ylabel('Mass off the optimal permutation')
ax.set_ylim(1e-13, 20)
panel_label(ax, '(a) Approach to the optimal vertex')
ax.legend(loc='lower left', fontsize=6.5)
ax = axes[1]
ls = {0.1: ':', 1.0: '-', 10.0: '--'}
for m in ['md', 'ours']:
    for c in D['scales']:
        y = np.array(D['mass'][key(m, c)])
        ax.semilogy(it, y, color=COLOR[m], ls=ls[c], lw=1.4 if m == 'ours' else 1.0,
                    label=f"{NAMES[m]}, $c={c:g}$")
ax.set_xlabel('Iteration'); ax.set_ylabel('Mass off the optimal permutation')
ax.set_ylim(1e-13, 20)
panel_label(ax, '(b) Cost scaled by $c$')
ax.legend(loc='lower left', fontsize=6.0, ncol=2, columnspacing=0.8)
fig.tight_layout(w_pad=1.2)
fig.savefig('output/fig_vertex.pdf'); fig.savefig('output/fig_vertex.png', dpi=200)
print('saved')
