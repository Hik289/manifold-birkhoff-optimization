"""Main-text figure: numerical checks of the theory on problems with known answers.
(a) gauge choice on linear assignment problems and (b) step sizes on a quadratic assignment problem
(data/theory_sims.json from theory_sims.py); (c) approach to the optimal vertex and (d) scale invariance on linear
assignment problems (data/vertex_sims.json from vertex_sims.py and md_exact.py)."""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import setup, COLOR, FULL, panel_label
setup()
D = json.load(open('data/theory_sims.json'))
V = json.load(open('data/vertex_sims.json'))
fig, axes = plt.subplots(1, 4, figsize=(FULL, 1.98))
LW_OURS, LW = 2.0, 1.05
FLOOR = 1e-2
TXT = dict(fontsize=6.6)

# (a) assignment gap of the rounded iterate
ax = axes[0]; A = D['assignment']; it = np.array(A['iters'])
for key in ['ours_uniform', 'md', 'logit_adam', 'ours']:
    c = A['curves'][key]
    ax.plot(it, np.maximum(np.array(c['mean']), FLOOR), color=COLOR[key], lw=LW_OURS if key == 'ours' else LW,
            zorder=3 if key == 'ours' else 2)
ax.set_yscale('log'); ax.set_xlabel('Iteration'); ax.set_ylabel('Assignment gap (%)')
ax.set_ylim(5e-3, 3000); ax.set_xlim(0, it[-1])
ax.set_xticks([0, 500, 1000])
panel_label(ax, '(a) Gauge choice')

# (b) largest entrywise log-change per step
ax = axes[1]; S = D['steps']
for key, col, lab, ypos in [('radam', COLOR['radam'], r'$\eta=10^{-2}$', None),
                            ('radam_small', '#b48fd3', r'$\eta=10^{-3}$', None),
                            ('ours', COLOR['ours'], None, None)]:
    y = np.array(S['curves'][key], float)
    ok = np.isfinite(y)
    xs = np.arange(1, len(y) + 1)
    ax.plot(xs[ok], y[ok], color=col, lw=LW_OURS if key == 'ours' else LW, zorder=3 if key == 'ours' else 2)
    if not ok.all():
        k = int(np.argmin(ok)); ax.plot([k], [y[ok][-1]], 'x', color=col, ms=5, mew=1.2, zorder=4)
        ax.text(k + 2, y[ok][-1] * 6, lab, color=col, va='bottom', ha='left', **TXT)
bound = 2 * 30 * S['kappa'] * S['lr']['ours']
ax.axhline(bound, color=COLOR['ours'], ls='--', lw=0.8)
ax.text(148, bound / 1.9, r'bound $2p\kappa\eta$', ha='right', va='top', color=COLOR['ours'], **TXT)
ax.set_yscale('log'); ax.set_xlabel('Step'); ax.set_ylabel('Max entry log-change')
ax.set_xlim(0, 150); ax.set_ylim(1e-3, 3e4)
panel_label(ax, '(b) Step size')

# (c) mass off the optimal permutation, c = 1
T = V['T']; itv = np.arange(1, T + 1)
key = lambda m, c: f'md_exact@{c}' if m == 'md' and f'md_exact@{c}' in V['mass'] else f'{m}@{c}'
ax = axes[2]
for m, ls in [('md', '-'), ('logit_adam', '-'), ('logit_adam_b0', (0, (3, 1.6))), ('ours', '-')]:
    if key(m, 1.0) not in V['mass']:
        continue
    col = COLOR['logit_adam'] if m.startswith('logit') else COLOR[m]
    ax.semilogy(itv, np.array(V['mass'][key(m, 1.0)]), color=col, ls=ls, lw=LW_OURS if m == 'ours' else LW,
                zorder=3 if m == 'ours' else 2)
yb = V['mass'][key('logit_adam', 1.0)][-1]
ax.text(T * 0.97, yb * 3.0, r'$\beta_1=0.9$ and $0$', color=COLOR['logit_adam'], ha='right', va='bottom', **TXT)
ax.set_xlabel('Iteration'); ax.set_ylabel(r'Mass off $P_\star$')
ax.set_ylim(1e-13, 30); ax.set_xlim(0, T)
ax.set_yticks([1e-12, 1e-8, 1e-4, 1e0])
panel_label(ax, '(c) Approach to the optimal vertex')

# (d) the same costs multiplied by c
ax = axes[3]
LS = {0.1: (0, (1, 1.3)), 1.0: '-', 10.0: (0, (4, 1.6))}
for m in ['md', 'ours']:
    for c in V['scales']:
        y = np.maximum(np.array(V['mass'][key(m, c)]), 1e-16)
        ax.semilogy(itv, y, color=COLOR[m], ls=LS[c], lw=LW_OURS if m == 'ours' else LW, zorder=3 if m == 'ours' else 2)
ymd = {c: V['mass'][key('md', c)] for c in V['scales']}
ax.text(T * 0.97, ymd[0.1][-1] * 2.2, r'$c=0.1$', color=COLOR['md'], ha='right', va='bottom', **TXT)
i10 = int(np.argmax(np.array(ymd[10.0]) < 1e-11))
ax.text(i10 + 40, 3e-12, r'$c=10$', color=COLOR['md'], ha='left', va='center', **TXT)
ax.text(T * 0.97, ymd[1.0][-1] * 12, r'$c=1$', color=COLOR['md'], ha='right', va='bottom', **TXT)
ax.text(T * 0.97, V['mass'][key('ours', 1.0)][-1] * 0.08, r'$c=0.1,1,10$', color=COLOR['ours'], ha='right', va='top', **TXT)
ax.set_xlabel('Iteration'); ax.set_ylabel(r'Mass off $P_\star$')
ax.set_ylim(1e-13, 30); ax.set_xlim(0, T)
ax.set_yticks([1e-12, 1e-8, 1e-4, 1e0])
panel_label(ax, r'(d) Cost scaled by $c$')

handles = [Line2D([], [], color=COLOR['ours'], lw=LW_OURS, label='OddsAdam (ours), Fisher gauge'),
           Line2D([], [], color=COLOR['ours_uniform'], lw=LW, label='uniform gauge'),
           Line2D([], [], color=COLOR['logit_adam'], lw=LW, label='Sinkhorn logits, implicit'),
           Line2D([], [], color=COLOR['md'], lw=LW, label='Mirror descent'),
           Line2D([], [], color=COLOR['radam'], lw=LW, label='Riemannian Adam')]
leg = fig.legend(handles=handles, loc='upper center', ncol=5, fontsize=7, frameon=False, handlelength=1.8,
                 columnspacing=1.6, bbox_to_anchor=(0.5, 1.0))
for txt in leg.get_texts():
    if txt.get_text().startswith('OddsAdam'):
        txt.set_fontweight('bold'); txt.set_color(COLOR['ours'])
fig.tight_layout(w_pad=0.7, rect=(0, 0, 1, 0.9))
fig.savefig('output/fig_theory.pdf'); fig.savefig('output/fig_theory.png', dpi=200)
print('saved')
