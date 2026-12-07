"""Main-text figure: test accuracy with the rounded permutation during training (two settings), and exact
recovery of the latent permutation in every setting (data/raw/uns)."""
import glob, json, os, re
import numpy as np
import matplotlib.pyplot as plt
from style import setup, COLOR, NAME, FULL, panel_label
setup()
RAW = '../results/uns'
SET = [('cifar10', 8), ('cifar10', 16), ('cifar100', 8), ('fmnist', 7), ('fmnist', 14)]
DN = {'cifar10': 'CIFAR-10', 'cifar100': 'CIFAR-100', 'fmnist': 'F-MNIST'}
M = ['proj_adam', 'radam', 'md', 'mdm', 'logit_adam_k20', 'logit_adam', 'ours']


def load(setting, m):
    f = f'{RAW}/{setting}_{m}.json'
    return json.load(open(f)) if os.path.exists(f) else None


fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.72), gridspec_kw=dict(width_ratios=[1, 1, 1.35]))
kw_leg = dict(fontsize=5.8, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.2)
for ax, (d, g), lab in [(axes[0], ('cifar10', 8), '(a)'), (axes[1], ('cifar10', 16), '(b)')]:
    key = f'{d}_g{g}'
    for m in M:
        r = load(key, m)
        if not r or not r.get('log'):
            continue
        ep = [x['epoch'] for x in r['log']]; acc = [x['test_hard'] for x in r['log']]
        ax.plot(ep, acc, color=COLOR[m], lw=1.4 if m == 'ours' else 0.9, label=NAME[m].replace(' (ours)', ''),
                zorder=3 if m == 'ours' else 2)
    for ref, ls in [('oracle', '--'), ('identity', ':')]:
        r = load(key, ref)
        if r and r.get('log'):
            ax.axhline(r['log'][-1]['test_hard'], color='#444444', ls=ls, lw=0.8)
    ax.set_xscale('log'); ax.set_xlabel('Epoch'); ax.set_ylabel('Test accuracy (%)')
    panel_label(ax, f'{lab} {DN[d]}, $n={g * g}$')
axes[0].legend(loc='lower right', handlelength=1.1, ncol=1, **kw_leg)
ax = axes[2]
xs = np.arange(len(SET)); w = 0.8 / len(M)
for k, m in enumerate(M):
    vals = []
    for d, g in SET:
        r = load(f'{d}_g{g}', m)
        vals.append(100 * r['log'][-1]['exact'] if r and r.get('log') and not r.get('diverged') else 0.0)
    ax.bar(xs + (k - (len(M) - 1) / 2) * w, vals, w, color=COLOR[m], label=NAME[m])
ax.set_xticks(xs); ax.set_xticklabels([f'{DN[d]}\n$n={g * g}$' for d, g in SET], fontsize=6)
ax.set_ylabel('Exact recovery (%)'); ax.set_ylim(0, 105)
panel_label(ax, '(c) Patches placed correctly')
fig.tight_layout(w_pad=0.6)
fig.savefig('output/fig_unscramble.pdf'); fig.savefig('output/fig_unscramble.png', dpi=200)
print('saved')
