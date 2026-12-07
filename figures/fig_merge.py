"""Main-text figure: merged-model test accuracy during the optimization of the soft permutations (CIFAR-10),
and final merged accuracy per setting with the two endpoint networks as references (data/raw/rb)."""
import json, os
import numpy as np
import matplotlib.pyplot as plt
from style import setup, COLOR, NAME, COL, panel_label
setup()
RAW = '../results/rb'
SET = [('cifar10', 512), ('fmnist', 512), ('mnist', 128)]
DN = {'cifar10': 'CIFAR-10', 'fmnist': 'F-MNIST', 'mnist': 'MNIST'}
M = ['wm', 'ste', 'md', 'logit_adam_k20', 'logit_adam', 'ours']


def load(key, m):
    f = f'{RAW}/{key}_{m}.json'
    return json.load(open(f)) if os.path.exists(f) else None


fig, axes = plt.subplots(1, 2, figsize=(COL, 1.55), gridspec_kw=dict(width_ratios=[1.0, 1.25]))
kw_leg = dict(fontsize=5.6, handletextpad=0.4, labelspacing=0.2, borderaxespad=0.1)
ax = axes[0]; key = 'cifar10_w512'
for m in ['md', 'logit_adam_k20', 'logit_adam', 'ours', 'ste']:
    r = load(key, m)
    if not r or not r.get('log'):
        continue
    ep = [x['epoch'] for x in r['log']]; acc = [x['test_hard'] for x in r['log']]
    ax.plot(ep, acc, color=COLOR[m], lw=1.3 if m == 'ours' else 0.9, label=NAME[m].replace(' (ours)', ''))
r = load(key, 'wm')
if r:
    ax.axhline((r.get('final') or {}).get('test_hard', np.nan), color=COLOR['wm'], ls=':', lw=0.9, label=NAME['wm'])
ax.set_xscale('log'); ax.set_xlabel('Epoch'); ax.set_ylabel('Merged accuracy (%)')
panel_label(ax, '(a) CIFAR-10')
ax.legend(loc='lower right', handlelength=1.0, **kw_leg)
ax = axes[1]
xs = np.arange(len(SET)); w = 0.8 / len(M)
for k, m in enumerate(M):
    vals = []
    for d, wd in SET:
        r = load(f'{d}_w{wd}', m)
        vals.append((r.get('final') or {}).get('test_hard', 0.0) if r and not r.get('diverged') else 0.0)
    ax.bar(xs + (k - (len(M) - 1) / 2) * w, vals, w, color=COLOR[m])
for i, (d, wd) in enumerate(SET):
    r = next((load(f'{d}_w{wd}', m) for m in M if load(f'{d}_w{wd}', m)), None)
    if r:
        ax.plot([i - 0.42, i + 0.42], [np.mean([r['accA'], r['accB']])] * 2, color='#333333', lw=0.8, ls='--')
ax.set_xticks(xs); ax.set_xticklabels([f'{DN[d]}\n{wd}' for d, wd in SET], fontsize=6)
ax.set_ylabel('Merged accuracy (%)')
panel_label(ax, '(b) All settings')
fig.tight_layout(w_pad=0.4)
fig.savefig('output/fig_merge.pdf'); fig.savefig('output/fig_merge.png', dpi=200)
print('saved')
