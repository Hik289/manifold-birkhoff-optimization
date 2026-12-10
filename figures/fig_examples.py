"""Qualitative figure: test images with shuffled patches, after the permutation learned by the two strongest baselines
and by OddsAdam, and the originals (CIFAR-10, n = 256 patches of 2x2 pixels). For every method the run is the
configuration that gives its entry in Table 2 (results_v3.best), and the permutation is its rounding at the end of
training. Needs the CIFAR-10 test batch (path in the environment variable CIFAR)."""
import json, os, pickle, sys
import results_v3 as R
import numpy as np
import matplotlib.pyplot as plt
from style import setup, COL
setup()
CIFAR = os.environ.get('CIFAR', '../data/cifar10/cifar-10-batches-py/test_batch')
KEY = sys.argv[1] if len(sys.argv) > 1 else 'cifar10_g16'
TITLE = {'gumbel_sinkhorn': 'Gumbel–\nSinkhorn', 'logit_adam': 'Sinkhorn logits,\nimplicit', 'logit_adam_k20': 'Sinkhorn logits,\nunrolled',
         'md': 'Mirror\ndescent', 'mdm': 'Mirror descent,\nmomentum', 'radam': 'Riemannian\nAdam',
         'proj_adam': 'Projected\nAdam', 'ours': 'OddsAdam\n(ours)'}
BASE = ['proj_adam', 'radam', 'md', 'mdm', 'logit_adam_k20', 'gumbel_sinkhorn', 'logit_adam']
CLASSES = [int(c) for c in os.environ.get('CLASSES', '0,1,7').split(',')]          # airplane, automobile, ship, horse: the first test image of each class
g = int(KEY.split('_g')[1]); n = g * g; ps = 32 // g


DATA = KEY.split('_g')[0]


def load(m):
    b = R.best(m, DATA, g)
    if b is None:
        return None
    r = json.load(open(b['run']['path']))
    if r.get('diverged') or not r.get('perm'):
        return None
    r['best_test'] = b['test']
    return r


res = {m: load(m) for m in BASE + ['ours']}
acc = {m: r['best_test'] for m, r in res.items() if r}
best = sorted([m for m in BASE if m in acc], key=lambda m: -acc[m])[:2]
methods = best[::-1] + ['ours']
with open(CIFAR, 'rb') as f:
    b = pickle.load(f, encoding='latin1')
imgs = b['data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1); labels = np.array(b['labels'])
idx = [int(np.flatnonzero(labels == c)[0]) for c in CLASSES]


def patches(x):
    return x.reshape(g, ps, g, ps, 3).transpose(0, 2, 1, 3, 4).reshape(n, ps, ps, 3)


def image(pt):
    return pt.reshape(g, g, ps, ps, 3).transpose(0, 2, 1, 3, 4).reshape(32, 32, 3)


sigma = np.array(res['ours']['sigma'])
cols = ['Shuffled\ninput'] + [TITLE[m] for m in methods] + ['Original\nimage']
fig, axes = plt.subplots(len(idx), len(cols), figsize=(COL, COL * len(idx) / len(cols) * 1.12))
for r, i in enumerate(idx):
    P = patches(imgs[i]); S = P[sigma]
    row = [image(S)] + [image(S[np.array(res[m]['perm'])]) for m in methods] + [imgs[i]]
    for c, im in enumerate(row):
        ax = axes[r, c]; ax.imshow(im, interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(c == len(methods))
            sp.set_color('#0b8a3c'); sp.set_linewidth(1.4)
        if r == 0:
            ax.set_title(cols[c], fontsize=6.2, pad=2.5, linespacing=1.0,
                         color='#0b8a3c' if c == len(methods) else '#222222',
                         fontweight='bold' if c == len(methods) else 'normal')
fig.subplots_adjust(wspace=0.05, hspace=0.05, left=0.005, right=0.995, bottom=0.005, top=0.88)
fig.savefig('output/fig_examples.pdf'); fig.savefig('output/fig_examples.png', dpi=250)
print('saved', methods)
