"""Qualitative figure: test images with shuffled patches, after the permutation learned by each method, and the
originals (CIFAR-10, n = 256 patches). Needs the CIFAR-10 test batch (path in CIFAR) and the result JSONs."""
import json, os, pickle, sys
import numpy as np
import matplotlib.pyplot as plt
from style import setup, NAME, COL
setup()
CIFAR = os.environ.get('CIFAR', 'data/cifar10/test_batch')
KEY = sys.argv[1] if len(sys.argv) > 1 else 'cifar10_g16'
METHODS = sys.argv[2].split(',') if len(sys.argv) > 2 else ['logit_adam_k20', 'logit_adam', 'ours']
g = int(KEY.split('_g')[1]); n = g * g
with open(CIFAR, 'rb') as f:
    b = pickle.load(f, encoding='latin1')
imgs = b['data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
idx = [3, 10, 21, 44]
ps = 32 // g


def patches(x):
    return x.reshape(g, ps, g, ps, 3).transpose(0, 2, 1, 3, 4).reshape(n, ps, ps, 3)


def image(pt):
    return pt.reshape(g, g, ps, ps, 3).transpose(0, 2, 1, 3, 4).reshape(32, 32, 3)


res = {m: json.load(open(f'../results/uns/{KEY}_{m}.json')) for m in METHODS}
sigma = np.array(next(iter(res.values()))['sigma'])
cols = ['Shuffled'] + [NAME[m].replace(' (ours)', '\n(ours)') for m in METHODS] + ['Original']
fig, axes = plt.subplots(len(idx), len(cols), figsize=(COL, COL * len(idx) / len(cols) * 1.02))
for r, i in enumerate(idx):
    P = patches(imgs[i]); S = P[sigma]
    row = [image(S)] + [image(S[np.array(res[m]['perm'])]) for m in METHODS] + [imgs[i]]
    for c, im in enumerate(row):
        ax = axes[r, c]; ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if r == 0:
            ax.set_title(cols[c], fontsize=5.6, pad=2)
fig.subplots_adjust(wspace=0.04, hspace=0.04, left=0, right=1, bottom=0, top=0.9)
fig.savefig('output/fig_examples.pdf'); fig.savefig('output/fig_examples.png', dpi=220)
print('saved')
