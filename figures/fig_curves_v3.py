"""Main-text Figure 3 on the three large settings. Panels (a)-(c): the selection curve of every method, the test
accuracy of the rounded permutation at the evaluation with the best validation accuracy among all evaluations of all
its step sizes up to each epoch; at epochs 999 and 2000 it gives the two halves of Table 2. The straight-through
phase (epochs >= 1000) is shaded and the dashed line is the accuracy with the true permutation. Panel (d): sharpness
of the iterate (mean largest entry per row) on F-MNIST for the run that gives each method its whole-run entry."""
import json, os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import setup, FULL
import results_v3 as R

setup()
if len(sys.argv) > 1:
    R.SRC = sys.argv[1]
COLOR = {'ours': '#0b8a3c', 'logit_adam': '#2f6fd0', 'logit_adam_k20': '#7fa8e6', 'gumbel_sinkhorn': '#17a2b8',
         'md': '#e09f3e', 'mdm': '#b5651d', 'radam': '#8e5ab5', 'proj_adam': '#8a8a8a'}
SHORT = {'proj_adam': 'Projected Adam', 'radam': 'Riemannian Adam', 'md': 'Mirror descent', 'mdm': 'MD + momentum',
         'logit_adam_k20': 'Sinkhorn logits, unrolled', 'gumbel_sinkhorn': 'Gumbel–Sinkhorn',
         'logit_adam': 'Sinkhorn logits, implicit', 'ours': 'OddsAdam (ours)'}
ORDER = ['proj_adam', 'radam', 'md', 'mdm', 'logit_adam_k20', 'gumbel_sinkhorn', 'logit_adam', 'ours']
PANELS = [(('fmnist', 14), '(a) F-MNIST, $n=196$'), (('mnist', 14), '(b) MNIST, $n=196$'),
          (('cifar10', 16), '(c) CIFAR-10, $n=256$')]


def oracle(d, g):
    try:
        return json.load(open(os.path.join(R.RAW, R.SRC, 'ref', f'{d}_g{g}_oracle_0.json')))['log'][-1]['test_hard']
    except Exception:
        return None


def series(m, d, g, key):
    b = R.best(m, d, g)
    if b is None:
        return None
    L = [e for e in b['run']['log'] if e['epoch'] > 0]
    return np.array([e['epoch'] for e in L], float), np.array([e[key] for e in L], float), b


def selection(m, d, g):
    """Epochs and test accuracy of the best-validation evaluation up to each epoch (ties: the earliest), as R.best."""
    ev = sorted((e['epoch'], e['val_hard'], e['test_hard']) for x in R.runs(m, d, g) for e in x['log'] if e['epoch'] > 0)
    if not ev:
        return None
    ep, te, best = [], [], None
    for t, v, a in ev:
        if best is None or v > best[0]:
            best = (v, t, a)
        if ep and ep[-1] == t:
            te[-1] = best[2]
        else:
            ep.append(t); te.append(best[2])
    return np.array(ep, float), np.array(te, float)


def panel_label(ax, s):
    ax.set_title(s, fontsize=8, pad=3.5, fontweight='bold')


def shade(ax):
    ax.axvspan(R.HARD_FROM, 2000, color='#eef3fa', zorder=0, lw=0)
    ax.axvline(R.HARD_FROM, color='#9db3d6', lw=0.6, ls='-', zorder=1)


LW_OURS, LW_BASE = 2.1, 1.0
TITLES = ['(a) F-MNIST, 196 patches', '(b) MNIST, 196 patches', '(c) CIFAR-10, 256 patches']

if __name__ == '__main__':
    fig, axes = plt.subplots(1, 4, figsize=(FULL, 2.0), gridspec_kw=dict(wspace=0.36))
    handles = {}
    for ax, ((d, g), _), title in zip(axes[:3], PANELS, TITLES):
        shade(ax)
        for m in ORDER:
            s = selection(m, d, g)
            if s is None:
                continue
            ep, acc = s
            h, = ax.plot(ep, acc, color=COLOR[m], lw=LW_OURS if m == 'ours' else LW_BASE,
                         zorder=6 if m == 'ours' else 3, drawstyle='steps-post', solid_capstyle='round')
            handles[m] = h
        o = oracle(d, g)
        if o is not None:
            ax.axhline(o, color='#555555', ls=(0, (3, 2)), lw=0.75, zorder=2)
        ax.set_xlim(0, 2000); ax.set_xticks([0, 500, 1000, 1500, 2000])
        ax.set_xticklabels(['0', '', '1000', '', '2000'])
        ax.set_xlabel('Epoch', labelpad=1)
        panel_label(ax, title)
    axes[0].set_ylabel('Test accuracy (%)', labelpad=2)
    for x, s, c in [(500, 'relaxed', '#777777'), (1500, 'straight-\nthrough', '#5b7bb0')]:
        axes[0].text(x, 0.04, s, transform=axes[0].get_xaxis_transform(), ha='center', va='bottom', fontsize=6.4,
                     color=c, linespacing=0.9, style='italic')

    ax = axes[3]
    shade(ax)
    d, g = ('fmnist', 14)
    for m in ORDER:
        s = series(m, d, g, 'sharp')
        if s is None:
            continue
        ep, sh, b = s
        ax.plot(ep, sh, color=COLOR[m], lw=LW_OURS if m == 'ours' else LW_BASE * 0.9, zorder=6 if m == 'ours' else 3)
    ax.set_xlim(0, 2000); ax.set_ylim(0, 1.02); ax.set_xticks([0, 500, 1000, 1500, 2000])
    ax.set_xticklabels(['0', '', '1000', '', '2000']); ax.set_xlabel('Epoch', labelpad=1)
    ax.set_ylabel('Sharpness', labelpad=2)
    panel_label(ax, '(d) Sharpness, F-MNIST')

    # legend on top: ours first, then the baselines from the closest to the farthest, then the reference line
    LEG = ['ours', 'logit_adam', 'logit_adam_k20', 'gumbel_sinkhorn', 'md', 'mdm', 'radam', 'proj_adam']
    order = [m for m in LEG if m in handles]
    labels = [SHORT[m] for m in order]
    hs = [Line2D([], [], color=COLOR[m], lw=LW_OURS if m == 'ours' else 1.3) for m in order]
    hs.append(Line2D([], [], color='#555555', ls=(0, (3, 2)), lw=0.8)); labels.append('True permutation')
    leg = fig.legend(hs, labels, loc='upper center', ncol=5, fontsize=6.9, handlelength=1.6,
                     columnspacing=1.3, bbox_to_anchor=(0.5, 1.0), handletextpad=0.4, borderaxespad=0.0,
                     labelspacing=0.25)
    for txt in leg.get_texts():
        if txt.get_text().startswith('OddsAdam'):
            txt.set_fontweight('bold'); txt.set_color(COLOR['ours'])
    fig.subplots_adjust(bottom=0.185, top=0.735, left=0.055, right=0.995)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', 'fig_curves_v3')
    fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=220)
    print('saved', order)
