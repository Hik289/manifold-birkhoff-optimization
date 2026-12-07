"""Print the two main result tables of the paper from the result files in results/: test accuracy (%) with the rounded
permutation after 2000 epochs, for recovering latent patch permutations (results/uns) and for merging networks
(results/rb). With --markdown, print Markdown tables between <<<NAME>>> and <<<end>>> markers (used for the README)."""
import glob
import json
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
UNS = [('cifar10', 8), ('cifar10', 16), ('cifar100', 8), ('fmnist', 7), ('fmnist', 14)]
RB = [('cifar10', 512), ('fmnist', 512), ('mnist', 128)]
UNS_M = ['proj_adam', 'radam', 'md', 'mdm', 'logit_adam_k20', 'logit_adam', 'ours']
RB_M = ['wm', 'ste', 'proj_adam', 'radam', 'md', 'mdm', 'logit_adam_k20', 'logit_adam', 'ours']
DNAME = {'cifar10': 'CIFAR-10', 'cifar100': 'CIFAR-100', 'fmnist': 'Fashion-MNIST', 'mnist': 'MNIST'}
MNAME = {'ours': '**BirkhoffAdam (ours)**', 'logit_adam': 'Sinkhorn logits, implicit gradient',
         'logit_adam_k20': 'Sinkhorn logits, 20 unrolled sweeps', 'md': 'Mirror descent',
         'mdm': 'Mirror descent with momentum', 'radam': 'Riemannian Adam', 'proj_adam': 'Projected Adam',
         'wm': 'Weight matching', 'ste': 'Straight-through estimator', 'naive': 'Naive average',
         'identity': 'No unscrambling', 'oracle': 'True permutation'}


def load(kind):
    out = defaultdict(dict)
    for f in glob.glob(os.path.join(RES, kind, '*.json')):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        m = re.match(r'(.+_(?:g|w)\d+)_(.+)$', os.path.basename(f)[:-5])
        if m:
            out[m.group(1)][m.group(2)] = r
    return out


def final(r):
    if r is None:
        return None
    if r.get('diverged'):
        return float('nan')
    fin = r.get('final') or (r.get('log') or [{}])[-1]
    return fin.get('test_hard')


def fmt(v, best=None, md=False):
    if v is None:
        return 'n/a'
    if v != v:
        return 'diverged'
    s = f'{v:.1f}'
    if md and best is not None and abs(v - best) < 1e-9:
        s = f'**{s}**'
    return s


def table(kind, settings, methods, refs, md):
    data = load(kind)
    cols = [(d, x) for d, x in settings if f'{d}_{"g" if kind == "uns" else "w"}{x}' in data]
    if not cols:
        return '', []
    key = lambda d, x: f'{d}_{"g" if kind == "uns" else "w"}{x}'
    head = [('{}, n = {}'.format(DNAME[d], x * x) if kind == 'uns' else f'{DNAME[d]}, width {x}') for d, x in cols]
    rows, gains = [], []
    vals = {c: {m: final(data[key(*c)].get(m)) for m in methods + refs} for c in cols}
    best = {c: max([v for m, v in vals[c].items() if m in methods and v is not None and v == v] or [None]) for c in cols}
    for m in refs:
        rows.append([f'*{MNAME[m]}*'] + [fmt(vals[c][m]) for c in cols])
    for m in methods:
        rows.append([MNAME[m]] + [fmt(vals[c][m], best[c], md) for c in cols])
    for c in cols:
        base = [v for m, v in vals[c].items() if m in methods and m != 'ours' and v is not None and v == v]
        o = vals[c].get('ours')
        if o is not None and o == o and base:
            gains.append(o - max(base))
    if md:
        lines = ['| Method | ' + ' | '.join(head) + ' |', '|:--|' + '--:|' * len(cols)]
        lines += ['| ' + ' | '.join(r) + ' |' for r in rows]
    else:
        rows = [[r[0].strip('*')] + r[1:] for r in rows]
        w = max(len(r[0]) for r in rows) + 2
        lines = ['Method'.ljust(w) + ''.join(h[:22].rjust(24) for h in head)]
        lines += [r[0].ljust(w) + ''.join(x.rjust(24) for x in r[1:]) for r in rows]
    return '\n'.join(lines), gains


def main():
    md = '--markdown' in sys.argv
    tu, gu = table('uns', UNS, UNS_M, ['identity', 'oracle'], md)
    tr, gr = table('rb', RB, RB_M, ['naive'], md)
    cost_p = os.path.join(HERE, '..', 'figures', 'data', 'cost_bench.json')
    cost_md = ''
    if os.path.exists(cost_p):
        cb = json.load(open(cost_p))
        names = [('ours', '**BirkhoffAdam (ours)**'), ('md', 'Mirror descent'), ('logit_adam', 'Sinkhorn logits, implicit gradient'),
                 ('logit_adam_k20', 'Sinkhorn logits, 20 unrolled sweeps'), ('radam', 'Riemannian Adam'), ('proj_adam', 'Projected Adam')]
        sizes = sorted(cb, key=int)
        lines = ['| Method | ' + ' | '.join(f'n = {s}' for s in sizes) + ' |', '|:--|' + '--:|' * len(sizes)]
        for k, name in names:
            vals = [cb[s][k] for s in sizes]
            cells = [(f'{v:.1f}' if v < 100 else f'{v:.0f}') for v in vals]
            if k == 'ours':
                cells = [f'**{c}**' for c in cells]
            lines.append('| ' + name + ' | ' + ' | '.join(cells) + ' |')
        cost_md = '\n'.join(lines)
    if md:
        print('<<<COST>>>\n' + cost_md + '\n<<<end>>>')
        print('<<<UNS>>>\n' + tu + '\n<<<end>>>')
        print('<<<RB>>>\n' + tr + '\n<<<end>>>')
        rng = lambda g: (f'{min(g):+.1f} to {max(g):+.1f}' if g else 'n/a')
        print('<<<UNS_GAIN>>>\n' + rng(gu) + '\n<<<end>>>')
        print('<<<RB_GAIN>>>\n' + rng(gr) + '\n<<<end>>>')
    else:
        print('Recovering latent patch permutations: test accuracy (%) with the rounded permutation')
        print(tu or '(no results)')
        print()
        print('Merging two networks: test accuracy (%) of the merged model')
        print(tr or '(no results)')


if __name__ == '__main__':
    main()
