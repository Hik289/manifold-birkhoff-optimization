"""Turn the final result JSONs (results/{uns,rb}/*.json) into LaTeX: result macros and the two main-text
tables. Accuracies are test accuracies with the rounded (Hungarian) permutation at the end of training. The gain
of the method is measured against the best baseline in the same setting."""
import glob, json, os, re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, '..', 'results')
SEC = os.path.join(HERE, 'output')
UNS = [('cifar10', 8), ('cifar10', 16), ('cifar100', 8), ('fmnist', 7), ('fmnist', 14)]
RB = [('cifar10', 512), ('fmnist', 512), ('mnist', 128)]
UNS_M = ['proj_adam', 'radam', 'md', 'mdm', 'logit_adam_k20', 'logit_adam', 'ours']
RB_M = ['wm', 'ste', 'proj_adam', 'radam', 'md', 'mdm', 'logit_adam_k20', 'logit_adam', 'ours']
DNAME = {'cifar10': 'CIFAR-10', 'cifar100': 'CIFAR-100', 'fmnist': 'Fashion-MNIST', 'mnist': 'MNIST'}
MNAME = {
    'ours': r'\our{} (ours)', 'logit_adam': 'Sinkhorn logits, implicit', 'logit_adam_k20': 'Sinkhorn logits, unrolled',
    'md': 'Mirror descent', 'mdm': 'Mirror descent + momentum', 'radam': 'Riemannian Adam', 'proj_adam': 'Projected Adam',
    'wm': 'Weight matching', 'ste': 'Straight-through', 'naive': 'Naive average', 'identity': 'No unscrambling',
    'oracle': 'True permutation',
}


def load(kind):
    out = defaultdict(dict)
    for f in glob.glob(os.path.join(RAW, kind, '*.json')):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        name = os.path.basename(f)[:-5]
        mt = re.match(r'(.+_(?:g|w)\d+)_(.+)$', name)
        if mt:
            out[mt.group(1)][mt.group(2)] = r
    return out


def final(r, key='test_hard'):
    if r is None:
        return None
    if not r.get('done'):
        return None
    if r.get('diverged'):
        return float('nan')
    fin = r.get('final') or (r.get('log') or [{}])[-1]
    return fin.get(key)


def cell(v, best, ours=False):
    if v is None:
        return 'n/a'
    if v != v:
        return r'\failval{diverged}'
    s = f'{v:.1f}'
    if best is not None and abs(v - best) < 1e-9:
        s = r'\textbf{' + s + '}'
    return s


def gain_cell(v, methods):
    """Accuracy of the method minus that of the best baseline, in points."""
    o = v.get('ours')
    base = [x for m, x in v.items() if m in methods and m != 'ours' and x is not None and x == x]
    if o is None or o != o or not base:
        return 'n/a'
    g = o - max(base)
    return (r'\textbf{%+.1f}' % g) if g > 0 else ('$-$%.1f' % abs(g))


SHOW_UNS = [('cifar10', 8), ('cifar10', 16), ('cifar100', 8), ('fmnist', 7)]
SHOW_RB = [('cifar10', 512), ('fmnist', 512), ('mnist', 128)]
SHORT = {'cifar10': 'CIFAR-10', 'cifar100': 'CIFAR-100', 'fmnist': 'F-MNIST', 'mnist': 'MNIST'}


def header(cols, sub):
    """Two header rows: dataset names (merged over equal neighbours) and the setting below."""
    top, k = [], 0
    while k < len(cols):
        j = k
        while j + 1 < len(cols) and cols[j + 1][0] == cols[k][0]:
            j += 1
        span = j - k + 1
        top.append((SHORT[cols[k][0]], span, k))
        k = j + 1
    row1 = r'\rowcolor{headbg} \multirow{2}{*}{Method} & ' + ' & '.join(
        (r'\multicolumn{%d}{c}{%s}' % (sp, nm)) if sp > 1 else nm for nm, sp, _ in top) + r'\\'
    rules = ''.join(r'\cmidrule(lr){%d-%d}' % (k0 + 2, k0 + sp + 1) for nm, sp, k0 in top if sp > 1)
    row2 = r'\rowcolor{headbg} & ' + ' & '.join(sub(c) for c in cols) + r'\\'
    return [row1, row2]


def table(label, caption, cols, vals, methods, refs, sub, best_of):
    L = [r'\begin{table}[t]', r'\centering', r'\caption{' + caption + '}', r'\label{' + label + '}',
         r'\footnotesize', r'\colortables', r'\setlength{\tabcolsep}{4pt}', r'\renewcommand{\arraystretch}{1.12}',
         r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l' + 'c' * len(cols) + '@{}}', r'\toprule']
    L += header(cols, sub)
    L.append(r'\midrule')
    for m, txt in refs:
        L.append(r'\textit{' + txt + '} & ' + ' & '.join(vals[c].get(m, 'n/a') if isinstance(vals[c].get(m), str)
                                                       else cell(vals[c].get(m), None) for c in cols) + r'\\')
    if refs:
        L.append(r'\midrule')
    best = {c: max([v for k, v in vals[c].items() if k in best_of and isinstance(v, float) and v == v] or [None]) for c in cols}
    for m in methods:
        if all(vals[c].get(m) is None for c in cols):
            continue
        bg = r'\rowcolor{oursbg} ' if m == 'ours' else ''
        L.append(bg + MNAME[m] + ' & ' + ' & '.join(cell(vals[c].get(m), best[c]) for c in cols) + r'\\')
    L.append(r'\midrule')
    L.append(r'\textit{Gain over the best baseline} & ' + ' & '.join(gain_cell(vals[c], best_of) for c in cols) + r'\\')
    L += [r'\bottomrule', r'\end{tabular*}', r'\vspace{-0.8em}', r'\end{table}']
    return '\n'.join(L) + '\n'


def main():
    uns, rb = load('uns'), load('rb')
    macros, gains_u, gains_r = [], [], []
    cols = [(d, g) for d, g in SHOW_UNS if f'{d}_g{g}' in uns]
    vals = {}
    for d, g in cols:
        R = uns[f'{d}_g{g}']
        vals[(d, g)] = {m: final(R.get(m)) for m in UNS_M + ['identity', 'oracle']}
        base = [v for m, v in vals[(d, g)].items() if m in UNS_M and m != 'ours' and v is not None and v == v]
        if vals[(d, g)].get('ours') is not None and base:
            gains_u.append(vals[(d, g)]['ours'] - max(base))
    if cols:
        cap = (r'Test accuracy (\%) of the frozen classifier on test images reordered by the rounded learned permutation '
               r'after 2000 epochs. Columns: dataset and number $n$ of patches. The first two rows are references: the '
               r'shuffled images and the true permutation.')
        open(os.path.join(SEC, 'tab_unscramble.tex'), 'w').write(
            table('tab:unscramble', cap, cols, vals, UNS_M, [('identity', 'Shuffled images'), ('oracle', 'True permutation')],
                  lambda c: f'$n={c[1] * c[1]}$', UNS_M))
    rcols = [(d, w) for d, w in SHOW_RB if f'{d}_w{w}' in rb]
    rvals = {}
    for d, w in rcols:
        R = rb[f'{d}_w{w}']
        rvals[(d, w)] = {m: final(R.get(m)) for m in RB_M + ['naive']}
        anyr = next(iter(R.values()))
        rvals[(d, w)]['ends'] = f"{anyr.get('accA', float('nan')):.1f} / {anyr.get('accB', float('nan')):.1f}"
        base = [v for m, v in rvals[(d, w)].items() if m in RB_M and m != 'ours' and isinstance(v, float) and v == v]
        if rvals[(d, w)].get('ours') is not None and base:
            gains_r.append(rvals[(d, w)]['ours'] - max(base))
    if rcols:
        cap = (r'Test accuracy (\%) of the midpoint of two networks after the hidden units of one are permuted by the '
               r'rounded learned permutations, after 2000 epochs. Columns: dataset and hidden width. The first two rows '
               r'are references: the two networks, and their midpoint without permutation.')
        open(os.path.join(SEC, 'tab_merge.tex'), 'w').write(
            table('tab:merge', cap, rcols, rvals, RB_M, [('ends', 'Networks $A$ / $B$'), ('naive', 'Midpoint, unaligned')],
                  lambda c: f'width {c[1]}', RB_M))
    if gains_u:
        macros += [f'\\newcommand{{\\UnsGainMin}}{{{min(gains_u):.1f}}}', f'\\newcommand{{\\UnsGainMax}}{{{max(gains_u):.1f}}}']
    if gains_r:
        macros += [f'\\newcommand{{\\RbGainMin}}{{{min(gains_r):.1f}}}', f'\\newcommand{{\\RbGainMax}}{{{max(gains_r):.1f}}}']
    for name in ['UnsGainMin', 'UnsGainMax', 'RbGainMin', 'RbGainMax']:
        if not any('{\\' + name + '}' in m for m in macros):
            macros.append(f'\\newcommand{{\\{name}}}{{??}}')
    open(os.path.join(SEC, 'results_macros.tex'), 'w').write('\n'.join(macros) + '\n')
    print('gains unscrambling', [round(x, 2) for x in gains_u])
    print('gains merging', [round(x, 2) for x in gains_r])


if __name__ == '__main__':
    main()
