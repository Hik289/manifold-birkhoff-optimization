"""Table 4 (main text): ablations of OddsAdam on the two largest settings, at the two step sizes that the full
method keeps after successive halving, and the closest baseline, the Sinkhorn layer with the exact implicit
gradient, with beta1 = 0.9 (as in Table 2) and beta1 = 0, at its two step sizes 0.1 and 0.3. Every number is the
test accuracy (%) of the rounded permutation at the best-validation checkpoint over the two step sizes. Sources:
results/final_v3 (full method, Sinkhorn layer), abl_v3 (variants, straight-through from the start, Sinkhorn layer
with beta1 = 0) and wave_p1 (relaxed loss for all 2000 epochs). Also writes the ablation macros (mean change in
points over the two settings)."""
import glob, json, os
import results_v3 as R

HERE = os.path.dirname(os.path.abspath(__file__))
SEC = os.path.join(HERE, 'output')
SET = [('fmnist', 14), ('cifar10', 16)]
LRS = {('fmnist', 14): [3, 10], ('cifar10', 16): [0.3, 1]}
LRS_LOGIT = {('fmnist', 14): [0.1, 0.3], ('cifar10', 16): [0.1, 0.3]}
MISSING = r'$\cdot$'

# (group, label, source, registry method, required extras, forbidden extras, step sizes)
ROWS = [
    (None, r'\our{} (full)', R.SRC, 'ours_nomom', {'hard_from': 1000}, (), LRS),
    ('Gauge', 'uniform gauge', 'abl_v3', 'ours_uniform', {'hard_from': 1000, 'beta1': 0}, (), LRS),
    ('Gauge', 'target marginals in centring', 'abl_v3', 'ours_target', {'hard_from': 1000, 'beta1': 0}, (), LRS),
    ('Gauge', 'exact Fisher gauge', 'abl_v3', 'ours_exact', {'hard_from': 1000, 'beta1': 0}, (), LRS),
    ('Moments', r'momentum $\beta_1=0.9$ in the chart', 'abl_v3', 'ours', {'hard_from': 1000}, ('beta1',), LRS),
    ('Moments', r're-gauged momentum $\beta_1=0.9$', 'abl_v3', 'ours_rgm', {'hard_from': 1000}, ('beta1',), LRS),
    ('Moments', 'factored second moment', 'abl_v3', 'ours_fact', {'hard_from': 1000, 'beta1': 0}, (), LRS),
    ('Moments', 'scalar second moment', 'abl_v3', 'eradam', {'hard_from': 1000, 'beta1': 0}, (), LRS),
    ('Protocol', 'relaxed loss only', 'wave_p1', 'ours_nomom', {}, ('hard', 'hard_from'), LRS),
    ('Protocol', 'straight-through from the start', 'abl_v3', 'ours_nomom', {'hard': 1}, ('hard_from',), LRS),
    ('Closest baseline: Sinkhorn logits, implicit', r'$\beta_1=0.9$', R.SRC, 'logit_adam', {'hard_from': 1000},
     ('beta1',), LRS_LOGIT),
    ('Closest baseline: Sinkhorn logits, implicit', r'$\beta_1=0$', 'abl_v3', 'logit_adam',
     {'hard_from': 1000, 'beta1': 0}, (), LRS_LOGIT),
]


def best(src, method, d, g, req, forb, lrs):
    cand, last = [], []
    for f in glob.glob(os.path.join(R.RAW, src, f'{d}_g{g}_{method}_*.json')):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        a = r['args']
        if a.get('method') != method or a.get('data') != d or a.get('grid') != g:
            continue
        if not any(abs(a['lr'] - lr) < 1e-12 for lr in lrs[(d, g)]):
            continue
        if any(abs(float(a.get(k, -1)) - v) > 1e-12 for k, v in req.items()):
            continue
        if any(k in a for k in forb) or any(k in a for k in ('decay', 'temper', 'tsched')):
            continue
        if method == 'ours_nomom' and 'beta1' in a:
            continue
        last.append(2000 if r.get('done') or r.get('diverged') else max([e['epoch'] for e in r.get('log') or []] + [0]))
        if r.get('diverged') and not r.get('log'):
            cand.append((-1, None, True))
        for e in r.get('log') or []:
            if e['epoch'] > 0:
                cand.append((e['val_hard'], e, bool(r.get('diverged'))))
    if not cand:
        return None
    v, e, div = max(cand, key=lambda t: t[0])
    return {'test': None if e is None else e['test_hard'], 'diverged': div and e is None,
            'complete': len(last) == len(lrs[(d, g)]) and min(last) >= 2000, 'epoch': min(last)}


def main():
    vals = {lab: {s: best(src, m, s[0], s[1], req, forb, lrs) for s in SET} for _, lab, src, m, req, forb, lrs in ROWS}
    full = vals[ROWS[0][1]]
    L = [r'\begin{table}[t]', r'\centering',
         r'\caption{\textbf{Ablations.} Test accuracy (\%) at the best-validation checkpoint when one component of '
         r'\our{} is changed, at the step sizes that the full method keeps, and of the implicit Sinkhorn layer. Red: '
         r'more than three points below the full method.}',
         r'\label{tab:ablation}', r'\small', r'\colortables', r'\setlength{\tabcolsep}{4pt}',
         r'\begin{tabularx}{\linewidth}{@{\hspace{4pt}}lYY@{\hspace{4pt}}}',
         r'\rowcolor{headbg} & F-MNIST & CIFAR-10\\', r'\rowcolor{headbg} \multirow{-2}{*}{Variant} & $n=196$ & $n=256$\\',
         r'\midrule']
    group = None
    for grp, lab, *_ in ROWS:
        if grp != group and grp is not None:
            L.append(r'\multicolumn{3}{@{\hspace{4pt}}l}{\textit{' + grp + r'}}\\')
            group = grp
        cells = []
        for s in SET:
            x = vals[lab][s]
            if x is None:
                cells.append(MISSING)
            elif x.get('diverged'):
                cells.append(r'\failval{diverged}')
            else:
                c = f"{x['test']:.1f}"
                f0 = full[s]
                if grp is not None and f0 is not None and f0.get('test') is not None and x['test'] < f0['test'] - 3:
                    c = r'\cellcolor{red!12}' + c
                cells.append(c)
        pre = r'\rowcolor{oursbg} ' if grp is None else r'\quad '
        L.append(pre + lab + ' & ' + ' & '.join(cells) + r'\\')
    L += [r'\bottomrule', r'\end{tabularx}', r'\vspace{-1.0em}', r'\end{table}']
    open(os.path.join(SEC, 'tab_ablation.tex'), 'w').write('\n'.join(L) + '\n')

    def diff(lab_a, lab_b):
        """Mean over the two settings of (row a) minus (row b), in points; '??' until both rows are complete."""
        A, B = vals[lab_a], vals[lab_b]
        d = [A[s]['test'] - B[s]['test'] for s in SET
             if A[s] and B[s] and A[s].get('test') is not None and B[s].get('test') is not None]
        return '??' if len(d) < len(SET) else f'{sum(d) / len(d):.1f}'
    full_lab = ROWS[0][1]
    M = [r'\newcommand{\AblUniform}{%s}' % diff(full_lab, 'uniform gauge'),
         r'\newcommand{\AblTarget}{%s}' % diff(full_lab, 'target marginals in centring'),
         r'\newcommand{\AblExact}{%s}' % diff(full_lab, 'exact Fisher gauge'),
         r'\newcommand{\AblMomentum}{%s}' % diff(full_lab, r'momentum $\beta_1=0.9$ in the chart'),
         r'\newcommand{\AblFactor}{%s}' % diff('exact Fisher gauge', r'$\beta_1=0$'),
         r'\newcommand{\AblLogitBeta}{%s}' % diff(r'$\beta_1=0$', r'$\beta_1=0.9$')]

    def phrase(d, neg, pos):
        """Signed difference as words: '<pos> x points' if d > 0, '<neg> x points' if d < 0, '??' if unknown."""
        if d == '??':
            return '??'
        v = float(d)
        return f'{pos if v >= 0 else neg} {abs(v):.1f} points'
    M += [r'\newcommand{\AblFactorPhrase}{%s}' % phrase(diff('exact Fisher gauge', r'$\beta_1=0$'), 'adds', 'costs'),
          r'\newcommand{\AblLogitBetaPhrase}{%s}' % phrase(diff(r'$\beta_1=0$', r'$\beta_1=0.9$'),
                                                            'lowers its accuracy by', 'raises its accuracy by')]
    # per row: a sign-aware phrase comparing it with the full method on both problems, e.g.
    # 'is 7.7 points worse on F-MNIST but 0.9 better on CIFAR-10'
    KEYS = [('uniform gauge', 'Uniform'), ('target marginals in centring', 'Target'), ('exact Fisher gauge', 'Exact'),
            (r'momentum $\beta_1=0.9$ in the chart', 'Momentum'), (r're-gauged momentum $\beta_1=0.9$', 'Rgm'),
            ('factored second moment', 'Fact'), ('scalar second moment', 'Scalar'),
            ('relaxed loss only', 'RelaxOnly'), ('straight-through from the start', 'StStart')]
    NAME = {('fmnist', 14): 'F-MNIST', ('cifar10', 16): 'CIFAR-10'}

    def versus(lab, ref=None):
        """Row `lab` against the row `ref` (default: the full method), per problem."""
        R0 = full if ref is None else vals[ref]
        d = []
        for s in SET:
            A, B = vals[lab][s], R0[s]
            if not (A and B and A.get('test') is not None and B.get('test') is not None):
                return '??'
            d.append(A['test'] - B['test'])
        w = ['worse' if x < 0 else 'better' for x in d]        # the text states the order F-MNIST, CIFAR-10 once
        if all(abs(x) < 1 for x in d):
            return 'is within one point on both'
        if w[0] == w[1]:
            return f'is {abs(d[0]):.1f} and {abs(d[1]):.1f} points {w[0]}'
        return f'is {abs(d[0]):.1f} points {w[0]} and {abs(d[1]):.1f} {w[1]}'
    for lab, key in KEYS:
        M.append(r'\newcommand{\AblVs%s}{%s}' % (key, versus(lab)))
    # the implicit Sinkhorn layer with beta1 = 0 against the exact-gauge variant of OddsAdam (beta1 = 0 too): the two
    # differ only by the factor X_t in the input of Adam; and the layer with beta1 = 0 against beta1 = 0.9
    M.append(r'\newcommand{\AblVsLayer}{%s}' % versus(r'$\beta_1=0$', 'exact Fisher gauge'))
    M.append(r'\newcommand{\AblVsLayerBeta}{%s}' % versus(r'$\beta_1=0$', r'$\beta_1=0.9$'))
    open(os.path.join(SEC, 'results_macros_abl.tex'), 'w').write('\n'.join(M) + '\n')
    for _, lab, *_ in ROWS:
        print(f'{lab:40s}', {f'{d}{g}': (None if x is None else (x.get('test') and round(x['test'], 1),
                                                                   'done' if x.get('complete') else f"ep{x.get('epoch')}"))
                             for (d, g), x in vals[lab].items()})
    print('\n'.join(M))


if __name__ == '__main__':
    main()
