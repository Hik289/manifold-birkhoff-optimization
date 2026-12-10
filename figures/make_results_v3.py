"""LaTeX for the permutation-recovery results (protocol v3, see results_v3.py):
  output/tab_main.tex      main-text Table 2 (all methods, six settings, mean, gain row)
  output/tab_phases.tex    appendix: best checkpoint before and after the straight-through switch, step sizes
  output/results_macros.tex  numbers quoted in the text
Missing cells (runs not finished) print as a centred dot so that a partial build still compiles."""
import os, sys
import results_v3 as R

HERE = os.path.dirname(os.path.abspath(__file__))
SEC = os.path.join(HERE, 'output')
MNAME = {
    'proj_adam': 'Projected Adam', 'radam': 'Riemannian Adam', 'md': 'Mirror descent',
    'mdm': 'Mirror descent + momentum', 'logit_adam_k20': 'Sinkhorn logits, unrolled',
    'gumbel_sinkhorn': 'Gumbel--Sinkhorn', 'logit_adam': 'Sinkhorn logits, implicit', 'ours': r'\our{} (ours)',
}
MISSING = r'$\cdot$'
REF = os.path.join(R.RAW, R.SRC, 'ref')


def ref_acc(data, grid, which):
    import json
    f = os.path.join(REF, f'{data}_g{grid}_{which}_0.json')
    try:
        return json.load(open(f))['log'][-1]['test_hard']
    except Exception:
        return None


def fmt(v, bold=False):
    if v is None:
        return MISSING
    s = f'{v:.1f}'
    return r'\textbf{' + s + '}' if bold else s


def _gain_cell(g):
    if g is None:
        return MISSING
    if abs(g) <= 0.05:
        return r'$\pm$0.0'
    return r'\gainval{$+$' + f'{g:.1f}' + '}' if g > 0 else r'\textcolor{black!55}{$-$' + f'{-g:.1f}' + '}'


def _col_stats(T, cols):
    best = {}
    for s in cols:
        vals = [x['test'] for x in T[s].values() if x is not None]
        best[s] = max(vals) if vals else None
    complete = {m: all(T[s][m] is not None for s in cols) for m in R.METHODS}
    mean = {m: (sum(T[s][m]['test'] for s in cols) / len(cols) if complete[m] else None) for m in R.METHODS}
    mvals = [v for v in mean.values() if v is not None]
    best_mean = max(mvals) if mvals else None
    om = mean['ours']
    bl = [v for m, v in mean.items() if m != 'ours' and v is not None]
    gm = None if om is None or not bl else om - max(bl)
    G = {s: g for s, g in R.gains(T).items() if s in cols}
    return best, mean, best_mean, G, gm


CAP_MAIN = (r'\textbf{Learning latent permutations.} Test accuracy (\%) of the rounded permutation at the '
            r'best-validation checkpoint of the relaxed phase (left) and of the whole run (right). Columns: dataset with '
            r'$n$ patches; Mean: average over the three problems. Bold: best; underlined: best baseline; last row: '
            r'\our{} minus the best baseline.')
CAP_SMALL = (r'Learning latent permutations with $8\times8$ patches ($n=64$), in the format of \Cref{tab:main}: test '
             r'accuracy (\%) at the best-validation checkpoint of the relaxed phase (left) and of the whole run '
             r'(right). Bold: best; underlined: best baseline.')


def side_by_side_table(Tr, Tall, cols, out, label, caption, env='table*'):
    """Two column groups, the best checkpoint of the relaxed phase and of the whole run, for the settings `cols`."""
    k = len(cols)
    st = {'rel': _col_stats(Tr, cols), 'all': _col_stats(Tall, cols)}
    names = ' & '.join(R.DATA_NAME[d] for d, g in cols)
    sizes = ' & '.join(f'$n={g * g}$' for d, g in cols)
    L = [r'\begin{%s}[t]' % env, r'\caption{' + caption + '}', r'\label{' + label + '}', r'\centering', r'\small',
         r'\colortables', r'\setlength{\tabcolsep}{3pt}',
         r'\begin{tabularx}{\textwidth}{@{\hspace{4pt}}l' + 'Y' * (k + 1) + 'Y' * (k + 1) + '@{\hspace{4pt}}}', r'\toprule',
         r'\rowcolor{headbg} & \multicolumn{%d}{c}{After the relaxed phase (epochs 1--999)} & '
         r'\multicolumn{%d}{c}{After the straight-through phase (epochs 1--2000)}\\' % (k + 1, k + 1),
         r'\rowcolor{headbg} & ' + names + r' & & ' + names + r' & \\',
         r'\rowcolor{headbg} \multirow{-3}{*}{Method} & ' + sizes + r' & \multirow{-2}{*}{Mean} & ' + sizes +
         r' & \multirow{-2}{*}{Mean}\\', r'\midrule']
    for which, txt in (('identity', 'Shuffled images'), ('oracle', 'True permutation')):
        vals = [ref_acc(d, g, which) for d, g in cols]
        mv = sum(vals) / len(vals) if all(v is not None for v in vals) else None
        half = ' & '.join(fmt(v) for v in vals) + ' & ' + fmt(mv)
        L.append(r'\rowcolor{otherbg} \textit{' + txt + '} & ' + half + ' & ' + half + r'\\')
    L.append(r'\midrule')
    def best_base(T, s):
        b = [x['test'] for mm, x in T[s].items() if mm != 'ours' and x is not None]
        return max(b) if b else None

    def best_base_mean(mean):
        b = [v for mm, v in mean.items() if mm != 'ours' and v is not None]
        return max(b) if b else None

    def cell(v, best, bb, is_base):
        c = fmt(v, v is not None and best is not None and abs(v - best) < 1e-9)
        if is_base and v is not None and bb is not None and abs(v - bb) < 1e-9:
            c = r'\underline{' + c + '}'
        return c

    for m in R.METHODS:
        cells = []
        for key, T in (('rel', Tr), ('all', Tall)):
            best, mean, best_mean, _, _ = st[key]
            for s in cols:
                x = T[s][m]
                cells.append(cell(None if x is None else x['test'], best[s], best_base(T, s), m != 'ours'))
            mv = mean[m]
            cells.append(cell(mv, best_mean, best_base_mean(mean), m != 'ours'))
        pre = r'\rowcolor{oursbg} ' if m == 'ours' else ''
        L.append(pre + MNAME[m] + ' & ' + ' & '.join(cells) + r'\\')
    L.append(r'\midrule')
    g = []
    for key in ('rel', 'all'):
        _, _, _, G, gm = st[key]
        g += [_gain_cell(G.get(s)) for s in cols] + [_gain_cell(gm)]
    L.append(r'\textit{Gain over the best baseline} & ' + ' & '.join(g) + r'\\')
    L += [r'\bottomrule', r'\end{tabularx}', r'\vspace{-0.6em}', r'\end{%s}' % env]
    open(out, 'w').write('\n'.join(L) + '\n')
    return st


def phase_table(Tr, Tall, out):
    """Appendix: the selected checkpoints in detail. For every setting and method: test accuracy at the best checkpoint
    of the relaxed phase and of the whole run (as in the main table), and for the latter its validation accuracy, the
    test accuracy at the last evaluation of the same run, the fractions of patches in their true positions and of
    adjacent pairs that are adjacent in the original image, its step size and its epoch."""
    cols = R.SETTINGS
    pct = lambda v: MISSING if v is None else f'{100 * v:.1f}'
    L = [r'\begin{table}[p]', r'\centering',
         r'\caption{Selected checkpoints of \Cref{tab:main,tab:small} in detail. Relaxed and Whole run: test accuracy '
         r'(\%) at the best-validation checkpoint of the relaxed phase and of the whole run. For the whole-run '
         r'checkpoint: test accuracy at the last evaluation of the same run (Last), percentage of patches in their '
         r'true positions (Exact), step size and epoch.}',
         r'\label{tab:phases}', r'\small', r'\colortables', r'\setlength{\tabcolsep}{3pt}',
         r'\renewcommand{\arraystretch}{1.12}',
         r'\begin{tabularx}{\linewidth}{@{\hspace{3pt}}llYYYYYY@{\hspace{3pt}}}',
         r'\rowcolor{headbg} Setting & Method & Relaxed & Whole run & Last & Exact & Step size & Epoch\\', r'\midrule']
    for k, (d, g) in enumerate(cols):
        for j, m in enumerate(R.METHODS):
            xr, xa = Tr[(d, g)][m], Tall[(d, g)][m]
            head = (r'\multirow{%d}{*}{\shortstack[l]{%s\\$n=%d$}}' % (len(R.METHODS), R.DATA_NAME[d], g * g)) if j == 0 else ''
            pre = r'\rowcolor{oursbg} ' if m == 'ours' else ''
            if xa is None:
                rest = [MISSING] * 4
            else:
                last = xa['run']['log'][-1]
                rest = [fmt(last['test_hard']), pct(xa['exact']), lrfmt(xa['lr']), str(xa['epoch'])]
            L.append(pre + head + ' & ' + MNAME[m] + ' & ' + fmt(None if xr is None else xr['test']) + ' & ' +
                     fmt(None if xa is None else xa['test']) + ' & ' + ' & '.join(rest) + r'\\')
        if k < len(cols) - 1:
            L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabularx}', r'\end{table}']
    open(out, 'w').write('\n'.join(L) + '\n')


def lrfmt(v):
    # step sizes below 0.01 as powers of ten, never as 0.000x
    if v >= 0.01:
        return f'{v:g}'
    import math
    e = math.floor(math.log10(v) + 1e-9)
    mant = round(v / 10 ** e, 6)
    return r'$10^{%d}$' % e if abs(mant - 1) < 1e-6 else r'$%g\cdot10^{%d}$' % (mant, e)


def rounding_table(Tr, out):
    """Appendix: the selected checkpoints of the relaxed phase (the left half of Table 2) in the large settings: test
    accuracy of the soft matrix X_t, of its rounding (the entry of Table 2) and the sharpness of X_t."""
    cols = R.LARGE
    L = [r'\begin{table}[t]', r'\centering',
         r'\caption{Selected checkpoints of the relaxed phase (left half of \Cref{tab:main}). Soft and Rounded: test '
         r'accuracy (\%) of $X_t$ and of its rounding $\hat P_t$; Sharpness: mean over rows of the largest entry of '
         r'$X_t$ (1 at a permutation).}',
         r'\label{tab:rounding}', r'\small', r'\colortables', r'\setlength{\tabcolsep}{3pt}',
         r'\begin{tabularx}{\linewidth}{@{\hspace{4pt}}l' + 'Y' * (3 * len(cols)) + r'@{\hspace{4pt}}}',
         r'\rowcolor{headbg} & ' + ' & '.join(r'\multicolumn{3}{c}{%s, $n=%d$}' % (R.DATA_NAME[d], g * g)
                                             for d, g in cols) + r'\\',
         r'\rowcolor{headbg} \multirow{-2}{*}{Method} & ' + ' & '.join(['Soft & Rounded & Sharpness'] * len(cols))
         + r'\\', r'\midrule']
    for m in R.METHODS:
        cells = []
        for s in cols:
            x = Tr[s][m]
            cells += [MISSING] * 3 if x is None else [fmt(x['soft']), fmt(x['test']), f"{x['sharp']:.2f}"]
        L.append((r'\rowcolor{oursbg} ' if m == 'ours' else '') + MNAME[m] + ' & ' + ' & '.join(cells) + r'\\')
    L += [r'\bottomrule', r'\end{tabularx}', r'\end{table}']
    open(out, 'w').write('\n'.join(L) + '\n')


def rounding_macros(Tr, Tall):
    """Rounding loss (soft minus rounded test accuracy) at the selected checkpoints of the relaxed phase, the rank of
    OddsAdam after the whole run, and a check of the claims of Section 5.3."""
    key = {('fmnist', 14): 'Fmnist', ('mnist', 14): 'Mnist', ('cifar10', 16): 'CifarL'}
    words = {1: 'first', 2: 'second', 3: 'third', 4: 'fourth', 5: 'fifth', 6: 'sixth', 7: 'seventh', 8: 'eighth'}
    M = []
    for s, k in key.items():
        gap = lambda m: None if Tr[s][m] is None else Tr[s][m]['soft'] - Tr[s][m]['test']
        go = gap('ours')
        M.append(r'\newcommand{\RoundGapOurs%s}{%s}' % (k, '??' if go is None else f'{go:.1f}'))
        gg = gap('gumbel_sinkhorn')
        M.append(r'\newcommand{\RoundGapGumbel%s}{%s}' % (k, '??' if gg is None else f'{gg:.1f}'))
        x = Tr[s]['gumbel_sinkhorn']
        M.append(r'\newcommand{\SoftGumbel%s}{%s}' % (k, '??' if x is None else f"{x['soft']:.1f}"))
        M.append(r'\newcommand{\AccRelGumbel%s}{%s}' % (k, '??' if x is None else f"{x['test']:.1f}"))
        # the text compares with the baselines whose soft matrix beats chance (10 classes)
        base = [gap(m) for m in R.METHODS if m != 'ours' and gap(m) is not None and Tr[s][m]['soft'] > 10.0]
        if go is not None and base:
            print(f'  rounding loss {k}: ours {go:.1f}, smallest baseline {min(base):.1f}',
                  '(ours smallest)' if go < min(base) else '(NOT smallest)')
        acc = sorted(((x['test'], m) for m, x in Tall[s].items() if x is not None), reverse=True)
        rank = [m for _, m in acc].index('ours') + 1 if any(m == 'ours' for _, m in acc) else None
        M.append(r'\newcommand{\RankFin%s}{%s}' % (k, '??' if rank is None else words[rank]))
    # the largest percentage of patches in their true positions at a selected checkpoint of the whole run (the
    # Exact column of the phases table) over all methods on the large problems
    ex = [x['exact'] for s in key for x in Tall[s].values() if x is not None]
    done = all(x is not None for s in key for x in Tall[s].values())
    M.append(r'\newcommand{\MaxExactLarge}{%s}' % (f'{100 * max(ex):.1f}' if ex and done else '??'))
    return M


def macros(T, G, gm, out):
    key = {('cifar10', 8): 'CifarS', ('cifar100', 8): 'CifarH', ('svhn', 8): 'Svhn', ('fmnist', 14): 'Fmnist',
           ('mnist', 14): 'Mnist', ('cifar10', 16): 'CifarL'}
    M = ['% generated by figures/make_results_v3.py']
    for s, k in key.items():
        o = T[s].get('ours')
        b = [(x['test'], m) for m, x in T[s].items() if m != 'ours' and x is not None]
        M.append(r'\newcommand{\Acc%s}{%s}' % (k, '??' if o is None else f"{o['test']:.1f}"))
        M.append(r'\newcommand{\Base%s}{%s}' % (k, '??' if not b else f'{max(b)[0]:.1f}'))
        M.append(r'\newcommand{\Gain%s}{%s}' % (k, '??' if s not in G else f'{G[s]:.1f}'))
    large = [G[s] for s in R.LARGE if s in G]
    M.append(r'\newcommand{\GainLargeMin}{%s}' % ('??' if len(large) < 3 else f'{min(large):.1f}'))
    M.append(r'\newcommand{\GainLargeMax}{%s}' % ('??' if len(large) < 3 else f'{max(large):.1f}'))
    M.append(r'\newcommand{\GainMean}{%s}' % ('??' if gm is None else f'{gm:.1f}'))
    # gain of the straight-through phase: best checkpoint of the whole run minus best of the relaxed phase
    Tr = R.table('relaxed')

    def switch_gain(methods):
        d = [T[s][m]['test'] - Tr[s][m]['test'] for s in R.LARGE for m in methods
             if T[s][m] is not None and Tr[s][m] is not None and progress_done(m, s)]
        return '??' if len(d) < len(R.LARGE) * len(methods) else f'{sum(d) / len(d):.1f}'
    M.append(r'\newcommand{\OursSwitchGainLarge}{%s}' % switch_gain(['ours']))
    M.append(r'\newcommand{\LogitSwitchGainLarge}{%s}' % switch_gain(['logit_adam', 'logit_adam_k20', 'gumbel_sinkhorn']))
    # soft-hard gap of OddsAdam at the last evaluation of the relaxed phase, on F-MNIST
    gap = '??'
    x = Tr[('fmnist', 14)]['ours']
    if x is not None:
        L = [e for e in x['run']['log'] if 0 < e['epoch'] < R.HARD_FROM]
        if L and L[-1]['epoch'] >= R.HARD_FROM - 50:
            gap = f"{L[-1]['test_soft'] - L[-1]['test_hard']:.1f}"
    M.append(r'\newcommand{\SoftHardGapFmnist}{%s}' % gap)
    M += phase_macros(T, Tr)
    M += rounding_macros(Tr, T)
    open(out, 'w').write('\n'.join(M) + '\n')


PLAIN = {'proj_adam': 'projected Adam', 'radam': 'Riemannian Adam', 'md': 'mirror descent',
         'mdm': 'mirror descent with momentum', 'logit_adam_k20': 'the unrolled Sinkhorn layer',
         'gumbel_sinkhorn': 'Gumbel--Sinkhorn', 'logit_adam': 'the implicit Sinkhorn layer', 'ours': r'\our{}'}


def phase_macros(Tall, Tr):
    """Numbers of the two-phase reading of the results: gains after the relaxed phase (Rel) and after the whole run
    (Fin) in the large settings, their mean-column gains, the number of large settings that OddsAdam wins after the
    whole run, and the strongest baseline of every large setting."""
    key = {('fmnist', 14): 'Fmnist', ('mnist', 14): 'Mnist', ('cifar10', 16): 'CifarL'}
    M = []
    for tag, T in (('Rel', Tr), ('Fin', Tall)):
        G = R.gains(T)
        for s, k in key.items():
            M.append(r'\newcommand{\Gain%s%s}{%s}' % (tag, k, '??' if s not in G else f'{G[s]:.1f}'))
            M.append(r'\newcommand{\GainAbs%s%s}{%s}' % (tag, k, '??' if s not in G else f'{abs(G[s]):.1f}'))
            o = T[s].get('ours')
            M.append(r'\newcommand{\Acc%s%s}{%s}' % (tag, k, '??' if o is None else f"{o['test']:.1f}"))
            b = [(x['test'], m) for m, x in T[s].items() if m != 'ours' and x is not None]
            M.append(r'\newcommand{\BestBase%s%s}{%s}' % (tag, k, '??' if not b else PLAIN[max(b)[1]]))
            M.append(r'\newcommand{\BestBaseAcc%s%s}{%s}' % (tag, k, '??' if not b else f'{max(b)[0]:.1f}'))
        done = all(s in G for s in key) and all(phase_done(m, s, tag) for s in key for m in R.METHODS)
        large = [G[s] for s in key if s in G]
        M.append(r'\newcommand{\Gain%sLargeMin}{%s}' % (tag, f'{min(large):.1f}' if done else '??'))
        M.append(r'\newcommand{\Gain%sLargeMax}{%s}' % (tag, f'{max(large):.1f}' if done else '??'))
        M.append(r'\newcommand{\NumBest%sLarge}{%s}' % (tag, str(sum(g > 0 for g in large)) if done else '??'))
        M.append(r'\newcommand{\NumBest%sLargeWord}{%s}' % (
            tag, ['none', 'one', 'two', 'three'][sum(g > 0 for g in large)] if done else '??'))
        _, mean, _, _, gm = _col_stats(T, R.LARGE)
        M.append(r'\newcommand{\Gain%sMeanLarge}{%s}' % (tag, '??' if gm is None or not done else f'{gm:.1f}'))
        M.append(r'\newcommand{\Acc%sMeanLarge}{%s}' % (tag, '??' if mean['ours'] is None or not done else f"{mean['ours']:.1f}"))
    return M


def progress_done(m, s):
    return R.progress(m, s[0], s[1]) == 'done'


def phase_done(m, s, tag):
    """Whole run ('Fin'): every surviving configuration has finished. Relaxed phase ('Rel'): every surviving
    configuration has finished or has been evaluated after the last epoch of the relaxed phase."""
    if tag == 'Fin':
        return progress_done(m, s)
    alive = [x for x in R.runs(m, s[0], s[1]) if not x['pruned']]
    return bool(alive) and all(x['done'] or x['epoch'] >= R.HARD_FROM for x in alive)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        R.SRC = sys.argv[1]
    Tall, Tr = R.table('all'), R.table('relaxed')
    # main text: the three large settings, best checkpoint of the relaxed phase and of the whole run side by side
    side_by_side_table(Tr, Tall, R.LARGE, os.path.join(SEC, 'tab_main.tex'), 'tab:main', CAP_MAIN)
    # appendix: the same for the three settings with n = 64, and every checkpoint in detail
    side_by_side_table(Tr, Tall, [s for s in R.SETTINGS if s not in R.LARGE], os.path.join(SEC, 'tab_small.tex'),
                       'tab:small', CAP_SMALL, env='table')
    phase_table(Tr, Tall, os.path.join(SEC, 'tab_phases.tex'))
    rounding_table(Tr, os.path.join(SEC, 'tab_rounding.tex'))
    G, gm = R.gains(Tall), None
    _, mean6, _, _, gm = _col_stats(Tall, R.SETTINGS)
    macros(Tall, G, gm, os.path.join(SEC, 'results_macros.tex'))
    for s in R.SETTINGS:
        print(s, {m: (None if x is None else round(x['test'], 1)) for m, x in Tall[s].items()}, 'gain', G.get(s))
    print('mean gain', gm)
