"""Result tables of the paper from the result files in results/ (recovering latent patch permutations, protocol v3).

Main table: for every method and each of the three large settings, the test accuracy (%) of the rounded
permutation at the evaluation with the best validation accuracy over the method's step sizes and evaluations, among
the evaluations of the relaxed phase and among all evaluations of the run, read from results/final_v3 by the
selection rule of the paper (figures/results_v3.py), with their mean and the reference runs of results/final_v3/ref
(shuffled images, true permutation) as the first two rows. Second table: the settings with n = 64 patches, whole
run. Ablation table (shown once results/abl_v3 holds results):
the variants of figures/make_ablation_v3.py, selected the same way over the two step sizes that the full method
keeps. A cell whose runs have not all finished shows 'running'.

    python scripts/summarize_results.py                  # plain-text tables with the progress of unfinished cells
    python scripts/summarize_results.py --markdown       # Markdown blocks between <<<NAME>>> and <<<end>>> (README)
    python scripts/summarize_results.py --results .      # read final_v3/, abl_v3/, wave_p1/ of another folder
"""
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'figures'))
import results_v3 as R  # noqa: E402  (selection rule and settings of the paper)
import make_ablation_v3 as A  # noqa: E402  (ablation variants of the paper)

RUNNING = 'running'
MNAME = {'proj_adam': 'Projected Adam', 'radam': 'Riemannian Adam', 'md': 'Mirror descent',
         'mdm': 'Mirror descent + momentum', 'logit_adam_k20': 'Sinkhorn logits, unrolled',
         'gumbel_sinkhorn': 'Gumbel–Sinkhorn', 'logit_adam': 'Sinkhorn logits, implicit', 'ours': 'ROAM (ours)'}
REFS = [('identity', 'Shuffled images'), ('oracle', 'True permutation')]


def head(d, g, md):
    return f'{R.DATA_NAME[d]}<br>n = {g * g}' if md else f'{R.DATA_NAME[d]} n={g * g}'


def ref_acc(d, g, which):
    """Test accuracy of a reference run in final_v3/ref (None while it is missing or unfinished)."""
    try:
        r = json.load(open(os.path.join(R.RAW, R.SRC, 'ref', f'{d}_g{g}_{which}_0.json')))
    except Exception:
        return None
    return r['log'][-1]['test_hard'] if r.get('done') and r.get('log') else None


def state(m, s, phase):
    """'done' once every surviving configuration has finished (whole run) or has been evaluated after the relaxed
    phase (relaxed phase); otherwise the progress, e.g. 'ep 1350', or 'missing'."""
    rs = [x for x in R.runs(m, *s) if not x['pruned']]
    if not rs:
        return 'missing'
    ok = all(x['done'] or (phase == 'relaxed' and x['epoch'] >= R.HARD_FROM) for x in rs)
    return 'done' if ok else f"ep {max(x['epoch'] for x in rs)}"


def phase_block(settings, phase, with_mean):
    """Cells of one phase: per method the test accuracy in every setting (None while running), their mean over the
    settings, and the flags of the best method and of the best baseline per column."""
    T = R.table(phase)
    st = {(s, m): state(m, s, phase) for s in settings for m in R.METHODS}
    val = {(s, m): (T[s][m]['test'] if st[(s, m)] == 'done' and T[s][m] is not None else None)
           for s in settings for m in R.METHODS}
    cols = list(settings) + (['mean'] if with_mean else [])
    for m in R.METHODS:
        v = [val[(s, m)] for s in settings]
        val[('mean', m)] = sum(v) / len(v) if with_mean and all(x is not None for x in v) else None
    complete = {c: all(val[(c, m)] is not None for m in R.METHODS) for c in cols}
    best, base = {}, {}
    for c in cols:
        if complete[c]:
            best[c] = max(val[(c, m)] for m in R.METHODS)
            base[c] = max(val[(c, m)] for m in R.METHODS if m != 'ours')
    refs = {}
    for which, _ in REFS:
        v = [ref_acc(d, g, which) for d, g in settings]
        refs[which] = v + ([sum(v) / len(v) if all(x is not None for x in v) else None] if with_mean else [])
    return dict(cols=cols, st=st, val=val, complete=complete, best=best, base=base, refs=refs)


def fmt(v, c, m, B, style):
    """One method cell: bold for the best method, underlined for the best baseline (complete columns only)."""
    if v is None:
        return RUNNING
    s = f'{v:.1f}'
    if not B['complete'][c] or style == 'text':
        return s
    if abs(v - B['best'][c]) < 1e-9:
        return f'<b>{s}</b>' if style == 'html' else f'**{s}**'
    if m != 'ours' and abs(v - B['base'][c]) < 1e-9:
        return f'<ins>{s}</ins>' if style == 'html' else s
    return s


def gain_cell(c, B):
    if not B['complete'][c]:
        return RUNNING
    g = f"{B['val'][(c, 'ours')] - B['base'][c]:+.1f}"
    return '±0.0' if g in ('+0.0', '-0.0') else g.replace('-', '−')


def large_table(style):
    """Rows of the main table: the three large settings and their mean, after the relaxed phase and after the whole
    run, as in the paper. Each row: label, then the cells of the relaxed phase, then those of the whole run."""
    blocks = [phase_block(R.LARGE, ph, True) for ph in ('relaxed', 'all')]
    rows = []
    for which, label in REFS:
        cells = [RUNNING if v is None else f'{v:.1f}' for B in blocks for v in B['refs'][which]]
        rows.append(('ref', label, cells))
    for m in R.METHODS:
        cells = [fmt(B['val'][(c, m)], c, m, B, style) for B in blocks for c in B['cols']]
        rows.append(('ours' if m == 'ours' else 'method', MNAME[m], cells))
    rows.append(('gain', 'Gain over the best baseline', [gain_cell(c, B) for B in blocks for c in B['cols']]))
    n_done = sum(v == 'done' for B in blocks for v in B['st'].values())
    n_all = sum(len(B['st']) for B in blocks)
    return rows, n_done, n_all


def small_table(md):
    """Rows of the table of the three settings with n = 64 patches, whole run."""
    small = [s for s in R.SETTINGS if s not in R.LARGE]
    B = phase_block(small, 'all', False)
    rows = []
    for which, label in REFS:
        rows.append([f'*{label}*' if md else label] + [RUNNING if v is None else f'{v:.1f}' for v in B['refs'][which]])
    for m in R.METHODS:
        name = f'**{MNAME[m]}**' if md and m == 'ours' else MNAME[m]
        rows.append([name] + [fmt(B['val'][(c, m)], c, m, B, 'md' if md else 'text') for c in B['cols']])
    rows.append(['*Gain over the best baseline*' if md else 'Gain over the best baseline'] +
                [gain_cell(c, B) for c in B['cols']])
    n_done = sum(v == 'done' for v in B['st'].values())
    return [head(d, g, md) for d, g in small], rows, n_done, len(B['st'])


def html_large(rows):
    """The main table as HTML (two header rows), so that GitHub renders the two phases side by side."""
    th = lambda s, a='': f'<th{a}>{s}</th>'
    nb = lambda s: s.replace('-', '&#8209;')                     # no line break inside F-MNIST, CIFAR-10
    sub = ''.join(th(f'{nb(R.DATA_NAME[d])}<br><sub>n&nbsp;=&nbsp;{g * g}</sub>') for d, g in R.LARGE) + th('Mean')
    out = ['<table>', '<thead>',
           '<tr>' + th('Method', ' rowspan="2" align="left"') +
           th('Relaxed phase (epochs 1–999)', ' colspan="4"') +
           th('Whole run (epochs 1–2000)', ' colspan="4"') + '</tr>',
           '<tr>' + sub + sub + '</tr>', '</thead>', '<tbody>']
    for kind, label, cells in rows:
        name = {'ref': f'<i>{label}</i>', 'ours': f'<b>{label}</b>', 'gain': f'<i>{label}</i>'}.get(kind, label)
        out.append('<tr><td>' + name + '</td>' + ''.join(f'<td align="right">{c}</td>' for c in cells) + '</tr>')
    return '\n'.join(out + ['</tbody>', '</table>'])


def abl_label(lab, md):
    lab = lab.replace(r'\our{}', 'ROAM').replace(r'\ours{}', 'ROAM')
    lab = re.sub(r'\$\\beta_1\s*=\s*([0-9.]+)\$', (lambda m: f'β<sub>1</sub> = {m.group(1)}') if md else
                 (lambda m: f'beta1 = {m.group(1)}'), lab)
    return lab.replace('$', '').replace('\\', '')


def abl_runs(src, method, d, g, req, forb, lrs):
    """The result files of one ablation cell, with the filter of make_ablation_v3.best()."""
    out = []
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
        out.append(r)
    return out


def abl_table(md):
    """Rows of the ablation table (None while results/abl_v3 holds no result file)."""
    if not [f for f in glob.glob(os.path.join(R.RAW, 'abl_v3', '*.json')) if not os.path.basename(f).startswith('_')]:
        return None
    rows, n_done, n_all = [], 0, 0
    for grp, lab, src, m, req, forb, lrs in A.ROWS:
        cells = []
        for d, g in A.SET:
            rs = abl_runs(src, m, d, g, req, forb, lrs)
            done = len({r['args']['lr'] for r in rs}) == len(lrs[(d, g)]) and all(r.get('done') for r in rs)
            n_all += 1
            n_done += done
            x = A.best(src, m, d, g, req, forb, lrs) if done else None
            if not done:
                cells.append(RUNNING)
            elif x is None or x.get('diverged') or x.get('test') is None:
                cells.append('diverged')
            else:
                cells.append(f"{x['test']:.1f}")
        name = abl_label(lab, md)
        rows.append([grp or ('—' if md else '-'), f'**{name}**' if md and grp is None else name] + cells)
    return [head(d, g, md) for d, g in A.SET], rows, n_done, n_all


def markdown(heads, rows, first):
    k = len(rows[0]) - len(heads)
    lines = ['| ' + ' | '.join(first[:k] + heads) + ' |', '|' + ':--|' * k + '--:|' * len(heads)]
    return '\n'.join(lines + ['| ' + ' | '.join(r) + ' |' for r in rows])


def text(heads, rows, first):
    k = len(rows[0]) - len(heads)
    w = [max(len(str(r[j])) for r in rows + [first[:k]]) + 2 for j in range(k)]
    cw = max([len(h) for h in heads] + [len(c) for r in rows for c in r[k:]]) + 2
    out = [''.join(first[j].ljust(w[j]) for j in range(k)) + ''.join(h.rjust(cw) for h in heads)]
    out += [''.join(str(r[j]).ljust(w[j]) for j in range(k)) + ''.join(c.rjust(cw) for c in r[k:]) for r in rows]
    return '\n'.join(out)


def note(n_done, n_all, what):
    if n_done == n_all:
        return ''
    return (f'*{RUNNING}*: the runs of this cell have not finished yet ({n_done} of {n_all} {what} are complete); '
            'the table is regenerated from the result files when they finish.')


def main():
    md = '--markdown' in sys.argv
    if '--results' in sys.argv:
        R.RAW = os.path.abspath(sys.argv[sys.argv.index('--results') + 1])
    large, l_done, l_all = large_table('html' if md else 'text')
    s_heads, s_rows, s_done, s_all = small_table(md)
    abl = abl_table(md)
    if md:
        print('<<<MAIN>>>\n' + html_large(large) + '\n<<<end>>>')
        print('<<<MAIN_NOTE>>>\n' + note(l_done, l_all, 'method–phase–setting cells') + '\n<<<end>>>')
        print('<<<SMALL>>>\n' + markdown(s_heads, s_rows, ['Method']) + '\n<<<end>>>')
        print('<<<SMALL_NOTE>>>\n' + note(s_done, s_all, 'method–setting cells') + '\n<<<end>>>')
        print('<<<ABL>>>\n' + ('' if abl is None else markdown(abl[0], abl[1], ['Changed component', 'Variant'])) +
              '\n<<<end>>>')
        print('<<<ABL_NOTE>>>\n' + ('' if abl is None else note(abl[2], abl[3], 'cells')) + '\n<<<end>>>')
        return
    print('Recovering latent patch permutations: test accuracy (%) of the rounded permutation at the best-validation '
          f'checkpoint ({os.path.relpath(os.path.join(R.RAW, R.SRC))})')
    names = [f'{R.DATA_NAME[d]} n={g * g}' for d, g in R.LARGE] + ['Mean']
    heads = [f'relaxed: {h}' for h in names] + [f'whole run: {h}' for h in names]
    print(text(heads, [[label] + cells for _, label, cells in large], ['Method']))
    print(f'{l_done} of {l_all} method-phase-setting cells complete')
    print()
    print('Settings with n = 64 patches, whole run')
    print(text(s_heads, s_rows, ['Method']))
    print(f'{s_done} of {s_all} method-setting cells complete')
    print()
    if abl is None:
        print('Ablations: no result files in abl_v3 yet')
    else:
        print('Ablations: test accuracy (%) at the best-validation checkpoint over the two step sizes of the full method')
        print(text(abl[0], abl[1], ['Changed component', 'Variant']))
        print(f'{abl[2]} of {abl[3]} cells complete')


if __name__ == '__main__':
    main()
