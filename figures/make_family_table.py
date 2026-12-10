"""Appendix table: the 3x3 family C_M of Appendix F. Adam in the uniform gauge and in the Fisher gauge (OddsAdam)
from the barycentre, 3000 steps, step 0.05; cost of the rounded final iterate against the optimal cost."""
import os, sys
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from oddsadam import bkopt
torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
a = torch.ones(3); b = torch.ones(3)
rows = []
for M in [3, 5, 10, 20, 50, 100]:
    C = np.array([[2 * M, 3, 1], [1, 1, 2 * M], [M, 2, M]], float)
    _, co = linear_sum_assignment(C); opt = C[np.arange(3), co].sum()
    res = {}
    for m in ['ours_uniform', 'ours']:
        o = bkopt.make(m, a, b, lr=0.05, sink_iters=200, sink_tol=1e-13)
        for t in range(3000):
            o.step(torch.tensor(C))
        _, c = linear_sum_assignment(-o.X().numpy())
        res[m] = C[np.arange(3), c].sum()
    rows.append((M, opt, res['ours_uniform'], res['ours']))
    print(M, opt, res, flush=True)
L = [r'\begin{table}[H]', r'\centering',
     r'\caption{The cost $C_M$ of \Cref{prop:e-uniform-example}. Columns: the parameter $M$, the optimal cost, and the cost '
     r'of the rounded iterate after 3000 steps of Adam in the uniform gauge and in the Fisher gauge (\our{}), both from '
     r'the barycentre with step size $0.05$, with the ratio to the optimal cost in parentheses.}',
     r'\label{tab:family}', r'\small', r'\colortables', r'\renewcommand{\arraystretch}{1.15}',
     r'\begin{tabular}{rrr>{\columncolor{oursbg}}r}', r'\toprule',
     r'\rowcolor{headbg} $M$ & Optimal cost & Uniform gauge & \our{} (ours)\\', r'\midrule']
for M, opt, uni, ours in rows:
    L.append(f'{M} & {opt:g} & {uni:g} ({uni / opt:.2f}) & {ours:g} ({ours / opt:.2f})' + r'\\')
L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open(os.path.join(HERE, 'output', 'tab_family.tex'), 'w').write('\n'.join(L) + '\n')
