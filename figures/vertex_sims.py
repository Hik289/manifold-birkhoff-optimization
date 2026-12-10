"""Linear assignment problems: off-support mass (sum of the entries of X_t off the optimal permutation) of the iterates of OddsAdam, Adam on Sinkhorn
logits (exact implicit gradient) and mirror descent, for cost matrices multiplied by c in {0.1, 1, 10}; and the
limit of the uniform-gauge variant on the 3x3 family C_M of Appendix F. Writes data/vertex_sims.json."""
import json, os, sys
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from oddsadam import bkopt
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
n, K, T = 12, 10, 1500
SCALES = [0.1, 1.0, 10.0]
LR = {'ours': 0.05, 'logit_adam': 0.05, 'logit_adam_b0': 0.05, 'md': 1.0}
# OddsAdam with beta1 = 0 as in the experiments; Adam on Sinkhorn logits with its usual beta1 = 0.9 and with beta1 = 0
KW = {'ours': ('ours', dict(beta1=0.0)), 'logit_adam': ('logit_adam', {}), 'logit_adam_b0': ('logit_adam', dict(beta1=0.0)),
      'md': ('md', {})}
rs = np.random.RandomState(7)
costs = [rs.rand(n, n) for _ in range(K)]
out = {'n': n, 'K': K, 'T': T, 'scales': SCALES, 'lr': LR, 'mass': {}}
a = torch.ones(n); b = torch.ones(n)
for c in SCALES:
    for m in LR:
        curves = []; merr = []
        for C in costs:
            r, col = linear_sum_assignment(C)
            Pst = torch.zeros(n, n); Pst[r, col] = 1.0
            Ct = torch.tensor(c * C)
            o = bkopt.make(KW[m][0], a, b, lr=LR[m], sink_iters=300, sink_tol=1e-13, **KW[m][1])
            mass = []
            for t in range(T):
                o.step(Ct)
                mass.append(max(float(((1 - Pst) * o.X()).sum()), 1e-16))
            curves.append(mass)
            X = o.X(); merr.append(float((X.sum(1) - 1).abs().sum() + (X.sum(0) - 1).abs().sum()))
        out['mass'][f'{m}@{c}'] = np.exp(np.mean(np.log(np.array(curves)), 0)).tolist()
        out.setdefault('marginal_error', {})[f'{m}@{c}'] = max(merr)
        print(m, c, out['mass'][f'{m}@{c}'][-1], 'max marginal error', max(merr), flush=True)
# uniform-gauge limit on the 3x3 family: the linear program with cost nu_eps(Cen(C_M))
fam = []
for M in [3, 5, 10, 20, 50, 100]:
    C = np.array([[2 * M, 3, 1], [1, 1, 2 * M], [M, 2, M]], float)
    Cc = C - C.mean(1, keepdims=True) - C.mean(0, keepdims=True) + C.mean()
    D = Cc / (np.abs(Cc) + 1e-8)
    _, ct = linear_sum_assignment(D); _, co = linear_sum_assignment(C)
    fam.append(dict(M=M, uniform=float(C[np.arange(3), ct].sum()), optimal=float(C[np.arange(3), co].sum())))
out['family'] = fam
json.dump(out, open(os.path.join(HERE, 'data', 'vertex_sims.json'), 'w'))
print(fam)
