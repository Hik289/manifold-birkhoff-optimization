"""Rates of Theorem 4.9 on the linear assignment problems of vertex_sims.py (ten 12x12 costs drawn uniformly from
[0, 1], multiplied by c). Mirror descent from the barycentre moves on the dual ray X(lam) = S(exp(-lam Cen(C))),
lam = eta c t; we evaluate the ray exactly (as in md_exact.py) and compare the decay rate of the mass off the optimal
permutation, -d log M / d lam on lam in [2500, 3000], with the cycle gap delta* (minimum mean cycle of the exchange
graph, Karp's algorithm). OddsAdam with beta1 = beta2 = 0 takes sign steps in the Fisher gauge; we record the ratio
M_{t+1}/M_t while 1e-11 < M_t < 1e-3, to be compared with exp(-2 eta). Writes data/vertex_rates.json."""
import json, os, sys
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment, root
from scipy.special import logsumexp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from oddsadam import bkopt
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
n, K = 12, 10
rs = np.random.RandomState(7)
costs = [rs.rand(n, n) for _ in range(K)]          # the same costs as vertex_sims.py
OFF = ~np.eye(n, dtype=bool)


def min_mean_cycle(W):
    """Karp's minimum mean cycle on the complete digraph without self-loops; W[i, j] is the weight of i -> j."""
    N = W.shape[0]
    Wm = np.where(OFF, W, np.inf)
    D = np.full((N + 1, N), np.inf); D[0] = 0.0
    for k in range(1, N + 1):
        D[k] = np.min(D[k - 1][:, None] + Wm, axis=0)
    return min(max((D[N, v] - D[k, v]) / (N - k) for k in range(N) if np.isfinite(D[k, v]))
               for v in range(N) if np.isfinite(D[N, v]))


def solve(A, g0):
    """Log-domain balance of exp(A) with unit marginals when the optimal permutation is the identity (md_exact.py)."""
    Am = np.where(OFF, A, -np.inf)

    def parts(gv):
        g = np.append(gv, 0.0)
        logo = logsumexp(Am + g[None, :], axis=1) - g
        delta = -np.logaddexp(0.0, logo)
        login = g + logsumexp(Am.T + (delta - g)[None, :], axis=1)
        return g, logo, delta, login

    def res(gv):
        g, logo, delta, login = parts(gv)
        return (login - logo + np.logaddexp(0.0, logo))[:-1]

    sol = root(res, g0[:-1], method='hybr', options={'xtol': 1e-14, 'maxfev': 20000})
    g, logo, delta, _ = parts(sol.x)
    return float(logsumexp(logo + delta)), g, float(np.abs(res(sol.x)).max())


md = []
for C in costs:
    _, col = linear_sum_assignment(C)
    Cp = C[:, col]
    dstar = min_mean_cycle(Cp - np.diag(Cp)[:, None])
    Cc = Cp - Cp.mean(1, keepdims=True) - Cp.mean(0, keepdims=True) + Cp.mean()
    g = np.zeros(n); lam_prev = 0.0; logm = {}
    for lam in np.arange(10.0, 3001.0, 10.0):
        for parts in (1, 4, 16, 64, 256):
            gs = g.copy()
            for k in range(1, parts + 1):
                L = -(lam_prev + (lam - lam_prev) * k / parts) * Cc
                lm, gs, r = solve(L - np.diag(L)[:, None], gs)
            if r < 1e-9:
                break
        g, lam_prev = gs, lam; logm[lam] = lm
    rate = -(logm[3000.0] - logm[2500.0]) / 500.0
    md.append(dict(dstar=dstar, rate=rate, ratio=rate / dstar))
    print(f'delta* {dstar:.5f}  rate {rate:.5f}  ratio {rate / dstar:.4f}', flush=True)

eta = 0.05
sign = {}
a = torch.ones(n); b = torch.ones(n)
for c in [0.1, 1.0, 10.0]:
    ratios = []
    for C in costs:
        r_, col = linear_sum_assignment(C); P = torch.zeros(n, n); P[r_, col] = 1.0
        o = bkopt.make('ours', a, b, lr=eta, sink_iters=300, sink_tol=1e-13, beta1=0.0, beta2=0.0, eps=1e-30)
        Ct = torch.tensor(c * C); M = []
        for t in range(400):
            o.step(Ct); M.append(float(((1 - P) * o.X()).sum()))
        M = np.array(M); idx = np.where((M < 1e-3) & (M > 1e-11))[0]
        ratios += np.exp(np.diff(np.log(M[idx]))).tolist()
    sign[str(c)] = dict(min=min(ratios), max=max(ratios))
    print(f'c={c}: M_(t+1)/M_t in [{min(ratios):.5f}, {max(ratios):.5f}], exp(-2 eta) = {np.exp(-2 * eta):.5f}', flush=True)
json.dump(dict(md=md, sign=sign, eta_sign=eta), open(os.path.join(HERE, 'data', 'vertex_rates.json'), 'w'), indent=1)
