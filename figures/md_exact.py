"""Exact mirror-descent trajectories for the linear assignment problems of vertex_sims.py. On a linear cost, mirror
descent from the barycentre stays on the dual ray X(lam) = S(exp(-lam Cen(C))) with lam = eta * c * t. After relabelling
the columns so that the optimal permutation is the identity, the row equations give the diagonal of X in closed form,
and the column equations are solved in logarithmic form, which stays well conditioned arbitrarily close to the vertex.
Adds 'md_exact@c' curves (mass of X off the optimal permutation) and the largest log-residual to data/vertex_sims.json."""
import json, os
import numpy as np
from scipy.optimize import linear_sum_assignment, root
from scipy.special import logsumexp
HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, 'data', 'vertex_sims.json')
D = json.load(open(P))
n, K, T = D['n'], D['K'], D['T']
rs = np.random.RandomState(7)
costs = [rs.rand(n, n) for _ in range(K)]          # the same costs as vertex_sims.py
eta = D['lr']['md']
OFF = ~np.eye(n, dtype=bool)


def solve(A, g0):
    Am = np.where(OFF, A, -np.inf)

    def parts(gv):
        g = np.append(gv, 0.0)
        logo = logsumexp(Am + g[None, :], axis=1) - g          # log of the off-diagonal row mass relative to X_ii
        delta = -np.logaddexp(0.0, logo)                        # log X_ii
        login = g + logsumexp(Am.T + (delta - g)[None, :], axis=1)
        return g, logo, delta, login

    def res(gv):
        g, logo, delta, login = parts(gv)
        return (login - logo + np.logaddexp(0.0, logo))[:-1]

    sol = root(res, g0[:-1], method='hybr', options={'xtol': 1e-14, 'maxfev': 20000})
    g, logo, delta, _ = parts(sol.x)
    return float(np.exp(logsumexp(logo + delta))), g, float(np.abs(res(sol.x)).max())


worst = 0.0
for c in D['scales']:
    curves = []
    for C in costs:
        _, col = linear_sum_assignment(C)
        Cp = C[:, col]
        Cc = Cp - Cp.mean(1, keepdims=True) - Cp.mean(0, keepdims=True) + Cp.mean()
        g = np.zeros(n); mass = []; lam_prev = 0.0
        for t in range(1, T + 1):
            lam = eta * c * t
            for parts in (1, 4, 16, 64, 256):              # continuation in lam when a direct warm start fails
                gs = g.copy()
                for k in range(1, parts + 1):
                    L = -(lam_prev + (lam - lam_prev) * k / parts) * Cc
                    m_, gs, r = solve(L - np.diag(L)[:, None], gs)
                if r < 1e-9:
                    break
            g, lam_prev = gs, lam
            worst = max(worst, r)
            mass.append(max(m_, 1e-16))
        curves.append(mass)
    D['mass'][f'md_exact@{c}'] = np.exp(np.mean(np.log(np.array(curves)), 0)).tolist()
    D['md_exact_max_log_residual'] = worst
    json.dump(D, open(P, 'w'))
    print('md exact', c, D['mass'][f'md_exact@{c}'][-1], 'max log-residual', worst, flush=True)
