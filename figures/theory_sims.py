"""Numerical checks of the main theoretical statements (data for the theory figure).
(a) linear assignment: entrywise Adam in the uniform gauge converges to a wrong vertex, the Fisher gauge does not;
(b) one-step entry changes of Riemannian Adam with projection transport versus the dual-chart update;
(c) sectional curvature versus the spectral gap (Gauss equation);
(d) alternating weighted centring converges at rate sigma_2^2."""
import json, os, sys
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from oddsadam import bkopt

torch.set_default_dtype(torch.float64)
rng = np.random.default_rng(0)
B1 = 0.0        # beta1 of OddsAdam, as in the experiments; the other adaptive methods keep beta1 = 0.9
B2 = 0.999
out = {}

# (a) linear assignment with deterministic costs -------------------------------------------------------------
n, K, iters, every = 12, 20, 1000, 10
costs = [torch.tensor(rng.random((n, n))) for _ in range(K)]
opt_vals = []
for C in costs:
    r, c = linear_sum_assignment(C.numpy()); opt_vals.append(C[r, c].sum().item())
curves = {}
for name, meth, kw in [('ours', 'ours', dict(gauge='fisher', beta1=B1)), ('ours_uniform', 'ours', dict(gauge='double', beta1=B1)),
                       ('logit_adam', 'logit_adam', {}), ('md', 'md', {})]:
    gaps = np.zeros((K, iters // every))
    for k, C in enumerate(costs):
        lr = 0.05 if meth != 'md' else 0.05 / C.abs().mean().item()
        o = bkopt.make(meth, torch.ones(n), torch.ones(n), lr=lr, sink_iters=60, sink_tol=1e-10, **kw)
        for t in range(iters):
            o.step(C)
            if (t + 1) % every == 0:
                X = o.X().numpy(); rr, cc = linear_sum_assignment(-X)
                gaps[k, (t + 1) // every - 1] = 100 * (C[rr, cc].sum().item() - opt_vals[k]) / opt_vals[k]
    curves[name] = dict(mean=gaps.mean(0).tolist(), final_opt=int((gaps[:, -1] < 1e-9).sum()))
out['assignment'] = dict(iters=list(range(every, iters + 1, every)), curves=curves, K=K, n=n)
print('assignment', {k: (round(v['mean'][-1], 2), v['final_opt']) for k, v in curves.items()}, flush=True)


# (b) largest entrywise log-change per step on a quadratic assignment instance -------------------------------
def qap_grad(A, B, X):
    return A @ X @ B.t() + A.t() @ X @ B


nq = 30
A = rng.integers(0, 100, (nq, nq)); A = np.triu(A, 1); A = A + A.T
Bm = rng.integers(0, 100, (nq, nq)); Bm = np.triu(Bm, 1); Bm = Bm + Bm.T
A, Bm = torch.tensor(A, dtype=torch.float64), torch.tensor(Bm, dtype=torch.float64)
steps = {}
for name, meth, lr in [('ours', 'ours', 0.01), ('radam', 'radam', 0.01), ('radam_small', 'radam', 0.001)]:
    kw = dict(beta1=B1) if meth == 'ours' else {}
    o = bkopt.make(meth, torch.ones(nq), torch.ones(nq), lr=lr, sink_iters=200, sink_tol=1e-11, **kw)
    ch = []
    for t in range(150):
        X0 = o.X().clone()
        o.step(qap_grad(A, Bm, X0))
        X1 = o.X()
        if not torch.isfinite(X1).all() or (X1 <= 0).any():
            ch.append(float('inf')); break
        ch.append(float((X1.log() - X0.log()).abs().max()))
    steps[name] = ch
out['steps'] = dict(lr=dict(ours=0.01, radam=0.01, radam_small=0.001), curves=steps,
                    beta1=B1, kappa=(1 - B1) / np.sqrt((1 - B2) * (1 - B1 ** 2 / B2)))
print('steps', {k: (len(v), max(v)) for k, v in steps.items()}, flush=True)


# (c) sectional curvature versus the spectral gap ---------------------------------------------------------------
def sinklog(L, la, lb, tol=1e-14):
    f = np.zeros(L.shape[0]); g = np.zeros(L.shape[1])
    for it in range(200000):
        f = la - logsumexp(L + g[None, :], axis=1); g = lb - logsumexp(L + f[:, None], axis=0)
        if it % 10 == 0 and np.abs(logsumexp(L + f[:, None] + g[None, :], axis=1) - la).max() < tol:
            break
    return np.exp(L + f[:, None] + g[None, :])


def tangent_basis(m, n):
    P = np.eye(m) - 1.0 / m; Q = np.eye(n) - 1.0 / n
    Bs = np.array([(P @ np.outer(np.eye(m)[i], np.eye(n)[j]) @ Q).ravel() for i in range(m) for j in range(n)])
    _, S, Vt = np.linalg.svd(Bs)
    return Vt[:int((S > 1e-9).sum())].reshape(-1, m, n)


def sec_curv(X, a, b, U, V):
    Uy, Vy = U / np.sqrt(X), V / np.sqrt(X)
    L = np.block([[np.diag(a), X], [X.T, np.diag(b)]]); Lp = np.linalg.pinv(L)
    s = lambda P: np.concatenate([P.sum(1), P.sum(0)])
    num = 0.25 * (s(Uy * Uy) @ Lp @ s(Vy * Vy) - s(Uy * Vy) @ Lp @ s(Uy * Vy))
    den = (Uy * Uy).sum() * (Vy * Vy).sum() - ((Uy * Vy).sum()) ** 2
    return num / den


pts = []
for m_, n_ in [(3, 3), (4, 4), (5, 5), (4, 6)]:
    a_ = np.ones(m_) * n_ / m_; b_ = np.ones(n_)
    Tb = tangent_basis(m_, n_)
    for temp in np.linspace(0, 12, 25):
        for rep in range(2):
            X = sinklog(temp * rng.standard_normal((m_, n_)), np.log(a_), np.log(b_))
            Kn = np.diag(a_ ** -0.5) @ X @ np.diag(b_ ** -0.5)
            gap = 1 - np.linalg.svd(Kn, compute_uv=False)[1]
            ks = []
            for _ in range(60):
                U = np.tensordot(rng.standard_normal(len(Tb)), Tb, 1)
                V = np.tensordot(rng.standard_normal(len(Tb)), Tb, 1)
                ks.append(sec_curv(X, a_, b_, U, V))
            pts.append(dict(shape=[m_, n_], gap=float(gap), kmin=float(min(ks)), kmax=float(max(ks)),
                            amin=float(min(a_.min(), b_.min()))))
out['curvature'] = pts
print('curvature points', len(pts), 'min K', min(p['kmin'] for p in pts), flush=True)

# (d) alternating weighted centring -------------------------------------------------------------------------------
cent = []
for temp in [0.7, 2.0, 4.0]:
    nn = 8; X = sinklog(temp * rng.standard_normal((nn, nn)), np.zeros(nn), np.zeros(nn))
    s2 = np.linalg.svd(X, compute_uv=False)[1]
    G = rng.standard_normal((nn, nn))
    Lm = np.block([[np.eye(nn), X], [X.T, np.eye(nn)]])
    rhs = np.concatenate([(X * G).sum(1), (X * G).sum(0)])
    sol = np.linalg.lstsq(Lm, rhs, rcond=None)[0]
    Pex = G - sol[:nn, None] - sol[None, nn:]
    beta = np.zeros(nn); errs = []
    for k in range(40):
        alpha = (X * (G - beta[None, :])).sum(1); beta = (X * (G - alpha[:, None])).sum(0)
        P = G - alpha[:, None] - beta[None, :]
        errs.append(float(np.sqrt((X * (P - Pex) ** 2).sum())))
    cent.append(dict(sigma2=float(s2), errs=errs))
out['centring'] = cent
print('centring', [(round(c['sigma2'], 3), c['errs'][-1]) for c in cent], flush=True)
os.makedirs(os.path.join(HERE, 'data'), exist_ok=True)
json.dump(out, open(os.path.join(HERE, 'data', 'theory_sims.json'), 'w'))
print('saved')
