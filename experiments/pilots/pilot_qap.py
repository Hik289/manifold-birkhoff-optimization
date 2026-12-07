"""Pilot: relaxed QAP / graph matching over doubly stochastic matrices. Compare optimizers (2000 iterations)."""
import sys, time, json, math
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
from birkhoffadam import bkopt

torch.set_default_dtype(torch.float64)


def qap_obj(A, B, X):
    return float((A * (X @ B @ X.t())).sum())


def qap_grad(A, B, X):
    return A @ X @ B.t() + A.t() @ X @ B


def round_perm(X):
    r, c = linear_sum_assignment(-X.numpy())
    P = torch.zeros_like(X)
    P[r, c] = 1.0
    return P


def make_instance(kind, n, rng):
    if kind == 'tai':  # uniform random flows and distances
        A = rng.integers(0, 100, (n, n)); A = np.triu(A, 1); A = A + A.T
        B = rng.integers(0, 100, (n, n)); B = np.triu(B, 1); B = B + B.T
    elif kind == 'grid':  # Manhattan distances on a grid, sparse random flows
        s = int(math.ceil(math.sqrt(n)))
        pts = np.array([(i // s, i % s) for i in range(n)])
        B = np.abs(pts[:, None, :] - pts[None, :, :]).sum(-1)
        A = rng.integers(0, 10, (n, n)) * (rng.random((n, n)) < 0.3); A = np.triu(A, 1); A = A + A.T
    elif kind.startswith('gm'):  # graph matching with edge noise: minimize -<A, X B X^T>
        p = 0.15; noise = float(kind[2:]) / 100
        A0 = (rng.random((n, n)) < p).astype(float); A0 = np.triu(A0, 1); A0 = A0 + A0.T
        perm = rng.permutation(n)
        Bm = A0[np.ix_(perm, perm)]
        flip = (rng.random((n, n)) < noise); flip = np.triu(flip, 1); flip = flip | flip.T
        Bm = np.where(flip, 1 - Bm, Bm); np.fill_diagonal(Bm, 0)
        A, B = -A0, Bm
        return torch.tensor(A, dtype=torch.float64), torch.tensor(B, dtype=torch.float64), perm
    return torch.tensor(A, dtype=torch.float64), torch.tensor(B, dtype=torch.float64), None


def faq(A, B, iters=2000):
    n = A.shape[0]
    X = torch.full((n, n), 1.0 / n)
    traj = []
    for it in range(iters):
        G = qap_grad(A, B, X)
        r, c = linear_sum_assignment(G.numpy())
        Q = torch.zeros_like(X); Q[r, c] = 1.0
        D = Q - X
        # exact line search for quadratic f(X + t D) on [0,1]
        aq = float((A * (D @ B @ D.t())).sum())
        bq = float((G * D).sum())
        if aq > 0:
            t = min(1.0, max(0.0, -bq / (2 * aq)))
        else:
            t = 1.0 if aq + bq < 0 else 0.0
        if t == 0.0:
            break
        X = X + t * D
    P = round_perm(X)
    return qap_obj(A, B, P), it + 1


def run(method, A, B, lr, iters=2000, every=50, **kw):
    n = A.shape[0]
    a = torch.ones(n); b = torch.ones(n)
    opt = bkopt.make(method, a, b, lr=lr, sink_iters=50, sink_tol=1e-9, **kw)
    best = float('inf'); last = None; traj = []
    for it in range(iters):
        X = opt.X()
        G = qap_grad(A, B, X)
        if not torch.isfinite(G).all():
            return dict(final=float('nan'), best=float('nan'), traj=traj, diverged=True)
        opt.step(G)
        if (it + 1) % every == 0 or it == iters - 1:
            X = opt.X()
            P = round_perm(X)
            val = qap_obj(A, B, P)
            best = min(best, val); last = val
            traj.append((it + 1, qap_obj(A, B, X), val, float(X.max(1).values.mean())))
    return dict(final=last, best=best, traj=traj)


if __name__ == '__main__':
    kind = sys.argv[1] if len(sys.argv) > 1 else 'tai'
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    rng = np.random.default_rng(0)
    A, B, perm = make_instance(kind, n, rng)
    t0 = time.time(); fv, fit = faq(A, B); print(f'FAQ: {fv:.1f} ({fit} it, {time.time()-t0:.1f}s)', flush=True)
    grids = {
        'ours': [3e-3, 1e-2, 3e-2, 1e-1],
        'md': None, 'mdm': None,
        'logit_adam': [3e-3, 1e-2, 3e-2, 1e-1],
        'radam': [3e-3, 1e-2, 3e-2, 1e-1],
        'proj_adam': None,
    }
    gscale = float(qap_grad(A, B, torch.full((n, n), 1.0 / n)).abs().mean())
    grids['md'] = [c / gscale for c in [0.01, 0.03, 0.1, 0.3, 1.0]]
    grids['mdm'] = grids['md']
    grids['proj_adam'] = [c / n for c in [0.003, 0.01, 0.03, 0.1]]
    res = {}
    for meth, grid in grids.items():
        for lr in grid:
            t0 = time.time()
            r = run(meth, A, B, lr)
            print(f'{meth:11s} lr={lr:.2e} final={r["final"]:.1f} best={r["best"]:.1f} '
                  f'sharp={r["traj"][-1][3] if r["traj"] else float("nan"):.3f} ({time.time()-t0:.1f}s)', flush=True)
            res[(meth, lr)] = r
    print('summary (best final per method):')
    for meth in grids:
        v = min(res[(meth, lr)]['final'] for lr in grids[meth] if res[(meth, lr)]['final'] == res[(meth, lr)]['final'])
        print(f'  {meth:11s} {v:.1f}   rel to FAQ {100*(v-fv)/abs(fv):+.2f}%')
