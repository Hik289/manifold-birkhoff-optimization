"""Checks of the optimizer on small problems (CPU, a few seconds): feasibility of the iterates, the Fisher gauge,
the convergence rate of alternating weighted centring, the cross-ratio form of a dual step, and the failure of the
uniform gauge on the 3x3 assignment family of the paper."""
import os
import sys
import unittest

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from birkhoffadam import BirkhoffAdam, bkopt  # noqa: E402

torch.set_default_dtype(torch.float64)


def marginals(m, n, g):
    a = torch.rand(m, generator=g) + 0.5
    b = torch.rand(n, generator=g) + 0.5
    return a, b / b.sum() * a.sum()


def random_point(a, b, g, scale=2.0):
    theta = bkopt.dcenter(scale * torch.randn(a.numel(), b.numel(), generator=g))
    logX, _, _ = bkopt.sinkhorn_log(theta, a.log(), b.log(), iters=5000, tol=1e-14)
    return logX.exp()


class TestBirkhoffAdam(unittest.TestCase):
    def test_iterates_stay_on_the_manifold(self):
        g = torch.Generator().manual_seed(0)
        a, b = marginals(5, 7, g)
        opt = BirkhoffAdam(a, b, lr=0.1, sink_iters=500, sink_tol=1e-13)
        for _ in range(50):
            opt.step(torch.randn(5, 7, generator=g))
        X = opt.X()
        self.assertTrue(bool((X > 0).all()))
        self.assertLess(float((X.sum(1) - a).abs().max()), 1e-8)
        self.assertLess(float((X.sum(0) - b).abs().max()), 1e-8)

    def test_fisher_gauge_is_balanced_and_gauge_invariant(self):
        g = torch.Generator().manual_seed(1)
        a, b = marginals(4, 6, g)
        X = random_point(a, b, g)
        G = torch.randn(4, 6, generator=g)
        Gh = bkopt.fisher_grad(X, a, b, G) / X
        self.assertLess(float((X * Gh).sum(1).abs().max()), 1e-10)
        self.assertLess(float((X * Gh).sum(0).abs().max()), 1e-10)
        shift = torch.randn(4, 1, generator=g) + torch.randn(1, 6, generator=g)
        Gh2 = bkopt.fisher_grad(X, a, b, G + shift) / X
        self.assertLess(float((Gh - Gh2).abs().max()), 1e-9)

    def test_alternating_centring_rate(self):
        g = torch.Generator().manual_seed(2)
        a, b = marginals(6, 6, g)
        X = random_point(a, b, g)
        G = torch.randn(6, 6, generator=g)
        Gh = bkopt.fisher_grad(X, a, b, G) / X
        gamma = G - Gh                                   # alpha* (+) beta*
        beta_star = gamma[0] - gamma[0, 0]
        e0 = -beta_star
        e0 = e0 - (b @ e0) / b.sum()                     # remove the gauge direction
        K = X / a.sqrt()[:, None] / b.sqrt()[None, :]
        s2 = float(torch.linalg.svdvals(K)[1])
        init = float((b * e0 * e0).sum().sqrt())
        for k in range(1, 6):
            Z, _, _ = bkopt.fisher_center_alt(X, a, b, G, sweeps=k)
            err = float((X * (Z - Gh) ** 2).sum().sqrt())
            self.assertLessEqual(err, s2 ** (2 * k - 1) * init * (1 + 1e-8) + 1e-12)

    def test_dual_step_moves_cross_ratios_linearly(self):
        g = torch.Generator().manual_seed(3)
        a, b = marginals(5, 5, g)
        X = random_point(a, b, g)
        u = torch.randn(5, 5, generator=g)
        eta = 0.3
        logXp, _, _ = bkopt.sinkhorn_log(bkopt.dcenter(X.log() - eta * u), a.log(), b.log(), iters=5000, tol=1e-14)
        d = logXp - X.log()
        for (i, k, j, l) in [(0, 1, 0, 1), (1, 3, 2, 4), (0, 4, 3, 1)]:
            lhs = d[i, j] + d[k, l] - d[i, l] - d[k, j]
            rhs = -eta * (u[i, j] + u[k, l] - u[i, l] - u[k, j])
            self.assertLess(abs(float(lhs - rhs)), 1e-8)

    def test_uniform_gauge_fails_where_the_fisher_gauge_succeeds(self):
        M = 20.0
        C = np.array([[2 * M, 3, 1], [1, 1, 2 * M], [M, 2, M]])
        one = torch.ones(3)
        costs = {}
        for gauge in ['double', 'fisher']:
            opt = bkopt.Ours(one, one, lr=0.05, gauge=gauge, sink_iters=200, sink_tol=1e-13)
            for _ in range(3000):
                opt.step(torch.tensor(C))
            _, col = linear_sum_assignment(-opt.X().numpy())
            costs[gauge] = C[np.arange(3), col].sum()
        self.assertEqual(costs['double'], M + 2)    # the permutation (3, 2, 1)
        self.assertEqual(costs['fisher'], 4.0)      # the optimal permutation (3, 1, 2)


if __name__ == '__main__':
    unittest.main()
