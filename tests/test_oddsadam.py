"""Checks of the optimizer on small problems (CPU, a few seconds): the defaults of OddsAdam and its agreement with the
configuration of the experiments, feasibility of the iterates, the Fisher gauge, the convergence rate of alternating
weighted centring, the odds-ratio form of a dual step, the failure of the uniform gauge on the 3x3 assignment costs
of the paper, and small linear assignment problems."""
import os
import sys
import unittest

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from oddsadam import OddsAdam, bkopt  # noqa: E402

torch.set_default_dtype(torch.float64)


def marginals(m, n, g):
    a = torch.rand(m, generator=g) + 0.5
    b = torch.rand(n, generator=g) + 0.5
    return a, b / b.sum() * a.sum()


def random_point(a, b, g, scale=2.0):
    theta = bkopt.dcenter(scale * torch.randn(a.numel(), b.numel(), generator=g))
    logX, _, _ = bkopt.sinkhorn_log(theta, a.log(), b.log(), iters=5000, tol=1e-14)
    return logX.exp()


class TestOddsAdam(unittest.TestCase):
    def test_defaults_are_those_of_the_paper(self):
        one = torch.ones(4)
        opt = OddsAdam(one, one)
        self.assertIsInstance(opt, bkopt.Ours)
        self.assertEqual((opt.beta1, opt.beta2, opt.eps), (0.0, 0.999, 1e-8))
        self.assertEqual((opt.sweeps, opt.sink_iters, opt.sink_tol), (3, 10, 1e-9))
        self.assertEqual((opt.gauge, opt.own, opt.mom), ('fisher', True, 'plain'))
        self.assertTrue(torch.allclose(opt.X(), torch.full((4, 4), 0.25)))     # starts at the barycentre

    def test_same_updates_as_the_configuration_of_the_experiments(self):
        # the runner builds the method of the paper as make('ours_nomom', a, b, lr, sink_iters=10, sink_tol=1e-9,
        # beta2=0.999); OddsAdam with its defaults must take exactly the same steps
        g = torch.Generator().manual_seed(4)
        a, b = marginals(6, 8, g)
        ours = OddsAdam(a, b, lr=0.3)
        ref = bkopt.make('ours_nomom', a, b, lr=0.3, sink_iters=10, sink_tol=1e-9, beta2=0.999)
        for _ in range(25):
            G = torch.randn(6, 8, generator=g)
            ours.step(G)
            ref.step(G)
        self.assertTrue(torch.equal(ours.X(), ref.X()))
        self.assertTrue(torch.equal(ours.theta, ref.theta))

    def test_iterates_stay_on_the_manifold(self):
        g = torch.Generator().manual_seed(0)
        a, b = marginals(5, 7, g)
        opt = OddsAdam(a, b, lr=0.1, sink_iters=500, sink_tol=1e-13)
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

    def test_dual_step_moves_log_odds_ratios_linearly(self):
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
            opt = OddsAdam(one, one, lr=0.05, gauge=gauge, sink_iters=200, sink_tol=1e-13)
            for _ in range(3000):
                opt.step(torch.tensor(C))
            _, col = linear_sum_assignment(-opt.X().numpy())
            costs[gauge] = C[np.arange(3), col].sum()
        self.assertEqual(costs['double'], M + 2)    # the permutation (3, 2, 1)
        self.assertEqual(costs['fisher'], 4.0)      # the optimal permutation (3, 1, 2)

    def test_small_assignment_problems(self):
        g = torch.Generator().manual_seed(5)
        n = 20
        for _ in range(3):
            C = torch.rand(n, n, generator=g)
            opt = OddsAdam(torch.ones(n), torch.ones(n), lr=0.1)
            for _ in range(500):
                X = opt.X().clone().requires_grad_(True)
                (C * X).sum().backward()
                opt.step(X.grad)
            r, c = linear_sum_assignment(-opt.X().numpy())
            ro, co = linear_sum_assignment(C.numpy())
            self.assertAlmostEqual(float(C[r, c].sum()), float(C[ro, co].sum()), places=9)


if __name__ == '__main__':
    unittest.main()
