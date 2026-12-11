"""ROAM (Reduced-cost Odds-ratio Adaptive Moments): adaptive optimization of couplings in odds-ratio coordinates.

A coupling X in U(a, b) = {X > 0 : X 1 = a, X^T 1 = b} is a two-way contingency table with fixed margins a and b
(a doubly stochastic matrix for a = b = 1). ROAM keeps X in Sinkhorn coordinates Theta, the interaction terms
of the log-linear model of the table (log odds ratios), and takes one step per Euclidean gradient G:

    (i)   reduced gradient   G_hat = G - alpha (+) beta, the Fisher gauge: a weighted least-squares fit of row and
                             column effects with cell weights X_ij (three warm-started centring sweeps);
    (ii)  adaptive moments   m, v of G_hat, kept in the flat chart (no transport), u = m_hat / (sqrt(v_hat) + eps);
    (iii) dual step          Theta <- C(Theta - lr * u), X = S(exp Theta), where C removes row and column means and S
                             is Sinkhorn scaling, i.e. iterative proportional fitting (ten warm-started log-domain
                             sweeps).

    from roam import ROAM
    opt = ROAM(a, b, lr=0.1)      # a, b: positive margins with equal sums (torch tensors); starts at a b^T / s
    X = opt.X()                       # current point of U(a, b)
    opt.step(G)                       # G: any Euclidean gradient of the loss at X

The module bkopt holds every optimizer of the paper's experiments; make(name, a, b, **kw) builds one by its registry
name: 'ours_nomom' (the configuration of ROAM used in the experiments), 'proj_adam', 'radam', 'md', 'mdm',
'logit_adam_k20', 'gumbel_sinkhorn', 'logit_adam', and the ablation variants listed in METHODS.
"""
from .bkopt import (ERAdam, GumbelSinkhorn, LogitAdam, LogitAdamUnrolled, LogitSGD, MD, MDM, METHODS, Ours, OursFact,
                    ProjAdam, RAdamFisher, RGAdam, dcenter, dykstra_project, fisher_center_alt, fisher_grad,
                    fisher_potentials, fisher_project, make, sinkhorn_log)

__version__ = '0.1.0'


class ROAM(Ours):
    """ROAM on U(a, b) with the defaults of the paper's method.

    beta1 = 0 (every direction is formed in the Fisher gauge of the current iterate), beta2 = 0.999, eps = 1e-8,
    three warm-started alternating centring sweeps with the iterate's own margins (sweeps=3), and ten warm-started
    log-domain Sinkhorn sweeps per step (sink_iters=10, stopping early once the row margins are met to sink_tol=1e-9).
    With these defaults it performs exactly the updates of the registry entry bkopt.make('ours_nomom', a, b, lr=lr,
    sink_iters=10, sink_tol=1e-9) that the experiments run. Every other keyword argument of bkopt.Ours (for example
    beta1, gauge, sweeps, X0) can be overridden.

    Interface: X() returns the current point of U(a, b); step(G) takes the Euclidean gradient G = df/dX at X().
    """

    def __init__(self, a, b, lr=1e-2, beta1=0.0, beta2=0.999, eps=1e-8, sweeps=3, sink_iters=10, sink_tol=1e-9, **kw):
        super().__init__(a, b, lr=lr, beta1=beta1, beta2=beta2, eps=eps, sweeps=sweeps, sink_iters=sink_iters,
                         sink_tol=sink_tol, **kw)


__all__ = ['ROAM', 'Ours', 'OursFact', 'ERAdam', 'RGAdam', 'MD', 'MDM', 'LogitAdam', 'LogitSGD',
           'LogitAdamUnrolled', 'GumbelSinkhorn', 'RAdamFisher', 'ProjAdam', 'METHODS', 'make', 'sinkhorn_log',
           'dcenter', 'fisher_potentials', 'fisher_project', 'fisher_grad', 'fisher_center_alt', 'dykstra_project']
