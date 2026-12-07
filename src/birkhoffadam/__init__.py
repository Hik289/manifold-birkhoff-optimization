"""BirkhoffAdam: Adam on the Fisher-gauge reduced gradient in the Sinkhorn chart of the transport polytope.

    from birkhoffadam import BirkhoffAdam
    opt = BirkhoffAdam(a, b, lr=0.1)      # a, b: positive marginals with equal sums (torch tensors)
    X = opt.X()                           # current point of the transport manifold U(a, b)
    opt.step(G)                           # G: any Euclidean gradient of the loss at X

The module bkopt also contains the baselines (mirror descent with and without momentum, Adam on Sinkhorn logits with
the implicit or the unrolled gradient, Riemannian Adam, projected Adam) and the factory make(name, a, b, ...).
"""
from .bkopt import (Ours, OursFact, ERAdam, RGAdam, MD, MDM, LogitAdam, LogitSGD, LogitAdamUnrolled, RAdamFisher,
                    ProjAdam, METHODS, make, sinkhorn_log, dcenter, fisher_potentials, fisher_project, fisher_grad,
                    fisher_center_alt, dykstra_project)

BirkhoffAdam = Ours
__version__ = '0.1.0'

__all__ = ['BirkhoffAdam', 'Ours', 'OursFact', 'ERAdam', 'RGAdam', 'MD', 'MDM', 'LogitAdam', 'LogitSGD',
           'LogitAdamUnrolled', 'RAdamFisher', 'ProjAdam', 'METHODS', 'make', 'sinkhorn_log', 'dcenter',
           'fisher_potentials', 'fisher_project', 'fisher_grad', 'fisher_center_alt', 'dykstra_project']
