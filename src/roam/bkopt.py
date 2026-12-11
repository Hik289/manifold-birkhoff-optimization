"""Optimizers on the transport polytope  Pi(a,b) = {X > 0 : X 1 = a, X^T 1 = b}.

Every optimizer keeps its own parametrization of X and exposes
    X = opt.X()            current point (m x n tensor, entries > 0, marginals a, b)
    opt.step(G)            one update given the Euclidean gradient G = df/dX at opt.X()

Methods
    'ours'        Adam in the dual (exponential) chart: double-centred natural gradient, per-entry second
                  moment, momentum without transport, exact dual-geodesic step X+ = S(X * exp(-lr * D)).
    'md'          mirror descent = Riemannian gradient descent with the Sinkhorn retraction.
    'mdm'         mirror descent with momentum in the dual chart (no second moment).
    'logit_adam'  Sinkhorn reparametrization X = S(exp W) with Adam on the logits W (exact implicit gradient).
    'logit_sgd'   the same with plain gradient descent on the logits.
    'radam'       Riemannian Adam with the Fisher metric, scalar second moment, projection transport.
    'proj_adam'   Euclidean Adam on X followed by the Euclidean projection onto the polytope (Dykstra).
    'fw'          Frank-Wolfe (linear minimization over permutations, for square uniform marginals).
"""
import math
import torch

# ----------------------------------------------------------------------------------------------------------
# Sinkhorn scaling in the log domain


def sinkhorn_log(theta, log_a, log_b, f=None, g=None, iters=200, tol=1e-10, check_every=5):
    """Return (logX, f, g) with logX = theta + f[:,None] + g[None,:] and X having row sums a, column sums b.
    f, g are warm starts (potentials). Stops when the row-marginal error in log scale is below tol."""
    m, n = theta.shape
    if f is None:
        f = torch.zeros(m, dtype=theta.dtype, device=theta.device)
    if g is None:
        g = torch.zeros(n, dtype=theta.dtype, device=theta.device)
    for it in range(iters):
        f = log_a - torch.logsumexp(theta + g[None, :], dim=1)
        g = log_b - torch.logsumexp(theta + f[:, None], dim=0)
        if (it + 1) % check_every == 0 or it == iters - 1:
            err = (torch.logsumexp(theta + f[:, None] + g[None, :], dim=1) - log_a).abs().max().item()
            if err < tol:
                break
    return theta + f[:, None] + g[None, :], f, g


def dcenter(Z):
    """Double centring: the representative of Z modulo {alpha 1^T + 1 beta^T} with zero row and column means."""
    return Z - Z.mean(dim=1, keepdim=True) - Z.mean(dim=0, keepdim=True) + Z.mean()


def fisher_potentials(X, a, b, Z, cg_iters=None, tol=1e-12):
    """Solve [D_a X; X^T D_b][alpha; beta] = [Z 1; Z^T 1] (minimum-norm in the gauge direction).
    Used for the Fisher-orthogonal projection Pi_X(Z) = Z - X*(alpha 1^T + 1 beta^T)."""
    m, n = X.shape
    r = Z.sum(dim=1)
    c = Z.sum(dim=0)
    # Schur complement on beta: S beta = c - X^T D_a^{-1} r,  S = D_b - X^T D_a^{-1} X  (PSD, kernel 1)
    rhs = c - X.t() @ (r / a)
    if cg_iters is None and n <= 1500:
        S = torch.diag(b) - X.t() @ (X / a[:, None])
        S = S + torch.ones(n, n, dtype=X.dtype, device=X.device) / n
        beta = torch.linalg.solve(S, rhs)
    else:
        # conjugate gradients on (S + 11^T/n)
        def mv(v):
            return b * v - X.t() @ ((X @ v) / a) + v.mean()
        beta = torch.zeros_like(rhs)
        res = rhs - mv(beta)
        p = res.clone()
        rs = res @ res
        for _ in range(cg_iters or 200):
            Ap = mv(p)
            al = rs / (p @ Ap)
            beta = beta + al * p
            res = res - al * Ap
            rs_new = res @ res
            if rs_new.sqrt() < tol:
                break
            p = res + (rs_new / rs) * p
            rs = rs_new
    alpha = (r - X @ beta) / a
    return alpha, beta


def fisher_project(X, a, b, Z, **kw):
    alpha, beta = fisher_potentials(X, a, b, Z, **kw)
    return Z - X * (alpha[:, None] + beta[None, :])


def fisher_grad(X, a, b, G, **kw):
    """Riemannian gradient of f in the Fisher metric g_X(U,V) = sum U V / X:  Pi_X(X * G)."""
    return fisher_project(X, a, b, X * G, **kw)


def dykstra_project(Z, a, b, iters=300, tol=1e-9):
    """Euclidean projection of Z onto {Y >= 0, Y 1 = a, Y^T 1 = b} by Dykstra's algorithm."""
    m, n = Z.shape
    tot = a.sum()

    def proj_affine(Y):
        r = Y.sum(1) - a
        c = Y.sum(0) - b
        # projection onto {Y1=a, Y^T1=b}: Y - u 1^T - 1 v^T with u = r/n - s/(mn) ..., solved exactly
        s = r.sum()
        u = r / n - s / (2 * m * n)
        v = c / m - s / (2 * m * n)
        return Y - u[:, None] - v[None, :]

    Y = Z.clone()
    P = torch.zeros_like(Z)
    Q = torch.zeros_like(Z)
    for it in range(iters):
        Yp = proj_affine(Y + P)
        P = Y + P - Yp
        Yn = torch.clamp(Yp + Q, min=0.0)
        Q = Yp + Q - Yn
        if (it + 1) % 10 == 0:
            err = max((Yn.sum(1) - a).abs().max().item(), (Yn.sum(0) - b).abs().max().item())
            if err < tol * tot:
                Y = Yn
                break
        Y = Yn
    return Y


# ----------------------------------------------------------------------------------------------------------
# optimizers


class _Base:
    def __init__(self, a, b, theta0=None, X0=None, lr=1e-2, sink_iters=200, sink_tol=1e-10, temper=0.0):
        self.a, self.b = a, b
        # tempering: the dual coordinates are multiplied by gamma = e^temper before every step, i.e.
        # X <- S(X^gamma) (the inverse temperature of the Sinkhorn chart grows by gamma per step)
        self.gamma = math.exp(temper)
        self.log_a, self.log_b = a.log(), b.log()
        self.lr = lr
        self.sink_iters, self.sink_tol = sink_iters, sink_tol
        self.t = 0
        m, n = a.numel(), b.numel()
        if theta0 is None:
            if X0 is None:
                theta0 = torch.zeros(m, n, dtype=a.dtype, device=a.device)
            else:
                theta0 = X0.clamp_min(1e-300).log()
        self.theta = dcenter(theta0.clone())
        self.f = None
        self.g = None
        self._X = None
        self._refresh()

    def _refresh(self):
        logX, self.f, self.g = sinkhorn_log(self.theta, self.log_a, self.log_b, self.f, self.g,
                                            iters=self.sink_iters, tol=self.sink_tol)
        self._X = logX.exp()

    def X(self):
        return self._X


def fisher_center_alt(X, a, b, G, alpha=None, beta=None, sweeps=3, own=True):
    """Fisher gauge (reduced costs) by alternating X-weighted centring: find alpha, beta with
    sum_j X_ij (G_ij - alpha_i - beta_j) = 0 for every row and every column (block Gauss-Seidel, warm start).
    own=True divides by the iterate's own marginals r = X 1, c = X^T 1. Then the sweep map is a stochastic
    matrix for every positive X, so warm-started potentials stay bounded even when a finite number of Sinkhorn
    sweeps leaves X slightly off the polytope. own=False divides by the targets a, b (the earlier version: near a
    permutation its sweep map can have spectral radius above one and the warm-started potentials diverge)."""
    r = X.sum(1) if own else a
    c = X.sum(0) if own else b
    if beta is None:
        beta = torch.zeros(X.shape[1], dtype=X.dtype, device=X.device)
    for _ in range(sweeps):
        alpha = (X * (G - beta[None, :])).sum(1) / r
        beta = (X * (G - alpha[:, None])).sum(0) / c
    return G - alpha[:, None] - beta[None, :], alpha, beta


def fisher_center_exact(X, G):
    """Fisher gauge (reduced costs) by an exact solve of the balance equations with the iterate's own marginals
    r = X 1, c = X^T 1: find alpha, beta with sum_j X_ij (G_ij - alpha_i - beta_j) = 0 for every row and column.
    Schur complement on beta: (D_c - X^T D_r^{-1} X) beta = c_G - X^T D_r^{-1} r_G with r_G = (X*G) 1, c_G = (X*G)^T 1.
    The matrix is positive semidefinite with kernel spanned by 1 for every positive X (its rows sum to zero because
    the divisors are the own marginals), and the right side is orthogonal to 1; adding 11^T/n selects 1^T beta = 0.
    Near a vertex the matrix is ill-conditioned; if the solve is not finite we fall back to the pseudo-inverse."""
    r = X.sum(1)
    c = X.sum(0)
    XG = X * G
    rG = XG.sum(1)
    cG = XG.sum(0)
    n = X.shape[1]
    S = torch.diag(c) - X.t() @ (X / r[:, None]) + torch.ones(n, n, dtype=X.dtype, device=X.device) / n
    rhs = cG - X.t() @ (rG / r)
    beta, info = torch.linalg.solve_ex(S, rhs)
    if int(info) != 0 or not bool(torch.isfinite(beta).all()):
        beta = torch.linalg.pinv(S, hermitian=True) @ rhs
    alpha = (rG - X @ beta) / r
    return G - alpha[:, None] - beta[None, :], alpha, beta


class Ours(_Base):
    def __init__(self, a, b, beta1=0.9, beta2=0.999, eps=1e-8, gauge='fisher', sweeps=3, decay=0.0, radius=0.0,
                 reps=0.0, marg='own', mom='plain', **kw):
        super().__init__(a, b, **kw)
        # mom='regauge': the first moment is a covector, defined modulo the gauge alpha (+) beta. Re-select its
        # Fisher representative at the current iterate after every update, so that the numerator of the Adam
        # direction is the X_t-weighted centred representative (the one the descent theorems assume), instead of
        # a mixture of representatives chosen at earlier iterates.
        self.mom = mom
        self.beta1, self.beta2, self.eps, self.gauge, self.sweeps = beta1, beta2, eps, gauge, sweeps
        self.own = (marg == 'own')  # centre with the iterate's own marginals (default) or with the targets a, b
        self.reps = reps  # relative epsilon: eps + reps * mean(sqrt(v))
        self.decay = decay  # decoupled decay of the dual coordinates = mutual-information (entropic) regularization
        self.radius = radius  # if > 0: keep the canonical dual coordinates in [-radius, radius] (cross-ratio ball)
        self.m = torch.zeros_like(self.theta)
        self.v = torch.zeros_like(self.theta)
        self.alpha = None
        self.beta = None

    def step(self, G):
        self.t += 1
        if self.gauge == 'double':
            Gh = dcenter(G)
        elif self.gauge == 'fisher_exact':  # earlier exact solve: divides by the targets a, b and by X (not used)
            Gh = fisher_grad(self._X, self.a, self.b, G) / self._X
        elif self.gauge == 'fisher_solve':  # Fisher gauge by an exact solve with the iterate's own marginals
            Gh, self.alpha, self.beta = fisher_center_exact(self._X, G)
        else:  # Fisher gauge by warm-started alternating weighted centring
            Gh, self.alpha, self.beta = fisher_center_alt(self._X, self.a, self.b, G, self.alpha, self.beta,
                                                          self.sweeps, own=self.own)
        self.m.mul_(self.beta1).add_(Gh, alpha=1 - self.beta1)
        if self.mom == 'regauge' and self.beta1 > 0:
            self.m = fisher_center_alt(self._X, self.a, self.b, self.m, None, None, self.sweeps, own=self.own)[0]
        self.v.mul_(self.beta2).addcmul_(Gh, Gh, value=1 - self.beta2)
        mh = self.m / (1 - self.beta1 ** self.t)
        vh = self.v / (1 - self.beta2 ** self.t)
        sv = vh.sqrt()
        D = mh / (sv + self.eps + (self.reps * sv.mean() if self.reps > 0 else 0.0))
        th = dcenter((self.gamma - self.lr * self.decay) * self.theta - self.lr * D)
        if self.radius > 0:
            th = dcenter(th.clamp(-self.radius, self.radius))
        self.theta = th
        self._refresh()


class ERAdam(_Base):
    """Dual-chart momentum (Fisher gauge, no transport) with a scalar second moment (global normalization)."""

    def __init__(self, a, b, beta1=0.9, beta2=0.999, eps=1e-12, sweeps=3, **kw):
        super().__init__(a, b, **kw)
        self.beta1, self.beta2, self.eps, self.sweeps = beta1, beta2, eps, sweeps
        self.m = torch.zeros_like(self.theta)
        self.v = 0.0
        self.alpha = None
        self.beta = None

    def step(self, G):
        self.t += 1
        Gh, self.alpha, self.beta = fisher_center_alt(self._X, self.a, self.b, G, self.alpha, self.beta, self.sweeps)
        self.m.mul_(self.beta1).add_(Gh, alpha=1 - self.beta1)
        self.v = self.beta2 * self.v + (1 - self.beta2) * float((Gh * Gh).mean())
        mh = self.m / (1 - self.beta1 ** self.t)
        vh = self.v / (1 - self.beta2 ** self.t)
        self.theta = dcenter(self.gamma * self.theta - self.lr * mh / (math.sqrt(vh) + self.eps))
        self._refresh()


class OursFact(_Base):
    """Dual-chart momentum (Fisher gauge, no transport) with a row-column factored second moment."""

    def __init__(self, a, b, beta1=0.9, beta2=0.999, eps=1e-12, sweeps=3, **kw):
        super().__init__(a, b, **kw)
        self.beta1, self.beta2, self.eps, self.sweeps = beta1, beta2, eps, sweeps
        self.m = torch.zeros_like(self.theta)
        self.vr = torch.zeros(self.theta.shape[0], dtype=self.theta.dtype, device=self.theta.device)
        self.vc = torch.zeros(self.theta.shape[1], dtype=self.theta.dtype, device=self.theta.device)
        self.alpha = None
        self.beta = None

    def step(self, G):
        self.t += 1
        Gh, self.alpha, self.beta = fisher_center_alt(self._X, self.a, self.b, G, self.alpha, self.beta, self.sweeps)
        self.m.mul_(self.beta1).add_(Gh, alpha=1 - self.beta1)
        G2 = Gh * Gh
        self.vr.mul_(self.beta2).add_(G2.mean(1), alpha=1 - self.beta2)
        self.vc.mul_(self.beta2).add_(G2.mean(0), alpha=1 - self.beta2)
        bc2 = 1 - self.beta2 ** self.t
        V = (self.vr[:, None] * self.vc[None, :]) / (self.vr.mean() * bc2 + 1e-300)
        mh = self.m / (1 - self.beta1 ** self.t)
        self.theta = dcenter(self.gamma * self.theta - self.lr * mh / (V.sqrt() + self.eps))
        self._refresh()


class RGAdam(_Base):
    """Adam in the dual chart on the Riemannian (Fisher) gradient X * P_X(G), i.e. the exact logit gradient of the
    Sinkhorn layer, computed by warm-started alternating weighted centring (no linear solve, no backpropagation
    through Sinkhorn). Second moment: 'entry' (entrywise) or 'fact' (row-column factored)."""

    def __init__(self, a, b, beta1=0.9, beta2=0.999, eps=1e-12, sweeps=3, moment='entry', decay=0.0, **kw):
        super().__init__(a, b, **kw)
        self.beta1, self.beta2, self.eps, self.sweeps, self.moment, self.decay = beta1, beta2, eps, sweeps, moment, decay
        self.m = torch.zeros_like(self.theta)
        if moment == 'entry':
            self.v = torch.zeros_like(self.theta)
        else:
            self.vr = torch.zeros(self.theta.shape[0], dtype=self.theta.dtype, device=self.theta.device)
            self.vc = torch.zeros(self.theta.shape[1], dtype=self.theta.dtype, device=self.theta.device)
        self.alpha = None
        self.beta = None

    def step(self, G):
        self.t += 1
        Gh, self.alpha, self.beta = fisher_center_alt(self._X, self.a, self.b, G, self.alpha, self.beta, self.sweeps)
        gr = self._X * Gh  # Riemannian gradient (tangent vector), unique: no gauge ambiguity
        self.m.mul_(self.beta1).add_(gr, alpha=1 - self.beta1)
        bc2 = 1 - self.beta2 ** self.t
        if self.moment == 'entry':
            self.v.mul_(self.beta2).addcmul_(gr, gr, value=1 - self.beta2)
            den = (self.v / bc2).sqrt()
        else:
            g2 = gr * gr
            self.vr.mul_(self.beta2).add_(g2.mean(1), alpha=1 - self.beta2)
            self.vc.mul_(self.beta2).add_(g2.mean(0), alpha=1 - self.beta2)
            den = ((self.vr[:, None] * self.vc[None, :]) / (self.vr.mean() * bc2 + 1e-300)).sqrt()
        mh = self.m / (1 - self.beta1 ** self.t)
        self.theta = dcenter((self.gamma - self.lr * self.decay) * self.theta - self.lr * mh / (den + self.eps))
        self._refresh()


class MD(_Base):
    def step(self, G):
        self.t += 1
        self.theta = dcenter(self.gamma * self.theta - self.lr * dcenter(G))
        self._refresh()


class MDM(_Base):
    def __init__(self, a, b, beta1=0.9, **kw):
        super().__init__(a, b, **kw)
        self.beta1 = beta1
        self.m = torch.zeros_like(self.theta)

    def step(self, G):
        self.t += 1
        self.m.mul_(self.beta1).add_(dcenter(G), alpha=1 - self.beta1)
        mh = self.m / (1 - self.beta1 ** self.t)
        self.theta = dcenter(self.gamma * self.theta - self.lr * mh)
        self._refresh()


class LogitAdam(_Base):
    """Adam on logits W, X = S(exp W); dL/dW = Pi_X(X * G) (exact implicit gradient of the Sinkhorn layer)."""

    def __init__(self, a, b, beta1=0.9, beta2=0.999, eps=1e-8, **kw):
        super().__init__(a, b, **kw)
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m = torch.zeros_like(self.theta)
        self.v = torch.zeros_like(self.theta)

    def step(self, G):
        self.t += 1
        gW = fisher_grad(self._X, self.a, self.b, G)
        self.m.mul_(self.beta1).add_(gW, alpha=1 - self.beta1)
        self.v.mul_(self.beta2).addcmul_(gW, gW, value=1 - self.beta2)
        mh = self.m / (1 - self.beta1 ** self.t)
        vh = self.v / (1 - self.beta2 ** self.t)
        self.theta = self.gamma * self.theta - self.lr * mh / (vh.sqrt() + self.eps)
        self._refresh()


class LogitSGD(_Base):
    def __init__(self, a, b, beta1=0.0, **kw):
        super().__init__(a, b, **kw)
        self.beta1 = beta1
        self.m = torch.zeros_like(self.theta)

    def step(self, G):
        self.t += 1
        gW = fisher_grad(self._X, self.a, self.b, G)
        self.m.mul_(self.beta1).add_(gW)
        self.theta = self.gamma * self.theta - self.lr * self.m
        self._refresh()


class RAdamFisher(_Base):
    """Riemannian Adam (Fisher metric), scalar second moment, projection transport, Sinkhorn retraction."""

    def __init__(self, a, b, beta1=0.9, beta2=0.999, eps=1e-8, **kw):
        super().__init__(a, b, **kw)
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m = torch.zeros_like(self.theta)
        self.v = 0.0

    def step(self, G):
        self.t += 1
        X = self._X
        gr = fisher_grad(X, self.a, self.b, G)
        if self.t > 1:
            self.m = fisher_project(X, self.a, self.b, self.m)
        self.m = self.beta1 * self.m + (1 - self.beta1) * gr
        self.v = self.beta2 * self.v + (1 - self.beta2) * float((gr * gr / X).sum()) / X.numel()
        mh = self.m / (1 - self.beta1 ** self.t)
        vh = self.v / (1 - self.beta2 ** self.t)
        U = -self.lr * mh / (math.sqrt(vh) + self.eps)
        self.theta = dcenter(self.gamma * self.theta + U / X)
        self._refresh()


class ProjAdam:
    def __init__(self, a, b, X0=None, lr=1e-2, beta1=0.9, beta2=0.999, eps=1e-8, proj_iters=300, **kw):
        self.a, self.b, self.lr = a, b, lr
        m, n = a.numel(), b.numel()
        self._X = (a[:, None] * b[None, :] / a.sum()) if X0 is None else X0.clone()
        self.beta1, self.beta2, self.eps, self.proj_iters = beta1, beta2, eps, proj_iters
        self.m = torch.zeros_like(self._X)
        self.v = torch.zeros_like(self._X)
        self.t = 0

    def X(self):
        return self._X

    def step(self, G):
        self.t += 1
        G = dcenter(G)  # Euclidean gradient on the affine hull (orthogonal projection = double centring)
        self.m.mul_(self.beta1).add_(G, alpha=1 - self.beta1)
        self.v.mul_(self.beta2).addcmul_(G, G, value=1 - self.beta2)
        mh = self.m / (1 - self.beta1 ** self.t)
        vh = self.v / (1 - self.beta2 ** self.t)
        self._X = dykstra_project(self._X - self.lr * mh / (vh.sqrt() + self.eps), self.a, self.b,
                                  iters=self.proj_iters)


class LogitAdamUnrolled:
    """Practical Sinkhorn layer: X = Sinkhorn_K(W) computed from scratch with K unrolled log-domain sweeps,
    Adam on the logits W with the gradient obtained by differentiating through the K sweeps (as in
    Gumbel-Sinkhorn networks, Sinkhorn re-basin and manifold-constrained hyper-connections)."""

    def __init__(self, a, b, X0=None, lr=1e-2, beta1=0.9, beta2=0.999, eps=1e-8, unroll=20, temper=0.0, **kw):
        self.a, self.b, self.lr, self.unroll = a, b, lr, unroll
        self.gamma = math.exp(temper)
        self.log_a, self.log_b = a.log(), b.log()
        m, n = a.numel(), b.numel()
        self.W = torch.zeros(m, n, dtype=a.dtype, device=a.device) if X0 is None else X0.clamp_min(1e-300).log()
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m = torch.zeros_like(self.W)
        self.v = torch.zeros_like(self.W)
        self.t = 0
        self._compute()

    def _sink(self, W):
        f = torch.zeros(W.shape[0], dtype=W.dtype, device=W.device)
        g = torch.zeros(W.shape[1], dtype=W.dtype, device=W.device)
        for _ in range(self.unroll):
            f = self.log_a - torch.logsumexp(W + g[None, :], dim=1)
            g = self.log_b - torch.logsumexp(W + f[:, None], dim=0)
        return (W + f[:, None] + g[None, :]).exp()

    def _compute(self):
        with torch.no_grad():
            self._X = self._sink(self.W)

    def X(self):
        return self._X

    def step(self, G):
        self.t += 1
        W = self.W.clone().requires_grad_(True)
        X = self._sink(W)
        X.backward(G)
        gW = W.grad.detach()
        self.m.mul_(self.beta1).add_(gW, alpha=1 - self.beta1)
        self.v.mul_(self.beta2).addcmul_(gW, gW, value=1 - self.beta2)
        mh = self.m / (1 - self.beta1 ** self.t)
        vh = self.v / (1 - self.beta2 ** self.t)
        self.W = self.gamma * self.W - self.lr * mh / (vh.sqrt() + self.eps)
        self._compute()


class GumbelSinkhorn(LogitAdamUnrolled):
    """Gumbel-Sinkhorn (Mena et al., 2018) as an optimizer of a latent permutation: the forward pass uses
    X = Sinkhorn_K((W + g) / tau) with fresh Gumbel noise g of scale `noise` at every step, the gradient is taken
    through the K unrolled sweeps with the same noise, and Adam updates the logits W. Evaluation is noise-free."""

    def __init__(self, a, b, noise=1.0, tau=1.0, gen_seed=0, **kw):
        self.noise, self.tau = noise, tau
        self.gen = torch.Generator(device='cpu').manual_seed(int(gen_seed))
        self._g = None
        super().__init__(a, b, **kw)

    def _compute(self):
        with torch.no_grad():
            self._X = self._sink(self.W / self.tau)

    def forward_X(self):
        U = torch.rand(self.W.shape, generator=self.gen, dtype=self.W.dtype).clamp_(1e-12, 1 - 1e-12)
        self._g = (-torch.log(-torch.log(U))).to(self.W.device) * self.noise
        with torch.no_grad():
            return self._sink((self.W + self._g) / self.tau)

    def step(self, G):
        self.t += 1
        noise = self._g if self._g is not None else torch.zeros_like(self.W)
        W = self.W.clone().requires_grad_(True)
        X = self._sink((W + noise) / self.tau)
        X.backward(G)
        gW = W.grad.detach()
        self.m.mul_(self.beta1).add_(gW, alpha=1 - self.beta1)
        self.v.mul_(self.beta2).addcmul_(gW, gW, value=1 - self.beta2)
        mh = self.m / (1 - self.beta1 ** self.t)
        vh = self.v / (1 - self.beta2 ** self.t)
        self.W = self.gamma * self.W - self.lr * mh / (vh.sqrt() + self.eps)
        self._g = None
        self._compute()


METHODS = {'ours': Ours, 'eradam': ERAdam, 'ours_fact': OursFact, 'md': MD, 'mdm': MDM, 'logit_adam': LogitAdam, 'logit_sgd': LogitSGD,
           'radam': RAdamFisher, 'proj_adam': ProjAdam, 'logit_adam_k20': LogitAdamUnrolled,
           'rg_adam': RGAdam, 'rg_fact': lambda a, b, **kw: RGAdam(a, b, moment='fact', **kw),
           'ours_uniform': lambda a, b, **kw: Ours(a, b, gauge='double', **kw),
           'ours_exactgauge': lambda a, b, **kw: Ours(a, b, gauge='fisher_exact', **kw),
           'ours_exact': lambda a, b, **kw: Ours(a, b, gauge='fisher_solve', **kw),
           'ours_nomom': lambda a, b, **kw: Ours(a, b, **{**kw, 'beta1': 0.0}),
           'ours_rgm': lambda a, b, **kw: Ours(a, b, **{**kw, 'mom': 'regauge'}),
           'ours_reps': lambda a, b, **kw: Ours(a, b, **{'reps': 1.0, **kw}),
           'ours_target': lambda a, b, **kw: Ours(a, b, marg='target', **kw),
           'ours_sweeps30': lambda a, b, **kw: Ours(a, b, **{**kw, 'sweeps': 30}),
           'gumbel_sinkhorn': GumbelSinkhorn}


def make(method, a, b, **kw):
    return METHODS[method](a, b, **kw)
