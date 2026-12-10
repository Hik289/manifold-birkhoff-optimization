"""Own-marginal versus target-marginal centring inside OddsAdam on a linear assignment problem.

OddsAdam computes its iterate with a few warm-started log-domain Sinkhorn sweeps, so X has the column sums b
exactly (the last half-sweep) and the row sums a only approximately. The Fisher gauge is computed by warm-started
alternating X-weighted centring (bkopt.fisher_center_alt, three sweeps per step). Method 'ours' divides by the
iterate's own marginals X1, X^T1, which makes the sweep map a stochastic matrix; method 'ours_target' divides by
the targets a, b, and its sweep map D_b^{-1} X^T D_a^{-1} X has spectral radius sigma_1(D_a^{-1/2} X D_b^{-1/2})^2,
which exceeds one whenever the row sums of X are off (the column sums being exact).

Both methods are run with the real optimizer (bkopt.make, sink_iters=10, sink_tol=1e-9, beta1=0, beta2=0.999; bkopt.py is
not modified) on one fixed random instance: n = 64, a = b = 1, costs C_ij i.i.d. uniform(0,1) from numpy
RandomState(0), optimal permutation P* by the Hungarian method. Gradients: G = C (deterministic) and
G = C + 0.5 N(0,1) (fresh noise at every step from RandomState(1), the same sequence for both centrings);
step sizes 0.1 and 0.3; 4000 steps each.

Every 10 steps we record the cost ratio <C,X>/<C,P*>, the largest centring potential max(|alpha|_inf, |beta|_inf)
(the potentials the optimizer stores for its warm start), the mean row maximum of X, the largest row-marginal
error max_i |(X1)_i/a_i - 1| (and the column error), the spectral radius of the target-marginal sweep map at X,
and the cost ratio of the permutation obtained by rounding X with the Hungarian method. At every step we check the
potentials against 1e3 and 1e10 and every array of the optimizer state (potentials, Adam moments, dual
coordinates, iterate) for non-finite entries. The first step with a non-finite entry is the collapse step; in
these runs it is the second moment v, an exponential average of the squared reduced gradient g. Entrywise
(1 - beta2) g_t^2 <= v_t <= max_{s<=t} g_s^2, so v exceeds the largest double (about 1.8e308) once the reduced
gradient has grown to between about 1.3e154 and 4.2e155; the potentials themselves stay finite. From then on
the step vanishes in the overflowed entries, and the iterate freezes once almost all entries have overflowed.
The collapse step itself is always recorded, and the run continues to step 4000 unless the iterate or the
potentials stop being finite; the figure ends each curve at the collapse step.

Writes data/centring_sims.json, then draws output/fig_centring.{pdf,png} with fig_centring.py
(pass --no-plot to skip the figure). About 5 seconds of CPU time per run, under a minute in total, one core."""
import json, os, subprocess, sys, time
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from oddsadam import bkopt

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)

N, T, EVERY = 64, 4000, 10
LRS = [0.1, 0.3]
NOISE = 0.5
CENTRING = {'own': 'ours', 'target': 'ours_target'}   # centring -> bkopt method
OPT_KW = dict(sink_iters=10, sink_tol=1e-9, beta1=0.0, beta2=0.999)   # beta1 = 0 as in the experiments
THRESH = {'1e3': 1e3, '1e10': 1e10}
STATE = ['alpha', 'beta', 'm', 'v', 'theta']           # optimizer arrays checked for non-finite entries

C_np = np.random.RandomState(0).rand(N, N)            # fixed random instance
r_opt, c_opt = linear_sum_assignment(C_np)
OPT = float(C_np[r_opt, c_opt].sum())
C = torch.tensor(C_np)
a = torch.ones(N)
b = torch.ones(N)
FIELDS = ['step', 'cost_ratio', 'potential', 'sharpness', 'marg_err', 'marg_err_col', 'rho_target', 'round_ratio']


def cheap_metrics(o, X):
    """Metrics computed at every step (O(n^2))."""
    pot = torch.cat([o.alpha.abs(), o.beta.abs()]).max().item()   # torch.max propagates nan
    return dict(potential=pot,
                cost_ratio=float((C * X).sum()) / OPT,
                sharpness=float(X.max(dim=1).values.mean()),
                marg_err=float((X.sum(1) / a - 1).abs().max()),
                marg_err_col=float((X.sum(0) / b - 1).abs().max()))


def full_metrics(X):
    """Metrics computed at the recorded steps only."""
    K = X / a.sqrt()[:, None] / b.sqrt()[None, :]
    rho = float(torch.linalg.matrix_norm(K, ord=2)) ** 2
    rr, cc = linear_sum_assignment(-X.numpy())
    return dict(rho_target=rho, round_ratio=float(C_np[rr, cc].sum()) / OPT)


def nonfinite(o, X):
    """Names of the optimizer arrays (and the iterate) that contain a non-finite entry."""
    bad = [k for k in STATE if not bool(torch.isfinite(getattr(o, k)).all())]
    return bad + ([] if bool(torch.isfinite(X).all()) else ['X'])


def run(grad, centring, lr):
    o = bkopt.make(CENTRING[centring], a, b, lr=lr, **OPT_KW)
    noise = np.random.RandomState(1)                   # fixed noise sequence, shared by both centrings
    rec = {k: [] for k in FIELDS}
    first_above = {k: None for k in THRESH}
    collapse, collapse_state, at_collapse = None, None, None
    pot_max, pot_max_pre = 0.0, 0.0                    # over the whole run, and up to the collapse step
    prev_X, prev_cm = None, None                       # the last finite step (o.X() is a new tensor every step)
    t0 = time.time()

    def record(t, cm, X):
        row = dict(step=t, **cm, **full_metrics(X))
        for k in FIELDS:
            rec[k].append(row[k])
        return row

    for t in range(1, T + 1):
        G = C + NOISE * torch.from_numpy(noise.randn(N, N)) if grad == 'noisy' else C
        o.step(G)
        X = o.X()
        cm = cheap_metrics(o, X)
        bad = nonfinite(o, X)
        broken = not (np.isfinite(cm['potential']) and np.isfinite(cm['cost_ratio'])) or 'X' in bad
        if bad and collapse is None:
            collapse, collapse_state = t, bad
            if broken and prev_cm is not None:         # end the curve at the last finite step
                if not rec['step'] or rec['step'][-1] != t - 1:
                    at_collapse = record(t - 1, prev_cm, prev_X)
                else:
                    at_collapse = {k: rec[k][-1] for k in FIELDS}
            elif not broken:                           # end the curve exactly at the collapse step
                at_collapse = record(t, cm, X)
        if broken:
            break
        pot_max = max(pot_max, cm['potential'])
        if collapse is None or t == collapse:
            pot_max_pre = max(pot_max_pre, cm['potential'])
        for k, th in THRESH.items():
            if first_above[k] is None and cm['potential'] > th:
                first_above[k] = t
        if t % EVERY == 0 and t != collapse:
            record(t, cm, X)
        prev_X, prev_cm = X, cm
    assert rec['step'], 'the run broke down before the first recorded step'
    last = {k: rec[k][-1] for k in FIELDS}
    i_min = int(np.argmin(rec['cost_ratio']))
    res = dict(grad=grad, centring=centring, method=CENTRING[centring], lr=lr, rec=rec, first_above=first_above,
               collapse=collapse, collapse_state=collapse_state, at_collapse=at_collapse,
               potential_max=pot_max, potential_max_pre_collapse=pot_max_pre, last=last,
               best_ratio=rec['cost_ratio'][i_min], best_ratio_step=rec['step'][i_min],
               final_v_overflow_frac=float((~torch.isfinite(o.v)).double().mean()), seconds=time.time() - t0)
    col = '' if collapse is None else (f"  collapse at {collapse} ({','.join(collapse_state)}),"
                                       f" ratio there {at_collapse['cost_ratio']:.4f}")
    print(f"{grad:5s} {centring:6s} lr={lr:<4g} final ratio {last['cost_ratio']:.6f} (rounded {last['round_ratio']:.4f})"
          f"  best {res['best_ratio']:.5f} at {res['best_ratio_step']}  max potential {pot_max:.3e}"
          f" (to collapse {pot_max_pre:.3e})  >1e3 at {first_above['1e3']}  >1e10 at {first_above['1e10']}{col}"
          f"  max marg err {max(rec['marg_err']):.2e}  max rho {max(rec['rho_target']):.6f}"
          f"  [{res['seconds']:.1f}s]", flush=True)
    return res


if __name__ == '__main__':
    out = dict(n=N, T=T, every=EVERY, lrs=LRS, noise=NOISE, opt_kw=OPT_KW, methods=CENTRING, thresholds=THRESH,
               opt_cost=OPT, start_ratio=float(C_np.sum() / N) / OPT, runs={})
    print(f'n={N}, optimal cost {OPT:.4f}, barycentre cost ratio {out["start_ratio"]:.3f}', flush=True)
    for grad in ['det', 'noisy']:
        for lr in LRS:
            for centring in CENTRING:
                out['runs'][f'{grad}/{centring}/{lr:g}'] = run(grad, centring, lr)
    os.makedirs(os.path.join(HERE, 'data'), exist_ok=True)
    with open(os.path.join(HERE, 'data', 'centring_sims.json'), 'w') as fh:
        json.dump(out, fh)
    print('saved data/centring_sims.json', flush=True)
    if '--no-plot' not in sys.argv:
        subprocess.run([sys.executable, os.path.join(HERE, 'fig_centring.py')], cwd=HERE, check=True)
