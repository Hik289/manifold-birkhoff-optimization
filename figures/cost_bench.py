"""Wall-clock time of one optimizer step (excluding the computation of the Euclidean gradient) for n x n
doubly stochastic variables, single CPU thread, double precision. Writes data/cost_bench.json.

Every step does a fixed amount of work, so that the times compare the methods and not the point they reach:
  * Sinkhorn scaling runs exactly ten warm-started log-domain sweeps (tolerance 0) for every method that uses it,
    the cap of the experiments; with a positive tolerance the sweeps stop early, more often for blurred iterates;
  * the unrolled Sinkhorn layer is timed as it is used in practice, one forward pass through its 20 sweeps with the
    computation graph, the backward pass and the Adam update (the extra forward pass without the graph that
    bkopt.LogitAdamUnrolled runs after the update, only to expose X between steps, is not timed);
  * projected Adam runs Dykstra's projection as in the experiments (at most 300 iterations, tolerance 1e-9);
  * OddsAdam is timed in the configuration of the experiments (beta1 = 0, key 'ours').
Each method first takes 30 steps from the barycentre with Gaussian gradients, at a step size for which its iterate
stays finite; the script stops if an iterate is not finite. The time is CPU time of the process, one thread also in
BLAS/LAPACK, with the methods interleaved round-robin; the table reports the median over the rounds."""
import json, os, sys, time
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[v] = '1'               # one thread also inside the BLAS/LAPACK calls of the dense solves
import statistics
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from oddsadam import bkopt
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
METHODS = [('ours', 'ours_nomom', 0.1), ('logit_adam', 'logit_adam', 0.1), ('logit_adam_k20', 'logit_adam_k20', 0.1),
           ('md', 'md', 1.0), ('radam', 'radam', 1e-4), ('proj_adam', 'proj_adam', 0.003)]
SINKHORN = ('ours_nomom', 'logit_adam', 'md', 'radam')
out = {}
for n in [64, 256, 1024]:
    g = torch.Generator().manual_seed(0)
    a = torch.ones(n); b = torch.ones(n)
    G = [torch.randn(n, n, generator=g) for _ in range(8)]
    opts = {}
    for key, m, lr in METHODS:
        o = bkopt.make(m, a, b, lr=lr, sink_iters=10, sink_tol=0.0) if m in SINKHORN else bkopt.make(m, a, b, lr=lr)
        for k in range(30):          # move away from the barycentre first
            o.step(G[k % 8])
        if m == 'logit_adam_k20':
            o._compute = lambda: None
        opts[key] = o
    # CPU time of the process (insensitive to preemption by other processes), methods interleaved round-robin so
    # that all of them see the same machine state, median over the rounds
    rounds = {64: 60, 256: 30, 1024: 9}[n]
    times = {key: [] for key in opts}
    keys = list(opts)
    for r in range(rounds):
        for key in keys[r % len(keys):] + keys[:r % len(keys)]:
            t0 = time.process_time()
            opts[key].step(G[r % 8])
            times[key].append(1000 * (time.process_time() - t0))
    out[n] = {}
    for key, m, lr in METHODS:
        o = opts[key]
        if m == 'logit_adam_k20':
            o._X = o._sink(o.W)
        X = o.X()
        assert torch.isfinite(X).all(), (n, m)
        out[n][key] = statistics.median(times[key])
        q = sorted(times[key])
        print(n, key, f'median {out[n][key]:.2f} ms', f'(min {q[0]:.2f}, max {q[-1]:.2f})',
              f'max entry per row {X.max(1).values.mean().item():.3f}', flush=True)
json.dump(out, open(os.path.join(HERE, 'data', 'cost_bench.json'), 'w'), indent=1)
