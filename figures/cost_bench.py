"""Wall-clock time of one optimizer step (excluding the computation of the Euclidean gradient) for n x n
doubly stochastic variables, single CPU thread, double precision. Writes data/cost_bench.json."""
import json, os, sys, time
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from birkhoffadam import bkopt
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
out = {}
for n in [64, 256, 1024]:
    g = torch.Generator().manual_seed(0)
    a = torch.ones(n); b = torch.ones(n)
    G = [torch.randn(n, n, generator=g) for _ in range(8)]
    out[n] = {}
    for m, lr in [('ours', 0.1), ('logit_adam', 0.1), ('logit_adam_k20', 0.1), ('md', 1.0), ('radam', 0.01), ('proj_adam', 0.003)]:
        o = bkopt.make(m, a, b, lr=lr, sink_iters=10, sink_tol=1e-9) if m not in ('logit_adam_k20', 'proj_adam') \
            else bkopt.make(m, a, b, lr=lr)
        for k in range(30):          # move away from the barycentre first
            o.step(G[k % 8])
        reps = 20 if n < 1024 else 6
        t0 = time.perf_counter()
        for k in range(reps):
            o.step(G[k % 8])
        out[n][m] = 1000 * (time.perf_counter() - t0) / reps
        print(n, m, f'{out[n][m]:.2f} ms', flush=True)
json.dump(out, open(os.path.join(HERE, 'data', 'cost_bench.json'), 'w'), indent=1)
