"""Multi-instance QAP pilot: mean relative objective of rounded solutions vs FAQ, best lr per method (chosen on mean)."""
import sys, os, json, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pilot_qap as pq

torch.set_default_dtype(torch.float64)
kind = sys.argv[1]; n = int(sys.argv[2]); K = int(sys.argv[3]); iters = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
rng = np.random.default_rng(7)
inst = [pq.make_instance(kind, n, rng)[:2] for _ in range(K)]
faqv = [pq.faq(A, B)[0] for A, B in inst]
grids = {
    'ours': [0.01, 0.03, 0.1], 'eradam': [0.01, 0.03, 0.1], 'logit_adam': [0.01, 0.03, 0.1],
    'md': [0.03, 0.1, 0.3, 1.0], 'mdm': [0.03, 0.1, 0.3, 1.0],
}
out = {}
for meth, grid in grids.items():
    best = None
    for lr in grid:
        rel = []
        for (A, B), fv in zip(inst, faqv):
            lr_eff = lr
            if meth in ('md', 'mdm'):  # scale-free step: divide by the gradient scale at the barycentre
                lr_eff = lr / float(pq.qap_grad(A, B, torch.full((n, n), 1.0 / n)).abs().mean())
            r = pq.run(meth, A, B, lr_eff, iters=iters, every=iters // 10)
            v = r['final'] if r['final'] == r['final'] else float('inf')
            rel.append(100 * (v - fv) / abs(fv))
        mean = float(np.mean(rel))
        print(f'{meth:11s} lr={lr:<6} mean rel to FAQ {mean:+.2f}%  wins {sum(x < 0 for x in rel)}/{K}', flush=True)
        if best is None or mean < best[0]:
            best = (mean, lr, rel)
    out[meth] = best
print('BEST:', {k: (round(v[0], 2), v[1]) for k, v in out.items()})
