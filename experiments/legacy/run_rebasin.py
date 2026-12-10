"""Model merging by learning soft neuron permutations on the Birkhoff polytope (re-basin).
Two MLPs A and B are trained independently. We learn P_l in DS(width) for every hidden layer, minimizing the
training loss of the midpoint model (theta_A + pi_P(theta_B))/2 on a fitting subset, round every P_l to a
permutation (Hungarian), and report the merged test accuracy. Baselines without an iterative optimizer:
naive averaging and weight matching; straight-through estimator (STE) as in Git Re-Basin.
usage: python run_rebasin.py --data cifar10 --method ours --lr 0.1 --epochs 2000 --out res.json
"""
import argparse, json, os, pickle, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
from oddsadam import bkopt

p = argparse.ArgumentParser()
p.add_argument('--data', default='cifar10')
p.add_argument('--root', default='data')
p.add_argument('--ckpt', default='checkpoints')
p.add_argument('--width', type=int, default=512)
p.add_argument('--depth', type=int, default=3)
p.add_argument('--method', default='ours')
p.add_argument('--lr', type=float, default=0.1)
p.add_argument('--epochs', type=int, default=2000)
p.add_argument('--nfit', type=int, default=10000)
p.add_argument('--nval', type=int, default=5000)
p.add_argument('--bs', type=int, default=500)
p.add_argument('--train_epochs', type=int, default=30)
p.add_argument('--beta2', type=float, default=0.999)
p.add_argument('--decay', type=float, default=0.0)
p.add_argument('--device', default='cuda')
p.add_argument('--state_dtype', default='float32')
p.add_argument('--sink_iters', type=int, default=10)
p.add_argument('--threads', type=int, default=2)
p.add_argument('--eval_every', type=int, default=50)
p.add_argument('--out', default='')
args = p.parse_args()
dev = torch.device(args.device)
torch.set_num_threads(args.threads)
os.makedirs(args.ckpt, exist_ok=True)


def unpickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f, encoding='latin1')


def load(name):
    if name == 'cifar10':
        d = os.path.join(args.root, 'cifar10/cifar-10-batches-py')
        bs = [unpickle(os.path.join(d, f'data_batch_{i}')) for i in range(1, 6)]
        xtr = np.concatenate([b['data'] for b in bs]).astype(np.float32) / 255.
        ytr = np.concatenate([b['labels'] for b in bs]).astype(np.int64)
        t = unpickle(os.path.join(d, 'test_batch'))
        xte = t['data'].astype(np.float32) / 255.; yte = np.array(t['labels']).astype(np.int64)
        m, s = xtr.mean(0), xtr.std(0)
        return (xtr - m) / s, ytr, (xte - m) / s, yte
    sub = {'mnist': 'mnist/MNIST/raw', 'fmnist': 'fmnist/FashionMNIST/raw'}[name]
    d = os.path.join(args.root, sub)

    def rd(f, off):
        return np.frombuffer(open(os.path.join(d, f), 'rb').read(), dtype=np.uint8, offset=off)
    xtr = rd('train-images-idx3-ubyte', 16).reshape(-1, 784).astype(np.float32) / 255.
    ytr = rd('train-labels-idx1-ubyte', 8).astype(np.int64)
    xte = rd('t10k-images-idx3-ubyte', 16).reshape(-1, 784).astype(np.float32) / 255.
    yte = rd('t10k-labels-idx1-ubyte', 8).astype(np.int64)
    m, s = xtr.mean(), xtr.std()
    return (xtr - m) / s, ytr, (xte - m) / s, yte


xall, yall, xte, yte = load(args.data)
order = np.random.RandomState(1234).permutation(len(xall))
val_idx = order[:args.nval]                       # held out: used only to select step sizes
tr_idx = order[args.nval:]                        # base models are trained on these
fit_idx = tr_idx[:args.nfit]                      # permutations are fitted on these
T = lambda z: torch.tensor(z, device=dev)
xtr_t, ytr_t = T(xall[tr_idx]), T(yall[tr_idx])
xfit_t, yfit_t = T(xall[fit_idx]), T(yall[fit_idx])
xva_t, yva_t = T(xall[val_idx]), T(yall[val_idx])
xte_t, yte_t = T(xte), T(yte)
dims = [xall.shape[1]] + [args.width] * args.depth + [10]
nh = args.depth


def forward(ps, x):
    h = x
    L = len(ps) // 2
    for i in range(L):
        h = h @ ps[2 * i].t() + ps[2 * i + 1]
        if i < L - 1:
            h = F.relu(h)
    return h


def train_model(tag, gen_seed):
    path = os.path.join(args.ckpt, f'{args.data}_w{args.width}_d{args.depth}_{tag}.pt')
    if os.path.exists(path):
        return [q.to(dev) for q in torch.load(path)]
    gen = torch.Generator().manual_seed(gen_seed)
    ps = []
    for i in range(len(dims) - 1):
        W = torch.randn(dims[i + 1], dims[i], generator=gen) * (2.0 / dims[i]) ** 0.5
        ps += [W, torch.zeros(dims[i + 1])]
    ps = [q.to(dev).requires_grad_(True) for q in ps]
    opt = torch.optim.Adam(ps, lr=1e-3)
    for ep in range(args.train_epochs):
        perm = torch.randperm(len(xtr_t), generator=gen).to(dev)
        for i in range(0, len(xtr_t), 128):
            bi = perm[i:i + 128]
            loss = F.cross_entropy(forward(ps, xtr_t[bi]), ytr_t[bi])
            opt.zero_grad(); loss.backward(); opt.step()
    ps = [q.detach() for q in ps]
    torch.save([q.cpu() for q in ps], path + '.tmp')
    os.replace(path + '.tmp', path)
    return ps


def evaluate(ps, x, y):
    with torch.no_grad():
        out = forward(ps, x)
        return 100.0 * (out.argmax(1) == y).float().mean().item(), F.cross_entropy(out, y).item()


A = train_model('A', 1)
B = train_model('B', 2)
accA, lossA = evaluate(A, xte_t, yte_t); accB, lossB = evaluate(B, xte_t, yte_t)
print(f'endpoints: A {accA:.2f} B {accB:.2f}', flush=True)


def permute(ps, Ps):
    out = []
    for i in range(len(ps) // 2):
        W, b = ps[2 * i], ps[2 * i + 1]
        if i < nh:
            W = Ps[i] @ W; b = Ps[i] @ b
        if i > 0:
            W = W @ Ps[i - 1].t()
        out += [W, b]
    return out


def midpoint(Ps):
    PB = permute(B, Ps)
    return [(x + y) / 2 for x, y in zip(A, PB)]


def hard(P):
    r, c = linear_sum_assignment(-P.detach().double().cpu().numpy())
    H = torch.zeros(P.shape, device=dev); H[r, c] = 1.0
    return H


def weight_matching(iters=100, target=None, init=None):
    """Weight matching (Ainsworth et al., 2023): coordinate descent over layers, one LAP per layer."""
    h = args.width
    Tg = A if target is None else target
    Ps = [torch.eye(h, device=dev) for _ in range(nh)] if init is None else [q.clone() for q in init]
    for it in range(iters):
        changed = False
        for l in np.random.RandomState(it).permutation(nh):
            Wb_in = B[2 * l] if l == 0 else B[2 * l] @ Ps[l - 1].t()
            S = Tg[2 * l] @ Wb_in.t() + torch.outer(Tg[2 * l + 1], B[2 * l + 1])
            Wb_out = B[2 * (l + 1)] if l + 1 >= nh else Ps[l + 1] @ B[2 * (l + 1)]
            S = S + Tg[2 * (l + 1)].t() @ Wb_out
            r, c = linear_sum_assignment(-S.double().cpu().numpy())
            newP = torch.zeros(h, h, device=dev); newP[r, c] = 1.0
            if not torch.equal(newP, Ps[l]):
                changed = True
            Ps[l] = newP
        if not changed:
            break
    return Ps


def record(ep, Ps_soft=None, Ps_hard=None, extra=None):
    rec = dict(epoch=ep, time=time.time() - t0)
    if Ps_hard is not None:
        rec['val_hard'], _ = evaluate(midpoint(Ps_hard), xva_t, yva_t)
        rec['test_hard'], rec['test_loss_hard'] = evaluate(midpoint(Ps_hard), xte_t, yte_t)
    if Ps_soft is not None:
        rec['val_soft'], _ = evaluate(midpoint(Ps_soft), xva_t, yva_t)
        rec['test_soft'], _ = evaluate(midpoint(Ps_soft), xte_t, yte_t)
    if extra:
        rec.update(extra)
    print(' '.join(f'{k} {v:.4g}' if isinstance(v, float) else f'{k} {v}' for k, v in rec.items()), flush=True)
    return rec


t0 = time.time()
res = dict(args=vars(args), accA=accA, accB=accB, lossA=lossA, lossB=lossB)
log = []
diverged = False
steps_per_epoch = max(1, args.nfit // args.bs)
if args.method == 'naive':
    Ps = [torch.eye(args.width, device=dev) for _ in range(nh)]
elif args.method == 'wm':
    Ps = weight_matching()
elif args.method == 'ste':
    proxy = [q.clone().requires_grad_(True) for q in A]
    popt = torch.optim.Adam(proxy, lr=args.lr)
    Ps = weight_matching(target=[q.detach() for q in proxy])
    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(len(xfit_t), device=dev)
        for i in range(0, steps_per_epoch * args.bs, args.bs):
            bi = perm[i:i + args.bs]
            Ps = weight_matching(iters=3, target=[q.detach() for q in proxy], init=Ps)
            PB = permute(B, Ps)
            ste = [pq + (q - pq).detach() for pq, q in zip(proxy, PB)]
            mid = [(x + y) / 2 for x, y in zip(A, ste)]
            loss = F.cross_entropy(forward(mid, xfit_t[bi]), yfit_t[bi])
            popt.zero_grad(); loss.backward(); popt.step()
        if ep % args.eval_every == 0 or ep == args.epochs or ep in (1, 10):
            log.append(record(ep, Ps_hard=Ps))
else:
    h = args.width
    dt = torch.float64 if args.state_dtype == 'float64' else torch.float32
    a = torch.ones(h, dtype=dt, device=dev); b = torch.ones(h, dtype=dt, device=dev)
    kw = dict(lr=args.lr, sink_iters=args.sink_iters, sink_tol=1e-6 if dt == torch.float32 else 1e-9)
    if args.method in ('ours', 'logit_adam', 'radam', 'proj_adam', 'eradam', 'ours_fact', 'logit_adam_k20', 'rg_adam', 'rg_fact', 'ours_uniform', 'ours_exactgauge', 'ours_nomom'):
        kw['beta2'] = args.beta2
    if args.method in ('ours', 'rg_adam', 'rg_fact'):
        kw['decay'] = args.decay
    opts = [bkopt.make(args.method, a, b, **kw) for _ in range(nh)]
    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(len(xfit_t), device=dev)
        for i in range(0, steps_per_epoch * args.bs, args.bs):
            bi = perm[i:i + args.bs]
            Pl = [o.X().to(torch.float32).detach().requires_grad_(True) for o in opts]
            loss = F.cross_entropy(forward(midpoint(Pl), xfit_t[bi]), yfit_t[bi])
            loss.backward()
            for o, P in zip(opts, Pl):
                G = P.grad.detach().to(dt)
                if not torch.isfinite(G).all():
                    diverged = True
                o.step(G)
                if not torch.isfinite(o.X()).all():
                    diverged = True
            if diverged:
                break
        if diverged:
            print('non-finite values; stopping', flush=True)
            break
        if ep % args.eval_every == 0 or ep == args.epochs or ep in (1, 10):
            Pss = [o.X().to(torch.float32) for o in opts]
            sharp = float(np.mean([P.max(1).values.mean().item() for P in Pss]))
            log.append(record(ep, Ps_soft=Pss, Ps_hard=[hard(P) for P in Pss], extra=dict(sharp=sharp)))
    Ps = None if diverged else [hard(o.X().to(torch.float32)) for o in opts]
fin = None if Ps is None else record(args.epochs if args.method not in ('naive', 'wm') else 0, Ps_hard=Ps)
res.update(log=log, final=fin, diverged=diverged, done=True)
if args.out:
    json.dump(res, open(args.out, 'w'))
