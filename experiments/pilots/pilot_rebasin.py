"""Pilot: model merging by learning soft neuron permutations on the Birkhoff polytope (re-basin).
Two MLPs A, B are trained independently; we learn P_l in DS(h) minimising the training loss of the midpoint
model (theta_A + pi_P(theta_B))/2, round each P_l to a permutation, and report the merged test accuracy.
usage: python pilot_rebasin.py --data mnist --method ours --lr 0.03 --epochs 10
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
from birkhoffadam import bkopt

p = argparse.ArgumentParser()
p.add_argument('--data', default='mnist')
p.add_argument('--root', default='data')
p.add_argument('--width', type=int, default=512)
p.add_argument('--depth', type=int, default=3)  # hidden layers
p.add_argument('--method', default='ours')
p.add_argument('--lr', type=float, default=0.03)
p.add_argument('--epochs', type=int, default=10)
p.add_argument('--bs', type=int, default=500)
p.add_argument('--train_epochs', type=int, default=20)
p.add_argument('--device', default='mps')
p.add_argument('--ckpt', default='checkpoints/pilots')
p.add_argument('--out', default='')
p.add_argument('--sink_iters', type=int, default=20)
p.add_argument('--threads', type=int, default=2)
p.add_argument('--init', default='bary')
p.add_argument('--ntrain', type=int, default=0)
args = p.parse_args()
dev = torch.device(args.device)
torch.set_num_threads(args.threads)
os.makedirs(args.ckpt, exist_ok=True)


def load(name):
    if name == 'cifar10':
        import pickle
        d = os.path.join(args.root, 'cifar10/cifar-10-batches-py')
        xs, ys = [], []
        for i in range(1, 6):
            with open(os.path.join(d, f'data_batch_{i}'), 'rb') as f:
                b = pickle.load(f, encoding='latin1')
            xs.append(b['data']); ys += b['labels']
        xtr = np.concatenate(xs).astype(np.float32) / 255.; ytr = np.array(ys)
        with open(os.path.join(d, 'test_batch'), 'rb') as f:
            b = pickle.load(f, encoding='latin1')
        xte = b['data'].astype(np.float32) / 255.; yte = np.array(b['labels'])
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


xtr, ytr, xte, yte = load(args.data)
if args.ntrain:
    _sub = np.random.RandomState(1234).permutation(len(xtr))[:args.ntrain]
xtr_t, ytr_t = torch.tensor(xtr, device=dev), torch.tensor(ytr, device=dev)
xfit_t, yfit_t = (xtr_t[torch.tensor(_sub, device=dev)], ytr_t[torch.tensor(_sub, device=dev)]) if args.ntrain else (xtr_t, ytr_t)
xte_t, yte_t = torch.tensor(xte, device=dev), torch.tensor(yte, device=dev)
dims = [xtr.shape[1]] + [args.width] * args.depth + [10]


def init_params(gen):
    ps = []
    for i in range(len(dims) - 1):
        W = torch.randn(dims[i + 1], dims[i], generator=gen) * (2.0 / dims[i]) ** 0.5
        ps += [W, torch.zeros(dims[i + 1])]
    return [q.to(dev).requires_grad_(True) for q in ps]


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
    ps = init_params(gen)
    opt = torch.optim.Adam(ps, lr=1e-3)
    for ep in range(args.train_epochs):
        perm = torch.randperm(len(xtr_t), generator=gen).to(dev)
        for i in range(0, len(xtr_t), 128):
            bi = perm[i:i + 128]
            loss = F.cross_entropy(forward(ps, xtr_t[bi]), ytr_t[bi])
            opt.zero_grad(); loss.backward(); opt.step()
    ps = [q.detach() for q in ps]
    torch.save([q.cpu() for q in ps], path)
    return ps


def evaluate(ps, x, y):
    with torch.no_grad():
        out = forward(ps, x)
        return 100.0 * (out.argmax(1) == y).float().mean().item(), F.cross_entropy(out, y).item()


A = train_model('A', 1)
B = train_model('B', 2)
accA, lossA = evaluate(A, xte_t, yte_t); accB, lossB = evaluate(B, xte_t, yte_t)
print(f'endpoints: A {accA:.2f} B {accB:.2f}', flush=True)
nh = args.depth


def permute(ps, Ps):
    """pi_P(theta): W_l -> P_l W_l P_{l-1}^T, b_l -> P_l b_l (P_0 = P_{L} = I)."""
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
    r, c = linear_sum_assignment(-P.detach().cpu().numpy())
    H = torch.zeros_like(P); H[r, c] = 1.0
    return H


def weight_matching(iters=100, target=None, init=None):
    """Ainsworth et al. (2023) weight matching by coordinate descent over layers (LAP per layer):
    find permutations P maximizing sum_l <W_target_l, P_l W_B_l P_{l-1}^T>."""
    h = args.width
    Tg = A if target is None else target
    Ps = [torch.eye(h, device=dev) for _ in range(nh)] if init is None else [p.clone() for p in init]
    for it in range(iters):
        changed = False
        for l in np.random.RandomState(it).permutation(nh):
            # cost = sum over layers touching P_l of <W_A, P_l W_B ...>
            Wa_in, Wb_in = Tg[2 * l], B[2 * l]
            if l > 0:
                Wb_in = Wb_in @ Ps[l - 1].t()
            S = Wa_in @ Wb_in.t() + torch.outer(Tg[2 * l + 1], B[2 * l + 1])
            Wa_out, Wb_out = Tg[2 * (l + 1)], B[2 * (l + 1)]
            if l + 1 < nh:
                Wb_out = Ps[l + 1] @ Wb_out
            S = S + Wa_out.t() @ Wb_out
            r, c = linear_sum_assignment(-S.cpu().numpy())
            newP = torch.zeros(h, h, device=dev); newP[r, c] = 1.0
            if not torch.equal(newP, Ps[l]):
                changed = True
            Ps[l] = newP
        if not changed:
            break
    return Ps


t0 = time.time()
res = dict(args=vars(args), accA=accA, accB=accB)
if args.method == 'naive':
    Ps = [torch.eye(args.width, device=dev) for _ in range(nh)]
elif args.method == 'wm':
    Ps = weight_matching()
elif args.method == 'ste':
    # Ainsworth et al. (2023) straight-through estimator: proxy weights theta~ (init theta_A), forward with the
    # weight-matching projection of theta_B onto theta~, gradients passed straight through to theta~ (Adam).
    proxy = [q.clone().requires_grad_(True) for q in A]
    popt = torch.optim.Adam(proxy, lr=args.lr)
    Ps = weight_matching(target=[q.detach() for q in proxy])
    log = []
    for ep in range(args.epochs):
        perm = torch.randperm(len(xfit_t), device=dev)
        for i in range(0, len(xfit_t), args.bs):
            bi = perm[i:i + args.bs]
            Ps = weight_matching(iters=3, target=[q.detach() for q in proxy], init=Ps)
            PB = permute(B, Ps)
            ste = [p + (q - p).detach() for p, q in zip(proxy, PB)]
            mid = [(x + y) / 2 for x, y in zip(A, ste)]
            loss = F.cross_entropy(forward(mid, xfit_t[bi]), yfit_t[bi])
            popt.zero_grad(); loss.backward(); popt.step()
        acc_h, loss_h = evaluate(midpoint(Ps), xte_t, yte_t)
        log.append(dict(epoch=ep + 1, acc_hard=acc_h, loss_hard=loss_h))
        print(f'ep {ep+1} hard {acc_h:.2f} loss_h {loss_h:.3f} t {time.time()-t0:.0f}s', flush=True)
    res['log'] = log
else:
    h = args.width
    dt = torch.float64
    a = torch.ones(h, dtype=dt); b = torch.ones(h, dtype=dt)
    kw = dict(lr=args.lr, sink_iters=args.sink_iters, sink_tol=1e-9)
    if args.init == 'wm':
        kw['X0'] = None
    opts = [bkopt.make(args.method, a, b, **kw) for _ in range(nh)]
    log = []
    for ep in range(args.epochs):
        perm = torch.randperm(len(xfit_t), device=dev)
        for i in range(0, len(xfit_t), args.bs):
            bi = perm[i:i + args.bs]
            Pl = [o.X().to(torch.float32).to(dev).requires_grad_(True) for o in opts]
            loss = F.cross_entropy(forward(midpoint(Pl), xfit_t[bi]), yfit_t[bi])
            loss.backward()
            for o, P in zip(opts, Pl):
                o.step(P.grad.detach().to('cpu').to(dt))
        Ph = [hard(o.X().to(torch.float32)).to(dev) for o in opts]
        acc_h, loss_h = evaluate(midpoint(Ph), xte_t, yte_t)
        acc_s, loss_s = evaluate(midpoint([o.X().to(torch.float32).to(dev) for o in opts]), xte_t, yte_t)
        sharp = float(np.mean([o.X().max(1).values.mean().item() for o in opts]))
        log.append(dict(epoch=ep + 1, acc_hard=acc_h, loss_hard=loss_h, acc_soft=acc_s, sharp=sharp))
        print(f'ep {ep+1} soft {acc_s:.2f} hard {acc_h:.2f} loss_h {loss_h:.3f} sharp {sharp:.3f} t {time.time()-t0:.0f}s',
              flush=True)
    res['log'] = log
    Ps = [hard(o.X().to(torch.float32)).to(dev) for o in opts]
acc, loss = evaluate(midpoint(Ps), xte_t, yte_t)
res.update(final_acc=acc, final_loss=loss, done=True)
print(f'FINAL {args.method} lr={args.lr}: merged acc {acc:.2f} loss {loss:.3f} (A {accA:.2f}, B {accB:.2f})', flush=True)
if args.out:
    json.dump(res, open(args.out, 'w'))
