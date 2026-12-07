"""Unscrambling images: learn a latent patch permutation (a doubly stochastic layer) jointly with a CNN.
A fixed unknown permutation sigma shuffles the g x g patches of every image; the model applies X in DS(g^2) to the
patch index and then a small CNN. Every optimizer for X is run for the same number of epochs; the CNN always uses
AdamW with a cosine schedule. Metrics: validation/test accuracy with the soft X and with the rounded permutation.
usage: python run_jigsaw.py --data cifar10 --grid 8 --method ours --lr 1.0 --epochs 2000 --out res.json
"""
import argparse, json, os, pickle, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
from birkhoffadam import bkopt

p = argparse.ArgumentParser()
p.add_argument('--data', default='cifar10')
p.add_argument('--root', default='data')
p.add_argument('--grid', type=int, default=8)
p.add_argument('--method', default='ours')
p.add_argument('--lr', type=float, default=1.0)
p.add_argument('--epochs', type=int, default=2000)
p.add_argument('--ntrain', type=int, default=10000)
p.add_argument('--nval', type=int, default=5000)
p.add_argument('--bs', type=int, default=128)
p.add_argument('--cnn_lr', type=float, default=1e-3)
p.add_argument('--cnn_wd', type=float, default=5e-4)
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
torch.manual_seed(0); np.random.seed(0)


def unpickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f, encoding='latin1')


def load(name):
    if name in ('cifar10', 'cifar100'):
        if name == 'cifar10':
            d = os.path.join(args.root, 'cifar10/cifar-10-batches-py')
            bs = [unpickle(os.path.join(d, f'data_batch_{i}')) for i in range(1, 6)]
            xtr = np.concatenate([b['data'] for b in bs]); ytr = np.concatenate([b['labels'] for b in bs])
            t = unpickle(os.path.join(d, 'test_batch')); xte, yte = t['data'], np.array(t['labels'])
        else:
            d = os.path.join(args.root, 'cifar100/cifar-100-python')
            tr = unpickle(os.path.join(d, 'train')); te = unpickle(os.path.join(d, 'test'))
            xtr, ytr = tr['data'], np.array(tr['fine_labels']); xte, yte = te['data'], np.array(te['fine_labels'])
        xtr = xtr.reshape(-1, 3, 32, 32).astype(np.float32) / 255.
        xte = xte.reshape(-1, 3, 32, 32).astype(np.float32) / 255.
        mean = xtr.mean((0, 2, 3), keepdims=True); std = xtr.std((0, 2, 3), keepdims=True)
        return (xtr - mean) / std, ytr.astype(np.int64), (xte - mean) / std, yte.astype(np.int64)
    sub = {'mnist': 'mnist/MNIST/raw', 'fmnist': 'fmnist/FashionMNIST/raw'}[name]
    d = os.path.join(args.root, sub)

    def rd(f, off):
        return np.frombuffer(open(os.path.join(d, f), 'rb').read(), dtype=np.uint8, offset=off)
    xtr = rd('train-images-idx3-ubyte', 16).reshape(-1, 1, 28, 28).astype(np.float32) / 255.
    ytr = rd('train-labels-idx1-ubyte', 8).astype(np.int64)
    xte = rd('t10k-images-idx3-ubyte', 16).reshape(-1, 1, 28, 28).astype(np.float32) / 255.
    yte = rd('t10k-labels-idx1-ubyte', 8).astype(np.int64)
    m, s = xtr.mean(), xtr.std()
    return (xtr - m) / s, ytr, (xte - m) / s, yte


xall, yall, xte, yte = load(args.data)
ncls = int(yall.max()) + 1
order = np.random.RandomState(1234).permutation(len(xall))
xtr, ytr = xall[order[:args.ntrain]], yall[order[:args.ntrain]]
xva, yva = xall[order[args.ntrain:args.ntrain + args.nval]], yall[order[args.ntrain:args.ntrain + args.nval]]
C, H = xtr.shape[1], xtr.shape[2]
g = args.grid; ps = H // g; n = g * g
sigma = np.random.RandomState(4321).permutation(n)  # scrambled patch j = clean patch sigma[j]
sig_t = torch.tensor(sigma, device=dev)
inv = np.argsort(sigma)


def to_patches(x):
    B = x.shape[0]
    return x.reshape(B, C, g, ps, g, ps).permute(0, 2, 4, 1, 3, 5).reshape(B, n, C * ps * ps)


def from_patches(pt):
    B = pt.shape[0]
    return pt.reshape(B, g, g, C, ps, ps).permute(0, 3, 1, 4, 2, 5).reshape(B, C, H, H)


def scramble(x):
    return to_patches(x)[:, sig_t]


def augment(x):
    if C == 3:
        B = x.shape[0]
        flip = torch.rand(B, device=x.device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
        xp = F.pad(x, (4, 4, 4, 4))
        i, j = np.random.randint(0, 9, 2)
        x = xp[:, :, i:i + H, j:j + H]
    return x


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        ch = [C, 32, 64, 128, 256]
        layers = []
        for k in range(4):
            layers += [nn.Conv2d(ch[k], ch[k + 1], 3, stride=1 if k == 0 else 2, padding=1, bias=False),
                       nn.BatchNorm2d(ch[k + 1]), nn.ReLU()]
        self.f = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, ncls))

    def forward(self, x):
        return self.f(x)


net = CNN().to(dev)
copt = torch.optim.AdamW(net.parameters(), lr=args.cnn_lr, weight_decay=args.cnn_wd)
steps_per_epoch = args.ntrain // args.bs
sched = torch.optim.lr_scheduler.CosineAnnealingLR(copt, T_max=args.epochs * steps_per_epoch)
dt = torch.float64 if args.state_dtype == 'float64' else torch.float32
sdev = dev
a = torch.ones(n, dtype=dt, device=sdev); b = torch.ones(n, dtype=dt, device=sdev)
kw = dict(lr=args.lr, sink_iters=args.sink_iters, sink_tol=1e-6 if dt == torch.float32 else 1e-9)
if args.method in ('ours', 'logit_adam', 'radam', 'proj_adam', 'eradam', 'ours_fact', 'logit_adam_k20', 'rg_adam', 'rg_fact'):
    kw['beta2'] = args.beta2
if args.method in ('ours', 'rg_adam', 'rg_fact'):
    kw['decay'] = args.decay
if args.method in ('fixed_ident', 'oracle'):
    opt = None
    Xfix = torch.eye(n, dtype=dt, device=sdev) if args.method == 'fixed_ident' else torch.eye(n, dtype=dt, device=sdev)[inv]
else:
    opt = bkopt.make(args.method, a, b, **kw)

xtr_t = torch.tensor(xtr, device=dev); ytr_t = torch.tensor(ytr, device=dev)
xva_t = torch.tensor(xva, device=dev); yva_t = torch.tensor(yva, device=dev)
xte_t = torch.tensor(xte, device=dev); yte_t = torch.tensor(yte, device=dev)


def curX():
    return (opt.X() if opt is not None else Xfix)


def hardX(X):
    r, c = linear_sum_assignment(-X.detach().double().cpu().numpy())
    Xh = torch.zeros_like(X); Xh[r, c] = 1.0
    return Xh


def accuracy(X, x, y):
    net.eval()
    X = X.to(torch.float32).to(dev)
    correct = 0
    with torch.no_grad():
        for i in range(0, len(x), 1000):
            out = net(from_patches(X @ scramble(x[i:i + 1000])))
            correct += (out.argmax(1) == y[i:i + 1000]).sum().item()
    net.train()
    return 100.0 * correct / len(x)


def structure(X):
    """(exact recovery, mean row maximum, neighbour accuracy of the rounded permutation)."""
    Xn = X.detach().double().cpu().numpy()
    r, c = linear_sum_assignment(-Xn)
    pihat = np.empty(n, dtype=int); pihat[r] = c
    L = sigma[pihat]
    pairs = good = 0
    for i in range(g):
        for j in range(g):
            for di, dj in ((0, 1), (1, 0)):
                if i + di < g and j + dj < g:
                    p_, q_ = L[i * g + j], L[(i + di) * g + (j + dj)]
                    pairs += 1
                    good += int(abs(p_ // g - q_ // g) + abs(p_ % g - q_ % g) == 1)
    return float((pihat == inv).mean()), float(Xn.max(1).mean()), good / pairs


log = []
t0 = time.time()
diverged = False
for ep in range(1, args.epochs + 1):
    perm = torch.randperm(len(xtr_t), device=dev)
    for i in range(0, steps_per_epoch * args.bs, args.bs):
        bi = perm[i:i + args.bs]
        xb = augment(xtr_t[bi]); yb = ytr_t[bi]
        Xl = curX().to(torch.float32).to(dev).detach().requires_grad_(opt is not None)
        out = net(from_patches(Xl @ scramble(xb)))
        loss = F.cross_entropy(out, yb)
        copt.zero_grad()
        loss.backward()
        copt.step(); sched.step()
        if opt is not None:
            G = Xl.grad.detach().to(dt)
            if not torch.isfinite(G).all():
                diverged = True
                break
            opt.step(G)
            if not torch.isfinite(opt.X()).all():
                diverged = True
                break
    if diverged:
        print('non-finite values; stopping', flush=True)
        break
    if ep % args.eval_every == 0 or ep == args.epochs or ep in (1, 10, 25):
        X = curX()
        Xh = hardX(X)
        rec = dict(epoch=ep, loss=float(loss.item()),
                   val_soft=accuracy(X, xva_t, yva_t), val_hard=accuracy(Xh, xva_t, yva_t),
                   test_soft=accuracy(X, xte_t, yte_t), test_hard=accuracy(Xh, xte_t, yte_t), time=time.time() - t0)
        rec['exact'], rec['sharp'], rec['nbr'] = structure(X)
        log.append(rec)
        print(' '.join(f'{k} {v:.4g}' if isinstance(v, float) else f'{k} {v}' for k, v in rec.items()), flush=True)
res = dict(args=vars(args), log=log, diverged=diverged, done=True)
if log:
    res['final'] = log[-1]
if args.out:
    json.dump(res, open(args.out, 'w'))
