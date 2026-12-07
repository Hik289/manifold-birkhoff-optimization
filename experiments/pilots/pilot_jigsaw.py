"""Pilot: learn a latent patch permutation (doubly stochastic layer) jointly with a CNN on scrambled images.
usage: python pilot_jigsaw.py --data cifar10 --grid 8 --method ours --lr 0.03 --epochs 30 --ntrain 10000
"""
import argparse, json, math, os, pickle, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
from birkhoffadam import bkopt

p = argparse.ArgumentParser()
p.add_argument('--data', default='cifar10')
p.add_argument('--root', default='data')
p.add_argument('--grid', type=int, default=8)
p.add_argument('--method', default='ours')
p.add_argument('--lr', type=float, default=0.03)
p.add_argument('--epochs', type=int, default=30)
p.add_argument('--ntrain', type=int, default=10000)
p.add_argument('--ntest', type=int, default=10000)
p.add_argument('--bs', type=int, default=128)
p.add_argument('--init', default='bary')  # bary | ident
p.add_argument('--cnn_lr', type=float, default=1e-3)
p.add_argument('--device', default='mps')
p.add_argument('--beta2', type=float, default=0.999)
p.add_argument('--gauge', default='fisher')
p.add_argument('--out', default='')
p.add_argument('--sink_iters', type=int, default=20)
p.add_argument('--threads', type=int, default=2)
p.add_argument('--eval_every', type=int, default=5)
args = p.parse_args()
dev = torch.device(args.device)
torch.set_num_threads(args.threads)
torch.manual_seed(0); np.random.seed(0)


def load(name):
    if name == 'cifar10':
        d = os.path.join(args.root, 'cifar10/cifar-10-batches-py')
        xs, ys = [], []
        for i in range(1, 6):
            with open(os.path.join(d, f'data_batch_{i}'), 'rb') as f:
                b = pickle.load(f, encoding='latin1')
            xs.append(b['data']); ys += b['labels']
        xtr = np.concatenate(xs).reshape(-1, 3, 32, 32).astype(np.float32) / 255.
        ytr = np.array(ys)
        with open(os.path.join(d, 'test_batch'), 'rb') as f:
            b = pickle.load(f, encoding='latin1')
        xte = b['data'].reshape(-1, 3, 32, 32).astype(np.float32) / 255.; yte = np.array(b['labels'])
        mean = xtr.mean((0, 2, 3), keepdims=True); std = xtr.std((0, 2, 3), keepdims=True)
        return (xtr - mean) / std, ytr, (xte - mean) / std, yte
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


xtr, ytr, xte, yte = load(args.data)
rs = np.random.RandomState(1234)
idx = rs.permutation(len(xtr))[:args.ntrain]
xtr, ytr = xtr[idx], ytr[idx]
xte, yte = xte[:args.ntest], yte[:args.ntest]
C, H = xtr.shape[1], xtr.shape[2]
g = args.grid; ps = H // g; n = g * g
sigma = np.random.RandomState(4321).permutation(n)  # scrambled patch j = clean patch sigma[j]
sig_t = torch.tensor(sigma, device=dev)
inv = np.argsort(sigma)  # unscrambled position i takes scrambled patch inv[i]


def to_patches(x):  # (B,C,H,W) -> (B,n,C*ps*ps)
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
        self.f = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 10))

    def forward(self, x):
        return self.f(x)


net = CNN().to(dev)
copt = torch.optim.Adam(net.parameters(), lr=args.cnn_lr)
dt = torch.float64
a = torch.ones(n, dtype=dt); b = torch.ones(n, dtype=dt)
if args.init == 'ident':
    X0 = 0.9 * torch.eye(n, dtype=dt) + 0.1 / n
else:
    X0 = None
kw = dict(lr=args.lr, sink_iters=args.sink_iters, sink_tol=1e-9)
if X0 is not None:
    kw['X0'] = X0
if args.method in ('ours', 'logit_adam', 'radam', 'proj_adam', 'eradam', 'ours_fact', 'logit_adam_k20'):
    kw['beta2'] = args.beta2
if args.method == 'ours':
    kw['gauge'] = args.gauge
if args.method in ('fixed_ident', 'oracle'):
    opt = None
    Xfix = torch.eye(n, dtype=dt) if args.method == 'fixed_ident' else torch.eye(n, dtype=dt)[inv]
else:
    opt = bkopt.make(args.method, a, b, **kw)

xtr_t = torch.tensor(xtr, device=dev); ytr_t = torch.tensor(ytr, device=dev)
xte_t = torch.tensor(xte, device=dev); yte_t = torch.tensor(yte, device=dev)


def getX():
    return (opt.X() if opt is not None else Xfix).to(torch.float32).to(dev)


def evaluate(hard=False):
    net.eval()
    X = getX()
    if hard:
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(-X.cpu().numpy())
        Xh = torch.zeros_like(X); Xh[r, c] = 1.0; X = Xh
    correct = 0
    with torch.no_grad():
        for i in range(0, len(xte_t), 1000):
            xb = xte_t[i:i + 1000]
            out = net(from_patches(X @ scramble(xb)))
            correct += (out.argmax(1) == yte_t[i:i + 1000]).sum().item()
    net.train()
    return 100.0 * correct / len(xte_t)


def recovery():
    """(exact recovery, sharpness, neighbour accuracy): neighbour accuracy is the fraction of adjacent positions in
    the unscrambled grid whose patches were adjacent in the clean image (invariant to grid symmetries)."""
    from scipy.optimize import linear_sum_assignment
    X = (opt.X() if opt is not None else Xfix).numpy()
    r, c = linear_sum_assignment(-X)
    pihat = np.empty(n, dtype=int); pihat[r] = c
    L = sigma[pihat]  # clean location of the patch placed at each unscrambled position
    pairs = good = 0
    for i in range(g):
        for j in range(g):
            for di, dj in ((0, 1), (1, 0)):
                if i + di < g and j + dj < g:
                    p, q = L[i * g + j], L[(i + di) * g + (j + dj)]
                    pairs += 1
                    good += int(abs(p // g - q // g) + abs(p % g - q % g) == 1)
    return float((pihat == inv).mean()), float(X.max(1).mean()), good / pairs


log = []
t0 = time.time()
steps = 0
for ep in range(1, args.epochs + 1):
    perm = torch.randperm(len(xtr_t), device=dev)
    for i in range(0, len(xtr_t) - args.bs + 1, args.bs):
        bi = perm[i:i + args.bs]
        xb = augment(xtr_t[bi]); yb = ytr_t[bi]
        Xl = getX().detach().requires_grad_(opt is not None)
        out = net(from_patches(Xl @ scramble(xb)))
        loss = F.cross_entropy(out, yb)
        copt.zero_grad()
        loss.backward()
        copt.step()
        if opt is not None:
            G = Xl.grad.detach().to('cpu').to(dt)
            opt.step(G)
        steps += 1
    if ep % args.eval_every == 0 or ep == args.epochs:
        acc = evaluate(); acch = evaluate(hard=True); rec, sharp, nbr = recovery()
        log.append(dict(epoch=ep, acc=acc, acc_hard=acch, rec=rec, sharp=sharp, nbr=nbr, loss=loss.item(), time=time.time() - t0))
        print(f'ep {ep} loss {loss.item():.3f} acc {acc:.2f} hard {acch:.2f} rec {rec:.3f} sharp {sharp:.3f} nbr {nbr:.3f} '
              f't {time.time()-t0:.0f}s', flush=True)
if args.out:
    json.dump(dict(args=vars(args), log=log, done=True), open(args.out, 'w'))
