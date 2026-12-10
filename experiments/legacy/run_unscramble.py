"""Recovering a latent permutation from a frozen classifier.
A CNN is trained once on clean images and then frozen. Images are cut into g x g patches and shuffled by a fixed
unknown permutation sigma. We learn X in DS(g^2) that is applied to the patch index before the frozen CNN, by
minimizing the classification loss on a fitting set. The answer is identifiable (X = P_{sigma^{-1}} restores the
clean images); metrics: exact recovery, neighbour accuracy, and test accuracy of the frozen CNN after rounding.
usage: python run_unscramble.py --data cifar10 --grid 8 --method ours --lr 0.1 --epochs 2000 --out res.json
"""
import argparse, json, os, pickle, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
from oddsadam import bkopt

p = argparse.ArgumentParser()
p.add_argument('--data', default='cifar10')
p.add_argument('--root', default='data')
p.add_argument('--ckpt', default='checkpoints')
p.add_argument('--grid', type=int, default=8)
p.add_argument('--method', default='ours')
p.add_argument('--lr', type=float, default=0.1)
p.add_argument('--epochs', type=int, default=2000)
p.add_argument('--nfit', type=int, default=10000)
p.add_argument('--nval', type=int, default=5000)
p.add_argument('--bs', type=int, default=250)
p.add_argument('--cnn_epochs', type=int, default=40)
p.add_argument('--beta2', type=float, default=0.999)
p.add_argument('--decay', type=float, default=0.0)
p.add_argument('--radius', type=float, default=0.0)
p.add_argument('--beta1', type=float, default=0.9)
p.add_argument('--device', default='cuda')
p.add_argument('--state_dtype', default='float32')
p.add_argument('--sink_iters', type=int, default=10)
p.add_argument('--threads', type=int, default=2)
p.add_argument('--eval_every', type=int, default=50)
p.add_argument('--out', default='')
p.add_argument('--amp', type=int, default=1)
p.add_argument('--train_cnn_only', type=int, default=0)
args = p.parse_args()
dev = torch.device(args.device)
torch.set_num_threads(args.threads)
os.makedirs(args.ckpt, exist_ok=True)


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
val_idx, tr_idx = order[:args.nval], order[args.nval:]
fit_idx = tr_idx[:args.nfit]
T = lambda z: torch.tensor(z, device=dev)
xtr_t, ytr_t = T(xall[tr_idx]), T(yall[tr_idx])
xfit_t, yfit_t = T(xall[fit_idx]), T(yall[fit_idx])
xva_t, yva_t = T(xall[val_idx]), T(yall[val_idx])
xte_t, yte_t = T(xte), T(yte)
C, H = xall.shape[1], xall.shape[2]
g = args.grid; ps = H // g; n = g * g
sigma = np.random.RandomState(4321).permutation(n)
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


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        ch = [C, 64, 128, 256, 256]
        layers = []
        for k in range(4):
            layers += [nn.Conv2d(ch[k], ch[k + 1], 3, stride=1 if k == 0 else 2, padding=1, bias=False),
                       nn.BatchNorm2d(ch[k + 1]), nn.ReLU()]
        self.f = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, ncls))

    def forward(self, x):
        return self.f(x)


def augment(x):
    if C == 3:
        B = x.shape[0]
        flip = torch.rand(B, device=x.device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
        xp = F.pad(x, (4, 4, 4, 4))
        i, j = np.random.randint(0, 9, 2)
        x = xp[:, :, i:i + H, j:j + H]
    return x


def train_cnn():
    path = os.path.join(args.ckpt, f'cnn_{args.data}.pt')
    net = CNN().to(dev)
    if os.path.exists(path):
        net.load_state_dict(torch.load(path, map_location=dev))
        return net.eval()
    torch.manual_seed(0)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=5e-4)
    steps = args.cnn_epochs * (len(xtr_t) // 128)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    for ep in range(args.cnn_epochs):
        perm = torch.randperm(len(xtr_t), device=dev)
        for i in range(0, (len(xtr_t) // 128) * 128, 128):
            bi = perm[i:i + 128]
            loss = F.cross_entropy(net(augment(xtr_t[bi])), ytr_t[bi])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    torch.save(net.state_dict(), path + '.tmp'); os.replace(path + '.tmp', path)
    return net.eval()


net = train_cnn()
for q in net.parameters():
    q.requires_grad_(False)
if args.train_cnn_only:
    print('frozen CNN ready', flush=True)
    sys.exit(0)


def accuracy(X, x, y, scrambled=True):
    X = X.to(torch.float32).to(dev)
    correct = 0
    with torch.no_grad():
        for i in range(0, len(x), 1000):
            xb = x[i:i + 1000]
            inp = from_patches(X @ scramble(xb)) if scrambled else xb
            correct += (net(inp).argmax(1) == y[i:i + 1000]).sum().item()
    return 100.0 * correct / len(x)


def hardX(X):
    r, c = linear_sum_assignment(-X.detach().double().cpu().numpy())
    Xh = torch.zeros(X.shape, device=dev); Xh[r, c] = 1.0
    return Xh


def structure(X):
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


clean_acc = accuracy(None, xte_t, yte_t, scrambled=False) if False else None
with torch.no_grad():
    clean_acc = 100.0 * sum((net(xte_t[i:i + 1000]).argmax(1) == yte_t[i:i + 1000]).sum().item()
                            for i in range(0, len(xte_t), 1000)) / len(xte_t)
print(f'clean test accuracy of the frozen CNN: {clean_acc:.2f}', flush=True)
dt = torch.float64 if args.state_dtype == 'float64' else torch.float32
a = torch.ones(n, dtype=dt, device=dev); b = torch.ones(n, dtype=dt, device=dev)
kw = dict(lr=args.lr, sink_iters=args.sink_iters, sink_tol=1e-6 if dt == torch.float32 else 1e-9)
if args.method in ('ours', 'logit_adam', 'radam', 'proj_adam', 'eradam', 'ours_fact', 'logit_adam_k20', 'rg_adam', 'rg_fact', 'ours_uniform', 'ours_exactgauge', 'ours_nomom'):
    kw['beta2'] = args.beta2
if args.method in ('ours', 'rg_adam', 'rg_fact'):
    kw['decay'] = args.decay
if args.method == 'ours':
    kw['radius'] = args.radius
if args.method in ('ours', 'logit_adam', 'rg_adam', 'ours_fact', 'logit_adam_k20'):
    kw['beta1'] = args.beta1
log = []
t0 = time.time()
diverged = False
res = dict(args=vars(args), clean_acc=clean_acc)
if args.method in ('identity', 'oracle'):
    Xf = torch.eye(n, device=dev) if args.method == 'identity' else torch.eye(n, device=dev)[inv]
    rec = dict(epoch=0, test_hard=accuracy(Xf, xte_t, yte_t), val_hard=accuracy(Xf, xva_t, yva_t))
    rec['exact'], rec['sharp'], rec['nbr'] = structure(Xf)
    log.append(rec); print(rec, flush=True)
else:
    opt = bkopt.make(args.method, a, b, **kw)
    spe = args.nfit // args.bs
    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(len(xfit_t), device=dev)
        for i in range(0, spe * args.bs, args.bs):
            bi = perm[i:i + args.bs]
            Xl = opt.X().to(torch.float32).detach().requires_grad_(True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=bool(args.amp) and dev.type == 'cuda'):
                loss = F.cross_entropy(net(from_patches(Xl @ scramble(xfit_t[bi]))).float(), yfit_t[bi])
            (loss * 1024.0).backward()
            Xl.grad.div_(1024.0)
            G = Xl.grad.detach().to(dt)
            if not torch.isfinite(G).all():
                diverged = True; break
            opt.step(G)
            if not torch.isfinite(opt.X()).all():
                diverged = True; break
        if diverged:
            print('non-finite values; stopping', flush=True)
            break
        if ep == args.epochs or (args.epochs > 100 and (ep % args.eval_every == 0 or ep in (1, 5, 10, 25))):
            X = opt.X(); Xh = hardX(X)
            rec = dict(epoch=ep, loss=float(loss.item()), val_soft=accuracy(X, xva_t, yva_t),
                       val_hard=accuracy(Xh, xva_t, yva_t), test_soft=accuracy(X, xte_t, yte_t),
                       test_hard=accuracy(Xh, xte_t, yte_t), time=time.time() - t0)
            rec['exact'], rec['sharp'], rec['nbr'] = structure(X)
            log.append(rec)
            print(' '.join(f'{k} {v:.4g}' if isinstance(v, float) else f'{k} {v}' for k, v in rec.items()), flush=True)
res.update(log=log, diverged=diverged, done=True)
if log:
    res['final'] = log[-1]
try:  # the rounded permutation (row i takes scrambled patch perm[i]) and the hidden shuffle, for figures
    Xfinal = Xf if args.method in ('identity', 'oracle') else opt.X()
    r_, c_ = linear_sum_assignment(-Xfinal.detach().double().cpu().numpy())
    perm = np.empty(n, dtype=int); perm[r_] = c_
    res['perm'] = perm.tolist(); res['sigma'] = sigma.tolist()
except Exception:
    pass
if args.out:
    json.dump(res, open(args.out, 'w'))
