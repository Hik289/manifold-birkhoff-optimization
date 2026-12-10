"""Recovering a latent permutation from a frozen classifier, several optimizers in one process.

Same task as legacy/run_unscramble.py: a CNN is trained once on clean images and frozen; test images are cut into g x g
patches and shuffled by a fixed unknown permutation sigma; we learn X in DS(g^2) applied to the patches before the
frozen CNN, by minimizing the classification loss on a fitting set. Here K configurations (method, step size) are
optimized side by side: every configuration sees exactly the same mini-batches, and the K forward passes are batched.
One JSON per configuration is written, in the format of legacy/run_unscramble.py.

usage: python experiments/run_unscramble_multi.py --data cifar10 --grid 16 --configs ours:0.3,md:100 --epochs 2000 --out_dir DIR
"""
import argparse, json, math, os, pickle, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from oddsadam import bkopt

p = argparse.ArgumentParser()
p.add_argument('--data', default='cifar10')
p.add_argument('--root', default='data')
p.add_argument('--ckpt', default='checkpoints')
p.add_argument('--grid', type=int, default=8)
p.add_argument('--configs', required=True, help='comma-separated method:lr pairs, optional :key=val extras')
p.add_argument('--epochs', type=int, default=2000)
p.add_argument('--nfit', type=int, default=5000)
p.add_argument('--nval', type=int, default=5000)
p.add_argument('--bs', type=int, default=250)
p.add_argument('--chunk', type=int, default=4, help='configurations per forward pass')
p.add_argument('--beta2', type=float, default=0.999)
p.add_argument('--device', default='cuda')
p.add_argument('--opt_device', default='cpu', help='device of the n x n optimizer state (small matrices: cpu avoids GPU launch latency)')
p.add_argument('--sink_iters', type=int, default=10)
p.add_argument('--threads', type=int, default=2)
p.add_argument('--eval_every', type=int, default=100)
p.add_argument('--perm_seed', type=int, default=4321, help='seed of the hidden shuffle (the problem instance)')
p.add_argument('--batch_seed', type=int, default=0, help='seed of the mini-batch order (shared by all configs)')
p.add_argument('--out_dir', required=True)
p.add_argument('--tag', default='')
p.add_argument('--amp', type=int, default=1)
p.add_argument('--prune_at', type=int, default=0, help='successive halving: at this epoch keep, per method, the --keep '
               'configurations with the highest validation accuracy of the rounded permutation; stop the others')
p.add_argument('--keep', type=int, default=2)
p.add_argument('--drift_every', type=int, default=0, help='drifting instance: change the hidden shuffle every this many epochs (0: fixed)')
p.add_argument('--drift_swaps', type=int, default=0, help='0: a new random shuffle at each drift; k>0: compose with k random transpositions')
args = p.parse_args()
dev = torch.device(args.device)
torch.set_num_threads(args.threads)
os.makedirs(args.out_dir, exist_ok=True)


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
    if name == 'svhn':
        import scipy.io as sio
        tr = sio.loadmat(os.path.join(args.root, 'svhn/train_32x32.mat'))
        te = sio.loadmat(os.path.join(args.root, 'svhn/test_32x32.mat'))
        xtr = tr['X'].transpose(3, 2, 0, 1).astype(np.float32) / 255.; ytr = (tr['y'].ravel() % 10).astype(np.int64)
        xte = te['X'].transpose(3, 2, 0, 1).astype(np.float32) / 255.; yte = (te['y'].ravel() % 10).astype(np.int64)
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


xall, yall, xte, yte = load(args.data)
ncls = int(yall.max()) + 1
order = np.random.RandomState(1234).permutation(len(xall))
val_idx, tr_idx = order[:args.nval], order[args.nval:]
fit_idx = tr_idx[:args.nfit]
T = lambda z: torch.tensor(z, device=dev)
xfit_t, yfit_t = T(xall[fit_idx]), T(yall[fit_idx])
xva_c, yva_c = torch.tensor(xall[val_idx]), torch.tensor(yall[val_idx])   # evaluation sets stay on the CPU
xte_c, yte_c = torch.tensor(xte), torch.tensor(yte)
C, H = xall.shape[1], xall.shape[2]
g = args.grid; ps = H // g; n = g * g
sigma = np.random.RandomState(args.perm_seed).permutation(n)
sig_t = torch.tensor(sigma, device=dev)
inv = np.argsort(sigma)
drng = np.random.RandomState(args.perm_seed + 1000)   # the drift sequence (shared by all configs)


def drift():
    """Change the hidden shuffle: the optimum of the problem moves to another permutation."""
    global sigma, sig_t, inv
    if args.drift_swaps == 0:
        sigma = drng.permutation(n)
    else:
        sigma = sigma.copy()
        for _ in range(args.drift_swaps):
            i, j = drng.choice(n, 2, replace=False)
            sigma[i], sigma[j] = sigma[j], sigma[i]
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


def oom_retry(fn, *a, **k):
    """Run fn; on a CUDA out-of-memory error (shared GPUs), free the cache, wait and retry."""
    for attempt in range(2000):
        try:
            return fn(*a, **k)
        except RuntimeError as e:  # torch.cuda.OutOfMemoryError is a RuntimeError; cuBLAS handle failures too
            msg = str(e)
            if not isinstance(e, torch.cuda.OutOfMemoryError) and 'out of memory' not in msg and 'ALLOC_FAILED' not in msg:
                raise
            torch.cuda.empty_cache()
            if attempt % 10 == 0:
                print('CUDA OOM, retrying', attempt, flush=True)
            time.sleep(15)
    raise RuntimeError('persistent CUDA OOM')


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
        if args.data != 'svhn':  # no mirror images of digits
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
    os.makedirs(args.ckpt, exist_ok=True)
    xtr_c, ytr_c = torch.tensor(xall[tr_idx]), torch.tensor(yall[tr_idx])   # kept on the CPU (shared GPUs)
    torch.manual_seed(0)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=5e-4)
    epochs = 40
    steps = epochs * (len(xtr_c) // 128)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    for ep in range(epochs):
        perm = torch.randperm(len(xtr_c))
        for i in range(0, (len(xtr_c) // 128) * 128, 128):
            bi = perm[i:i + 128]
            xb, yb = xtr_c[bi].to(dev, non_blocking=True), ytr_c[bi].to(dev, non_blocking=True)
            loss = oom_retry(lambda: _cnn_step(net, opt, xb, yb))
            sch.step()
        print(f'cnn epoch {ep + 1}/{epochs} loss {loss:.3f}', flush=True)
    torch.save(net.state_dict(), path + '.tmp'); os.replace(path + '.tmp', path)
    return net.eval()


def _cnn_step(net, opt, xb, yb):
    loss = F.cross_entropy(net(augment(xb)), yb)
    opt.zero_grad(); loss.backward(); opt.step()
    return float(loss)


net = train_cnn()
for q in net.parameters():
    q.requires_grad_(False)


EVB = 250  # evaluation batch (small: the GPUs are shared)


def accuracy(X, x, y):
    return oom_retry(_accuracy, X, x, y)


def _accuracy(X, x, y):
    X = X.to(torch.float32).to(dev)
    correct = 0
    with torch.no_grad():
        for i in range(0, len(x), EVB):
            xb = x[i:i + EVB].to(dev, non_blocking=True)
            inp = from_patches(X @ scramble(xb))
            correct += (net(inp).argmax(1).cpu() == y[i:i + EVB]).sum().item()   # fp32, as in legacy/run_unscramble.py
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


with torch.no_grad():
    clean_acc = 100.0 * sum((net(xte_c[i:i + EVB].to(dev)).argmax(1).cpu() == yte_c[i:i + EVB]).sum().item()
                            for i in range(0, len(xte_c), EVB)) / len(xte_c)
print(f'clean test accuracy of the frozen CNN: {clean_acc:.2f}', flush=True)

# ---- configurations
dt = torch.float64
odev = torch.device(args.opt_device)
a = torch.ones(n, dtype=dt, device=odev); b = torch.ones(n, dtype=dt, device=odev)
ADAM = ('ours', 'logit_adam', 'radam', 'proj_adam', 'eradam', 'ours_fact', 'logit_adam_k20', 'rg_adam', 'rg_fact',
        'ours_uniform', 'ours_exactgauge', 'ours_nomom', 'ours_reps', 'ours_target', 'ours_sweeps30', 'gumbel_sinkhorn', 'ours_rgm')
cfgs = []
for spec in args.configs.split(','):
    parts = spec.split(':')
    method, lr = parts[0], float(parts[1])
    extra = {}
    for kv in parts[2:]:
        k, v = kv.split('=')
        extra[k] = float(v)
    kw = dict(lr=lr, sink_iters=args.sink_iters, sink_tol=1e-9)
    if method in ADAM:
        kw['beta2'] = args.beta2
    # runner-level options (not optimizer arguments):
    #   hard=1    straight-through forward: the loss and its gradient are evaluated at the Hungarian rounding of X
    #   tsched=1  tempering ramps linearly from 0 to `temper` per step over the run (0: constant)
    #   hard_from=E  soft forward before epoch E, straight-through (rounded) forward from epoch E on
    run_opts = {k: extra[k] for k in ('hard', 'tsched', 'hard_from') if k in extra}
    kw.update({k: v for k, v in extra.items() if k not in run_opts})
    name = f'{args.data}_g{g}_{method}_{lr:g}' + ''.join(f'_{k}{v:g}' for k, v in extra.items()) + args.tag
    out = os.path.join(args.out_dir, name + '.json')
    if os.path.exists(out):
        try:
            if json.load(open(out)).get('done'):
                print('skip (done)', out, flush=True)
                continue
        except Exception:
            pass
    cfg = dict(method=method, lr=lr, extra=extra, out=out, name=name, log=[], diverged=False,
               hard=bool(run_opts.get('hard', 0)), tsched=int(run_opts.get('tsched', 0)), temper=float(extra.get('temper', 0.0)),
               hard_from=int(run_opts.get('hard_from', 0)))
    if method in ('identity', 'oracle'):
        cfg['opt'] = None
    else:
        cfg['opt'] = bkopt.make(method, a, b, **kw)
    cfgs.append(cfg)


def record(cfg, ep, loss, t0):
    if cfg['opt'] is None:
        X = torch.eye(n, device=dev) if cfg['method'] == 'identity' else torch.eye(n, device=dev)[inv]
    else:
        X = cfg['opt'].X()
    Xh = hardX(X)
    rec = dict(epoch=ep, loss=loss, val_soft=accuracy(X, xva_c, yva_c), val_hard=accuracy(Xh, xva_c, yva_c),
               test_soft=accuracy(X, xte_c, yte_c), test_hard=accuracy(Xh, xte_c, yte_c), time=time.time() - t0)
    rec['exact'], rec['sharp'], rec['nbr'] = structure(X)
    cfg['log'].append(rec)
    print(cfg['name'], ' '.join(f'{k} {v:.4g}' if isinstance(v, float) else f'{k} {v}' for k, v in rec.items()), flush=True)


def save(cfg, done=True):
    a_ = vars(args).copy(); a_['method'] = cfg['method']; a_['lr'] = cfg['lr']; a_.update(cfg['extra'])
    res = dict(args=a_, clean_acc=clean_acc, log=cfg['log'], diverged=cfg['diverged'], done=done)
    if 'error' in cfg:
        res['error'] = cfg['error']
    if cfg.get('pruned'):
        res['pruned'] = True
    if cfg['log']:
        res['final'] = cfg['log'][-1]
    X = (torch.eye(n) if cfg['method'] == 'identity' else torch.eye(n)[inv]) if cfg['opt'] is None else cfg['opt'].X()
    Xn = X.detach().double().cpu().numpy()
    if np.isfinite(Xn).all():
        r_, c_ = linear_sum_assignment(-Xn)
        perm = np.empty(n, dtype=int); perm[r_] = c_
        res['perm'] = perm.tolist()
    else:  # a diverged configuration: nothing to round
        res['perm'] = None
    res['sigma'] = sigma.tolist()
    json.dump(res, open(cfg['out'] + '.tmp', 'w')); os.replace(cfg['out'] + '.tmp', cfg['out'])


def grads(group, xb, yb):
    def fwd(c):  # the point at which the loss is evaluated (noisy for Gumbel-Sinkhorn, rounded for hard=1)
        if c['hard'] or (c['hard_from'] > 0 and CUR_EP >= c['hard_from']):  # Gumbel-Sinkhorn rounds its noisy sample (hard Gumbel-Sinkhorn), the others their iterate
            return hardX(c['opt'].forward_X() if hasattr(c['opt'], 'forward_X') else c['opt'].X())
        X = c['opt'].forward_X() if hasattr(c['opt'], 'forward_X') else c['opt'].X()
        return X.to(dev, torch.float32)
    Xs = torch.stack([fwd(c) for c in group])
    Xs = Xs.detach().requires_grad_(True)
    inp = torch.einsum('kij,bjd->kbid', Xs, xb).reshape(len(group) * xb.shape[0], n, -1)
    with torch.autocast('cuda', dtype=torch.float16, enabled=bool(args.amp) and dev.type == 'cuda'):
        logits = net(from_patches(inp)).float()
    losses = F.cross_entropy(logits, yb.repeat(len(group)), reduction='none').view(len(group), -1).mean(1)
    (losses.sum() * 1024.0).backward()
    return Xs.grad.detach() / 1024.0, losses.detach()


t0 = time.time()
for cfg in cfgs:
    if cfg['opt'] is None:
        record(cfg, 0, float('nan'), t0); save(cfg)
active = [c for c in cfgs if c['opt'] is not None]
gen = torch.Generator(device='cpu'); gen.manual_seed(args.batch_seed)
spe = args.nfit // args.bs
total_steps = spe * args.epochs
gstep = 0
CUR_EP = 0
for ep in range(1, args.epochs + 1):
    CUR_EP = ep
    if not active:
        break
    if args.drift_every and ep > 1 and (ep - 1) % args.drift_every == 0:
        drift()
        print('drift at epoch', ep, flush=True)
    perm = torch.randperm(args.nfit, generator=gen).to(dev)
    last_loss = {}
    for i in range(0, spe * args.bs, args.bs):
        gstep += 1
        for c in active:
            if c['tsched'] == 1:
                c['opt'].gamma = math.exp(c['temper'] * gstep / total_steps)
        bi = perm[i:i + args.bs]
        xb = scramble(xfit_t[bi])
        yb = yfit_t[bi]
        for s in range(0, len(active), args.chunk):
            group = active[s:s + args.chunk]
            G, losses = oom_retry(grads, group, xb, yb)
            for k, c in enumerate(group):
                Gk = G[k].to(odev, dt)
                if not torch.isfinite(Gk).all():
                    c['diverged'] = True; continue
                try:
                    c['opt'].step(Gk)
                except RuntimeError as e:  # e.g. a singular implicit-gradient solve near a vertex
                    print('step failed', c['name'], repr(e)[:200], flush=True)
                    c['diverged'] = True; c['error'] = repr(e)[:500]; continue
                if not torch.isfinite(c['opt'].X()).all():
                    c['diverged'] = True
                last_loss[c['name']] = float(losses[k].item())
        done_now = [c for c in active if c['diverged']]
        for c in done_now:
            print('non-finite values; stopping', c['name'], flush=True)
            save(c)
        active = [c for c in active if not c['diverged']]
        if not active:
            break
    if ep == args.epochs or ep % args.eval_every == 0 or ep in (1, 10, 25, 50) or ep == args.prune_at:
        for c in active:
            record(c, ep, last_loss.get(c['name'], float('nan')), t0)
        for c in active:  # checkpoint the logs
            save(c, done=(ep == args.epochs))
    if args.prune_at and ep == args.prune_at:
        # rank the step sizes of each method by the validation accuracy of the rounded permutation
        # (mean of the last two evaluations) and stop all but the best --keep of them
        by_method = {}
        for c in cfgs:
            if c['opt'] is not None:
                by_method.setdefault((c['method'], tuple(sorted((k, v) for k, v in c['extra'].items() if k != 'lr'))), []).append(c)
        for key, group in by_method.items():
            def score(c):
                if c['diverged'] or not c['log']:
                    return -1.0
                return sum(r['val_hard'] for r in c['log'][-2:]) / len(c['log'][-2:])
            ranked = sorted(group, key=score, reverse=True)
            for c in ranked[args.keep:]:
                if c in active:
                    c['pruned'] = True
                    print('pruned', c['name'], f'val_hard {score(c):.2f}', flush=True)
        for c in active:
            if c.get('pruned'):
                save(c, done=True)
        active = [c for c in active if not c.get('pruned')]
print('ALL CONFIGS DONE', flush=True)
