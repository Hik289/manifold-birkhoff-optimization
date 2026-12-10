"""Single source of truth for the permutation-recovery results of the paper (protocol v3).

Protocol (results/final_v3, one run per configuration, all configurations of a setting on the same mini-batches):
every method gets a four-point step-size grid and 2000 epochs from the barycentre. The loss is evaluated at the
doubly stochastic iterate for epochs 1-999 (relaxed phase) and at its Hungarian rounding from epoch 1000 on, with the
gradient passed straight through to the iterate (straight-through phase). At epoch 300 successive halving keeps, per
method, the two step sizes whose rounded permutation has the best validation accuracy (mean of the last two
evaluations). Every 50 epochs the rounded permutation is evaluated on the validation split, and the reported number
of a method is the test accuracy of the permutation with the best validation accuracy over all its configurations
and evaluations (early stopping on the validation split; the test split is never used for any choice).

The same runs give the two single-phase protocols: the best checkpoint among the evaluations of the relaxed phase
(epochs < 1000) and among those of the straight-through phase (epochs >= 1000).
"""
import collections, glob, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, '..', 'results')
SRC = 'final_v3'

SETTINGS = [('cifar10', 8), ('cifar100', 8), ('svhn', 8), ('fmnist', 14), ('mnist', 14), ('cifar10', 16)]
LARGE = [('fmnist', 14), ('mnist', 14), ('cifar10', 16)]
DATA_NAME = {'cifar10': 'CIFAR-10', 'cifar100': 'CIFAR-100', 'svhn': 'SVHN', 'fmnist': 'F-MNIST', 'mnist': 'MNIST'}
METHODS = ['proj_adam', 'radam', 'md', 'mdm', 'logit_adam_k20', 'gumbel_sinkhorn', 'logit_adam', 'ours']
RUN_NAME = {'ours': 'ours_nomom'}          # the method of the paper runs as the registry entry 'ours_nomom' (beta1 = 0)
HARD_FROM = 1000


def _load(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def runs(method, data, grid, src=None):
    """All runs (one per step size) of a method in a setting."""
    src = src or SRC
    name = RUN_NAME.get(method, method)
    out = []
    for f in sorted(glob.glob(os.path.join(RAW, src, f'{data}_g{grid}_{name}_*.json'))):
        r = _load(f)
        if not r:
            continue
        a = r['args']
        if a.get('method') != name or a.get('data') != data or a.get('grid') != grid:
            continue
        if int(a.get('hard_from', 0)) != HARD_FROM or any(k in a for k in ('hard', 'decay', 'temper', 'beta1')):
            continue
        log = r.get('log') or []
        out.append(dict(method=method, lr=a['lr'], path=f, log=log, clean=r.get('clean_acc'),
                        pruned=bool(r.get('pruned')), diverged=bool(r.get('diverged')), done=bool(r.get('done')),
                        epoch=log[-1]['epoch'] if log else 0))
    return sorted(out, key=lambda x: x['lr'])


def best(method, data, grid, phase='all', src=None):
    """Best validation checkpoint over all configurations; phase in {'all', 'relaxed', 'st'}."""
    cand = []
    for x in runs(method, data, grid, src):
        for e in x['log']:
            if phase == 'relaxed' and e['epoch'] >= HARD_FROM:
                continue
            if phase == 'st' and e['epoch'] < HARD_FROM:
                continue
            cand.append((e['val_hard'], -e['epoch'], e, x))
    if not cand:
        return None
    v, _, e, x = max(cand, key=lambda t: (t[0], t[1]))
    return dict(lr=x['lr'], epoch=e['epoch'], val=e['val_hard'], test=e['test_hard'], soft=e['test_soft'],
                exact=e['exact'], sharp=e['sharp'], nbr=e.get('nbr'), run=x)


def progress(method, data, grid, src=None):
    R = runs(method, data, grid, src)
    if not R:
        return 'missing'
    alive = [x for x in R if not x['pruned']]
    return 'done' if alive and all(x['done'] for x in alive) else f"ep {max(x['epoch'] for x in R)}"


def clean_acc(data, grid, src=None):
    for m in METHODS:
        for x in runs(m, data, grid, src):
            if x['clean'] is not None:
                return x['clean']
    return None


def table(phase='all', src=None):
    T = collections.OrderedDict()
    for d, g in SETTINGS:
        T[(d, g)] = {m: best(m, d, g, phase, src) for m in METHODS}
    return T


def gains(T):
    """Accuracy of the method minus that of the best baseline, per setting."""
    out = {}
    for s, row in T.items():
        o = row.get('ours')
        b = [x['test'] for m, x in row.items() if m != 'ours' and x is not None]
        if o is not None and b:
            out[s] = o['test'] - max(b)
    return out


if __name__ == '__main__':
    import sys
    src = sys.argv[1] if len(sys.argv) > 1 else SRC
    for phase in ['all', 'relaxed', 'st']:
        print(f'===== phase {phase}  (test accuracy at the best validation checkpoint; lr@epoch)')
        T = table(phase, src)
        for (d, g), row in T.items():
            ca = clean_acc(d, g, src)
            print(f'{DATA_NAME[d]} n={g * g}  clean {ca if ca is None else round(ca, 2)}')
            for m in METHODS:
                x = row[m]
                st = progress(m, d, g, src)
                if x is None:
                    print(f'   {m:16s} --  [{st}]')
                else:
                    print(f"   {m:16s} {x['test']:6.2f}  (val {x['val']:6.2f}, lr {x['lr']:g} @ {x['epoch']}, sharp {x['sharp']:.2f}, exact {x['exact']:.2f})  [{st}]")
        print('gains', {f'{d}{g}': round(v, 2) for (d, g), v in gains(T).items()})
