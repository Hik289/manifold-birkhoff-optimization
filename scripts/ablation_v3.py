"""Ablation variants of ROAM: the rows of the ablation table (group, label, source folder, registry
method, required and forbidden arguments, step sizes) and the selection of the best validation
checkpoint over the two step sizes that the full method keeps."""
import glob, json, os
import results_v3 as R

SET = [('fmnist', 14), ('cifar10', 16)]
LRS = {('fmnist', 14): [3, 10], ('cifar10', 16): [0.3, 1]}
LRS_LOGIT = {('fmnist', 14): [0.1, 0.3], ('cifar10', 16): [0.1, 0.3]}

# (group, label, source, registry method, required extras, forbidden extras, step sizes)
ROWS = [
    (None, 'ROAM (full)', R.SRC, 'ours_nomom', {'hard_from': 1000}, (), LRS),
    ('Gauge', 'uniform gauge', 'abl_v3', 'ours_uniform', {'hard_from': 1000, 'beta1': 0}, (), LRS),
    ('Gauge', 'target marginals in centring', 'abl_v3', 'ours_target', {'hard_from': 1000, 'beta1': 0}, (), LRS),
    ('Gauge', 'exact Fisher gauge', 'abl_v3', 'ours_exact', {'hard_from': 1000, 'beta1': 0}, (), LRS),
    ('Moments', 'momentum beta1 = 0.9 in the chart', 'abl_v3', 'ours', {'hard_from': 1000}, ('beta1',), LRS),
    ('Moments', 're-gauged momentum beta1 = 0.9', 'abl_v3', 'ours_rgm', {'hard_from': 1000}, ('beta1',), LRS),
    ('Moments', 'factored second moment', 'abl_v3', 'ours_fact', {'hard_from': 1000, 'beta1': 0}, (), LRS),
    ('Moments', 'scalar second moment', 'abl_v3', 'eradam', {'hard_from': 1000, 'beta1': 0}, (), LRS),
    ('Protocol', 'relaxed loss only', 'wave_p1', 'ours_nomom', {}, ('hard', 'hard_from'), LRS),
    ('Protocol', 'straight-through from the start', 'abl_v3', 'ours_nomom', {'hard': 1}, ('hard_from',), LRS),
    ('Closest baseline: Sinkhorn logits, implicit', 'beta1 = 0.9', R.SRC, 'logit_adam', {'hard_from': 1000},
     ('beta1',), LRS_LOGIT),
    ('Closest baseline: Sinkhorn logits, implicit', 'beta1 = 0', 'abl_v3', 'logit_adam',
     {'hard_from': 1000, 'beta1': 0}, (), LRS_LOGIT),
]


def best(src, method, d, g, req, forb, lrs):
    cand, last = [], []
    for f in glob.glob(os.path.join(R.RAW, src, f'{d}_g{g}_{method}_*.json')):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        a = r['args']
        if a.get('method') != method or a.get('data') != d or a.get('grid') != g:
            continue
        if not any(abs(a['lr'] - lr) < 1e-12 for lr in lrs[(d, g)]):
            continue
        if any(abs(float(a.get(k, -1)) - v) > 1e-12 for k, v in req.items()):
            continue
        if any(k in a for k in forb) or any(k in a for k in ('decay', 'temper', 'tsched')):
            continue
        if method == 'ours_nomom' and 'beta1' in a:
            continue
        last.append(2000 if r.get('done') or r.get('diverged') else max([e['epoch'] for e in r.get('log') or []] + [0]))
        if r.get('diverged') and not r.get('log'):
            cand.append((-1, None, True))
        for e in r.get('log') or []:
            if e['epoch'] > 0:
                cand.append((e['val_hard'], e, bool(r.get('diverged'))))
    if not cand:
        return None
    v, e, div = max(cand, key=lambda t: t[0])
    return {'test': None if e is None else e['test_hard'], 'diverged': div and e is None,
            'complete': len(last) == len(lrs[(d, g)]) and min(last) >= 2000, 'epoch': min(last)}
