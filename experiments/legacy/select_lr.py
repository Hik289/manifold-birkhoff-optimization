"""Choose one step size per (setting, method) from the 50-epoch selection runs: the largest final validation
accuracy, averaged over the soft layer and its rounded permutation; ties go to the smaller step size; a diverged
run scores -1.
Writes final/selected.json and a readable summary."""
import glob, json, os, re
from collections import defaultdict

OUT = os.path.join(os.environ.get('ODDSADAM_ROOT', os.path.abspath('.')), 'final')
res = {'uns': defaultdict(dict), 'rb': defaultdict(dict)}
table = {'uns': defaultdict(dict), 'rb': defaultdict(dict)}
for kind, pat in [('uns', r'(.+_g\d+)_(.+)_([0-9.]+)\.json'), ('rb', r'(.+_w\d+)_(.+)_([0-9.]+)\.json')]:
    best = {}
    for f in glob.glob(f'{OUT}/sel_{kind}/*.json'):
        mt = re.match(pat, os.path.basename(f))
        if not mt:
            continue
        setting, method, lr = mt.group(1), mt.group(2), float(mt.group(3))
        try:
            r = json.load(open(f))
        except Exception:
            continue
        log = r.get('log') or []
        if r.get('diverged') or not log:
            score = -1.0
        else:  # validation accuracy averaged over the soft layer and its rounding (hard only when no soft value)
            last = log[-1]
            vals = [last[k] for k in ('val_hard', 'val_soft') if last.get(k) is not None]
            score = float(sum(vals) / len(vals)) if vals else -1.0
        table[kind][setting][(method, lr)] = score
        key = (setting, method)
        if key not in best or score > best[key][0] + 1e-9 or (abs(score - best[key][0]) <= 1e-9 and lr < best[key][1]):
            best[key] = (score, lr)
    for (setting, method), (score, lr) in best.items():
        res[kind][setting][method] = lr
json.dump(res, open(f'{OUT}/selected.json', 'w'), indent=1)
with open(f'{OUT}/selected_summary.txt', 'w') as f:
    for kind in table:
        for setting in sorted(table[kind]):
            f.write(f'{kind} {setting}\n')
            for (m, lr), sc in sorted(table[kind][setting].items()):
                mark = '*' if res[kind][setting].get(m) == lr else ' '
                f.write(f'  {mark} {m:16s} {lr:<8g} {sc:.2f}\n')
print(open(f'{OUT}/selected_summary.txt').read())
