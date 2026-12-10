"""Write the job lists of the final experiments (one line per run: <out.json> <command>).
  prep   : train the frozen classifiers and the two networks of every merging setting (once)
  select : 50-epoch runs over a step-size grid for every setting and method (scored on the validation split)
  final  : 2000-epoch runs at the step size chosen by select_lr.py
usage: python make_jobs.py prep|select|final|ablate"""
import json, os, sys

B = os.environ.get('ODDSADAM_ROOT', os.path.abspath('.'))
PY = sys.executable
OUT = f'{B}/final'
CK = f'{B}/checkpoints'
UNS = [('cifar10', 8), ('cifar10', 16), ('cifar100', 8), ('fmnist', 7), ('fmnist', 14)]
UNS_SEL = [('cifar10', 8), ('cifar10', 16), ('fmnist', 14)]
UNS_MAP = {'cifar100_g8': 'cifar10_g8', 'fmnist_g7': 'cifar10_g8'}
RB = [('cifar10', 512), ('fmnist', 512), ('mnist', 128)]
RB_SEL = [('cifar10', 512), ('mnist', 128)]
RB_MAP = {'fmnist_w512': 'cifar10_w512'}
GRID = {
    'ours': [0.03, 0.1, 0.3], 'logit_adam': [0.03, 0.1, 0.3], 'logit_adam_k20': [0.03, 0.1, 0.3],
    'md': [10.0, 30.0, 100.0], 'mdm': [3.0, 10.0, 30.0], 'radam': [0.003, 0.01, 0.03],
    'proj_adam': [0.001, 0.003, 0.01], 'ste': [0.001, 0.003, 0.01],
}
UNS_METHODS = ['ours', 'logit_adam', 'logit_adam_k20', 'md', 'mdm', 'radam', 'proj_adam']
RB_METHODS = ['ours', 'logit_adam', 'logit_adam_k20', 'md', 'mdm', 'radam', 'proj_adam', 'ste']
COMMON = '--state_dtype float64 --sink_iters 10'


def uns_cmd(d, g, m, lr, ep, out):
    ev = 100 if ep > 100 else max(ep, 1)
    return (f'{out} {PY} {B}/experiments/legacy/run_unscramble.py --data {d} --grid {g} --method {m} --lr {lr} --epochs {ep} '
            f'--nfit 5000 --bs 250 --eval_every {ev} --root {B}/data --ckpt {CK} {COMMON} --out {out}')


def rb_cmd(d, w, m, lr, ep, out):
    ev = 100 if ep > 100 else max(ep, 1)
    return (f'{out} {PY} {B}/experiments/legacy/run_rebasin.py --data {d} --width {w} --method {m} --lr {lr} --epochs {ep} '
            f'--nfit 10000 --bs 500 --eval_every {ev} --root {B}/data --ckpt {CK} {COMMON} --out {out}')


def main():
    stage = sys.argv[1]
    lines = []
    if stage == 'prep':
        os.makedirs(f'{OUT}/prep', exist_ok=True)
        for d in ['cifar10', 'cifar100', 'fmnist', 'mnist']:
            lines.append(f'{OUT}/prep/cnn_{d}.json {PY} {B}/experiments/legacy/run_unscramble.py --data {d} --grid {7 if "mnist" in d else 8} '
                         f'--method identity --root {B}/data --ckpt {CK} --out {OUT}/prep/cnn_{d}.json')
        for d, w in RB:
            lines.append(f'{OUT}/prep/rb_{d}_w{w}.json {PY} {B}/experiments/legacy/run_rebasin.py --data {d} --width {w} --method naive '
                         f'--root {B}/data --ckpt {CK} --out {OUT}/prep/rb_{d}_w{w}.json')
    elif stage == 'select':
        os.makedirs(f'{OUT}/sel_uns', exist_ok=True); os.makedirs(f'{OUT}/sel_rb', exist_ok=True)
        for m in UNS_METHODS:
            for d, g in UNS_SEL:
                for lr in GRID[m]:
                    lines.append(uns_cmd(d, g, m, lr, 50, f'{OUT}/sel_uns/{d}_g{g}_{m}_{lr}.json'))
        for m in RB_METHODS:
            for d, w in RB_SEL:
                for lr in GRID[m]:
                    lines.append(rb_cmd(d, w, m, lr, 50, f'{OUT}/sel_rb/{d}_w{w}_{m}_{lr}.json'))
    elif stage == 'ablate':
        chosen = json.load(open(f'{OUT}/selected.json'))
        os.makedirs(f'{OUT}/abl', exist_ok=True)
        ABL = ['ours_uniform', 'ours_nomom', 'ours_fact', 'eradam', 'rg_adam', 'ours_exactgauge']
        for d, g in [('cifar10', 8), ('cifar10', 16)]:
            lr = chosen['uns'][f'{d}_g{g}']['ours']
            for m in ABL:
                lines.append(uns_cmd(d, g, m, lr, 2000, f'{OUT}/abl/{d}_g{g}_{m}.json'))
        for d, w in [('cifar10', 512)]:
            lr = chosen['rb'][f'{d}_w{w}']['ours']
            for m in ABL:
                lines.append(rb_cmd(d, w, m, lr, 2000, f'{OUT}/abl/{d}_w{w}_{m}.json'))
    else:
        chosen = json.load(open(f'{OUT}/selected.json'))
        os.makedirs(f'{OUT}/uns', exist_ok=True); os.makedirs(f'{OUT}/rb', exist_ok=True)
        for m in UNS_METHODS:
            for d, g in UNS:
                key = f'{d}_g{g}'
                lr = chosen['uns'][UNS_MAP.get(key, key)].get(m, GRID[m][0])
                lines.append(uns_cmd(d, g, m, lr, 2000, f'{OUT}/uns/{d}_g{g}_{m}.json'))
        for d, g in UNS:
            for m in ['identity', 'oracle']:
                lines.append(uns_cmd(d, g, m, 0, 0, f'{OUT}/uns/{d}_g{g}_{m}.json'))
        for m in RB_METHODS:
            for d, w in RB:
                key = f'{d}_w{w}'
                lr = chosen['rb'][RB_MAP.get(key, key)].get(m, GRID[m][0])  # no finite selection run: smallest step
                lines.append(rb_cmd(d, w, m, lr, 2000, f'{OUT}/rb/{d}_w{w}_{m}.json'))
        for d, w in RB:
            for m in ['naive', 'wm']:
                lines.append(rb_cmd(d, w, m, 0, 0, f'{OUT}/rb/{d}_w{w}_{m}.json'))
    os.makedirs(OUT, exist_ok=True)
    path = f'{OUT}/jobs_{stage}.txt'
    open(path, 'w').write('\n'.join(lines) + '\n')
    print(path, len(lines))


if __name__ == '__main__':
    main()
