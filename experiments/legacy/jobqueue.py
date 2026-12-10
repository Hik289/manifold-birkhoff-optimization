"""Run shell jobs with a concurrency limit; skip jobs whose output JSON already has done=true.
usage: python jobqueue.py jobs.txt K [gpu_list]
each line of jobs.txt:  <out.json> <command ...>   (log goes to <out>.log; '#' lines are comments)
If gpu_list is given (e.g. 2,3), jobs are spread over those GPUs with at most K jobs per GPU."""
import json, os, subprocess, sys, time

jobs = [l.strip().split(' ', 1) for l in open(sys.argv[1]) if l.strip() and not l.startswith('#')]
K = int(sys.argv[2])
gpus = [int(g) for g in sys.argv[3].split(',')] if len(sys.argv) > 3 else [None]


def done(out):
    try:
        return json.load(open(out)).get('done', False)
    except Exception:
        return False


pending = [j for j in jobs if not done(j[0])]
print(f'{len(pending)} pending of {len(jobs)}', flush=True)
running = {g: [] for g in gpus}
while pending or any(running.values()):
    for g in gpus:
        running[g] = [p for p in running[g] if p.poll() is None]
        while pending and len(running[g]) < K:
            out, cmd = pending.pop(0)
            env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
            if g is not None:
                env['CUDA_VISIBLE_DEVICES'] = str(g)
            logf = open(out[:-5] + '.log' if out.endswith('.json') else out + '.log', 'a')
            p = subprocess.Popen(cmd, shell=True, env=env, stdout=logf, stderr=subprocess.STDOUT)
            running[g].append(p)
            print(time.strftime('%H:%M:%S'), 'start', g, out, flush=True)
    time.sleep(5)
print('ALL DONE', flush=True)
