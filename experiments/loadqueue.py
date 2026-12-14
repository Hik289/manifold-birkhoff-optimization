"""Start shell jobs one at a time while the machine has room: system 1-min load below --max_load and fewer than
--max_mine of our runner processes alive. Each job line: <marker.json> <command>. A job is skipped if its marker
holds {"done": true}; the command must write the marker at the end. Polls every 60 s."""
import json, os, subprocess, sys, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('jobs'); ap.add_argument('--max_load', type=float, default=36)
ap.add_argument('--max_mine', type=int, default=18); ap.add_argument('--gpus', default='0'); a = ap.parse_args()
jobs = [l.strip().split(' ', 1) for l in open(a.jobs) if l.strip() and not l.startswith('#')]
def done(m):
    try: return json.load(open(m)).get('done', False)
    except Exception: return False
def mine():
    out = subprocess.run("ps -eo comm,args | awk '$1 ~ /python/ && /run_unscramble_multi/' | wc -l", shell=True,
                         capture_output=True, text=True).stdout
    return int(out.strip() or 0)
def gpu():
    out = subprocess.run("nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits", shell=True,
                         capture_output=True, text=True).stdout
    use = {int(l.split(',')[0]): int(l.split(',')[1]) for l in out.strip().splitlines()}
    ok = [int(g) for g in a.gpus.split(',')]
    return min(ok, key=lambda g: use.get(g, 1 << 30))
pending = [j for j in jobs if not done(j[0]) and not os.path.exists(j[0][:-5] + '.out')]   # .out exists = started
print(f'{len(pending)} pending of {len(jobs)}', flush=True)
while pending:
    if os.getloadavg()[0] < a.max_load and mine() < a.max_mine:
        m, cmd = pending.pop(0); g = gpu()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   PYTORCH_CUDA_ALLOC_CONF='max_split_size_mb:128')
        subprocess.Popen(cmd, shell=True, env=env, stdout=open(m[:-5] + '.out', 'a'), stderr=subprocess.STDOUT)
        print(time.strftime('%m-%d %H:%M:%S'), 'start GPU', g, m, flush=True)
        time.sleep(90)
    else:
        time.sleep(60)
print('ALL STARTED', flush=True)
