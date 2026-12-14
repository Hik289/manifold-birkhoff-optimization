"""Checks of the experiment pipeline of the release (CPU, about a minute): the job lists, the result tables generated
from results/, the quick-start example of the README, and short runs of the runner and of the legacy runners on a
small synthetic dataset written in the layout of the torchvision MNIST files (no download). The runs start in an
empty folder, so that they also check the default data and checkpoint paths."""
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from roam import bkopt  # noqa: E402
import results_v3 as R  # noqa: E402

JOBS = ['experiments/jobs_final_v3.txt', 'experiments/jobs_relaxed_only.txt']
BLOCK = r'<<<(\w+)>>>\n(.*?)\n<<<end>>>'


def run(args, cwd, timeout=900):
    p = subprocess.run([sys.executable, '-B'] + args, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise AssertionError(f'{args[0]} failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}')
    return p.stdout


def fake_mnist(root, ntr=192, nte=64):
    """Uncompressed idx files of a tiny learnable 10-class problem, for data/mnist and data/fmnist."""
    rs = np.random.RandomState(0)
    for sub in ['mnist/MNIST/raw', 'fmnist/FashionMNIST/raw']:
        d = os.path.join(root, sub)
        os.makedirs(d, exist_ok=True)
        for prefix, n in [('train', ntr), ('t10k', nte)]:
            y = rs.randint(0, 10, n).astype(np.uint8)
            x = (rs.rand(n, 28, 28) * 60).astype(np.uint8)
            for k in range(n):                       # a bright block whose position encodes the class
                r, c = divmod(int(y[k]), 4)
                x[k, 2 + 6 * r:6 + 6 * r, 2 + 6 * c:6 + 6 * c] = 250
            with open(os.path.join(d, f'{prefix}-images-idx3-ubyte'), 'wb') as f:
                f.write(bytes([0, 0, 8, 3]) + np.array([n, 28, 28], '>i4').tobytes() + x.tobytes())
            with open(os.path.join(d, f'{prefix}-labels-idx1-ubyte'), 'wb') as f:
                f.write(bytes([0, 0, 8, 1]) + np.array([n], '>i4').tobytes() + y.tobytes())


class TestJobLists(unittest.TestCase):
    def lines(self, path):
        return [l.strip() for l in open(os.path.join(ROOT, path)) if l.strip() and not l.startswith('#')]

    def test_job_lines_are_portable_and_use_registered_optimizers(self):
        for path in JOBS:
            lines = self.lines(path)
            self.assertTrue(lines, path)
            for line in lines:
                marker, cmd = line.split(' ', 1)
                self.assertRegex(marker, r'^\./(final_v3|abl_v3|wave_p1)/_[\w.]+\.json$')
                for tok in shlex.split(line):
                    self.assertFalse(tok.startswith('/') or tok.startswith('~'), f'absolute path in {path}: {tok}')
                self.assertIn(' python experiments/run_unscramble_multi.py ', f' {cmd} ')
                self.assertTrue(cmd.endswith(f'> {marker}'))
                args = shlex.split(cmd.split(' && ')[1])
                self.assertEqual(args[args.index('--epochs') + 1], '2000')
                for spec in args[args.index('--configs') + 1].split(','):
                    self.assertIn(spec.split(':')[0], bkopt.METHODS, spec)

    def test_final_job_list_covers_every_cell_of_the_main_table(self):
        cells = set()
        for line in self.lines(JOBS[0]):
            args = shlex.split(line.split(' && ')[1])
            if args[args.index('--out_dir') + 1] != R.SRC:
                continue
            d, g = args[args.index('--data') + 1], int(args[args.index('--grid') + 1])
            specs = args[args.index('--configs') + 1].split(',')
            self.assertEqual(len(specs), 4)                                   # four step sizes per method
            self.assertTrue(all(':hard_from=%d' % R.HARD_FROM in s for s in specs))
            cells |= {(d, g, s.split(':')[0]) for s in specs}
        want = {(d, g, R.RUN_NAME.get(m, m)) for d, g in R.SETTINGS for m in R.METHODS}
        self.assertEqual(cells, want)


class TestResultTables(unittest.TestCase):
    def test_tables_are_generated_from_the_result_files(self):
        if not os.path.isdir(os.path.join(ROOT, 'results', R.SRC)):
            self.skipTest('results/final_v3 is not available')
        out = run([os.path.join(ROOT, 'scripts', 'summarize_results.py'), '--markdown'], ROOT)
        blocks = dict(re.findall(BLOCK, out, re.S))
        rows = re.findall(r'<tr><td>.*?</tr>', blocks['MAIN'])                 # main table: HTML, two phases
        self.assertEqual(len(rows), 2 + len(R.METHODS) + 1)                  # references, methods, gain
        for row in rows:
            cells = re.findall(r'<td align="right">(.*?)</td>', row)
            self.assertEqual(len(cells), 2 * len(R.LARGE))                    # two phases, three settings
            for c in cells:
                self.assertRegex(c, r'^(<ins>)?(<b>)?([+−±-]?\d+\.\d|running|diverged)(</b>)?(</ins>)?$')
        rows = blocks['SMALL'].splitlines()[2:]                              # settings with n = 64: Markdown
        self.assertEqual(len(rows), 2 + len(R.METHODS) + 1)
        for row in rows:
            cells = [c.strip() for c in row.strip().strip('|').split('|')][1:]
            self.assertEqual(len(cells), len(R.SETTINGS) - len(R.LARGE))
            for c in cells:
                self.assertRegex(c, r'^(\*\*)?([+−±-]?\d+\.\d|running|diverged)(\*\*)?$')
        text = run([os.path.join(ROOT, 'scripts', 'summarize_results.py')], ROOT)
        self.assertIn('method-phase-setting cells complete', text)


class TestReadme(unittest.TestCase):
    def test_quick_start_example_runs(self):
        p = os.path.join(ROOT, 'README.md')
        if not os.path.exists(p):
            self.skipTest('README.md is not built')
        text = open(p, encoding='utf-8').read()
        code = re.search(r'^## Quick start\n.*?```python\n(.*?)```', text, re.S | re.M).group(1)
        tmp = tempfile.mkdtemp()
        try:
            script = os.path.join(tmp, 'quick_start.py')
            open(script, 'w').write(f'import sys\nsys.path.insert(0, {os.path.join(ROOT, "src")!r})\n'
                                    'import torch\ntorch.manual_seed(0)\n' + code)
            out = run([script], tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        rounded, optimal = [float(x) for x in re.findall(r'cost (\S+)', out)]
        self.assertGreaterEqual(rounded, optimal - 1e-9)
        self.assertAlmostEqual(rounded, optimal, places=9)


class TestRunners(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()

    def folder(self, name):
        """An empty working folder with the synthetic dataset in data/."""
        cwd = os.path.join(self.tmp, name)
        fake_mnist(os.path.join(cwd, 'data'))
        return cwd

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_runner_short_run_is_read_by_the_selection_rule(self):
        cwd = self.folder('v3')
        run([os.path.join(ROOT, 'experiments', 'run_unscramble_multi.py'), '--data', 'mnist', '--grid', '7',
             '--epochs', '3', '--eval_every', '1', '--nfit', '128', '--nval', '64', '--bs', '64', '--chunk', '2',
             '--threads', '2', '--prune_at', '2', '--keep', '1', '--device', 'cpu', '--out_dir', 'final_v3',
             '--configs', 'ours_nomom:0.3:hard_from=2,ours_nomom:3:hard_from=2,md:30:hard_from=2,identity:0,oracle:0'],
            cwd)
        self.assertTrue(os.path.exists(os.path.join(cwd, 'checkpoints', 'cnn_mnist.pt')))     # default --ckpt
        files = sorted(os.listdir(os.path.join(cwd, 'final_v3')))
        self.assertEqual(len(files), 5, files)
        for f in files:
            r = json.load(open(os.path.join(cwd, 'final_v3', f)))
            self.assertTrue(r['done'])
            self.assertEqual((r['args']['root'], r['args']['ckpt']), ('data', 'checkpoints'))
        self.assertEqual(sum(bool(json.load(open(os.path.join(cwd, 'final_v3', f))).get('pruned')) for f in files), 1)
        saved = (R.RAW, R.SRC, R.HARD_FROM)
        R.RAW, R.SRC, R.HARD_FROM = cwd, 'final_v3', 2
        try:
            x = R.best('ours', 'mnist', 7)
            self.assertIsNotNone(x)
            self.assertEqual(R.progress('ours', 'mnist', 7), 'done')
            self.assertEqual(R.progress('md', 'mnist', 7), 'done')
            self.assertTrue(0.0 <= x['test'] <= 100.0 and x['epoch'] in (1, 2, 3))
        finally:
            R.RAW, R.SRC, R.HARD_FROM = saved

    def test_legacy_runners_run_with_the_package(self):
        cwd = self.folder('legacy')
        common = ['--epochs', '2', '--nfit', '128', '--nval', '64', '--bs', '64', '--device', 'cpu',
                  '--state_dtype', 'float64', '--threads', '2']
        run([os.path.join(ROOT, 'experiments', 'legacy', 'run_unscramble.py'), '--data', 'mnist', '--grid', '7',
             '--method', 'ours_nomom', '--lr', '0.3', '--cnn_epochs', '1', '--out', 'uns.json'] + common, cwd)
        run([os.path.join(ROOT, 'experiments', 'legacy', 'run_rebasin.py'), '--data', 'mnist', '--width', '16',
             '--method', 'ours', '--lr', '0.03', '--train_epochs', '1', '--eval_every', '1', '--out', 'rb.json'] + common,
            cwd)
        for f in ['uns.json', 'rb.json']:
            r = json.load(open(os.path.join(cwd, f)))
            self.assertTrue(r['done'])
            self.assertFalse(r['diverged'])


if __name__ == '__main__':
    unittest.main()
