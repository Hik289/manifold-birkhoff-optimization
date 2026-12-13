<div align="center">
  <h1>ROAM: Adaptive Optimization of Couplings<br>in Odds-Ratio Coordinates</h1>
  <p><b>ROAM</b> (<b>R</b>educed-cost <b>O</b>dds-ratio <b>A</b>daptive <b>M</b>oments) is an adaptive optimizer<br>for transport plans and doubly stochastic matrices. Official PyTorch implementation.</p>
  <p>
    <a href="pyproject.toml"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&amp;logoColor=white"></a>
    <a href="https://pytorch.org"><img alt="PyTorch 2.0+" src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&amp;logoColor=white"></a>
    <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-2EA44F"></a>
  </p>
  <p>
    <a href="#method">Method</a> &nbsp;·&nbsp;
    <a href="#installation">Installation</a> &nbsp;·&nbsp;
    <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
    <a href="#results">Results</a> &nbsp;·&nbsp;
    <a href="#reproducing-the-experiments">Reproduction</a> &nbsp;·&nbsp;
    <a href="#citation">Citation</a>
  </p>
</div>

<p align="center">
  <img src="assets/fig1_roam_overview.png" width="80%" alt="One step of ROAM, Figure 1 of the paper, in two coordinate systems. (a) Odds-ratio coordinates: the ROAM step in the tangent space T, Theta_{t+1} = C(Theta_t - eta_t u_t), is a straight segment from Theta_t to Theta_{t+1}. (b) Transport polytope: the Sinkhorn chart Phi = S o exp maps it to an exact dual geodesic in U(a, b) from X_t to X_{t+1} = S(X_t entrywise times exp(-eta_t u_t)), and the grid lines of the chart become curves that end at the vertices. The polytope is drawn for 2 x 3 couplings with uniform marginals.">
  <br>
  <sub><b>One ROAM step in two coordinate systems.</b> (a) In odds-ratio coordinates the step is a straight segment.<br>(b) The Sinkhorn chart maps it to an exact dual geodesic in the polytope, sketched for 2&nbsp;×&nbsp;3 couplings.</sub>
</p>

## Overview

Doubly stochastic matrices and transport plans relax permutations in permutation learning, model merging and graph
matching. They are usually trained through the logits of a Sinkhorn layer, but the gradient of a logit carries the
factor $X_{ij}$ and fades near the permutations, where the solutions lie.

ROAM optimizes the coupling itself, in odds-ratio coordinates, the natural coordinates of a contingency table with
fixed margins. In these coordinates the transport polytope with its Fisher metric is dually flat, so ROAM keeps its
adaptive moments as plain matrices that need no transport. At each step it removes the row and column effects of the
gradient by a centring weighted by $X$ (the Fisher gauge), which leaves the reduced costs, normalizes these with its
moments, and moves along an exact geodesic computed by a few warm-started Sinkhorn sweeps.

- **Cheap steps.** A step costs about as much as a step of mirror descent: a fixed number of passes over the
  $m\times n$ entries, with no linear solve and no backpropagation through Sinkhorn.
- **Feasible, bounded steps.** Every iterate keeps the prescribed margins, and each step changes every odds ratio by a
  bounded factor.
- **Convergence.** ROAM reaches stationarity on stochastic nonconvex objectives, and on linear costs it approaches the
  optimal permutation at a rate that does not depend on the scale of the cost.
- **Accuracy.** In recovering latent patch permutations, the relaxed solutions of ROAM are the most accurate on two of
  the three large problems.

## Method

ROAM optimizes over the couplings with positive margins $a\in\mathbb R^m$ and $b\in\mathbb R^n$ of equal sum,

```math
\mathcal U(a,b)=\{X\in\mathbb R^{m\times n}:\ X>0,\ X\mathbf 1=a,\ X^\top\mathbf 1=b\},\qquad g_X(U,V)=\sum_{ij}\frac{U_{ij}V_{ij}}{X_{ij}},
```

with the Fisher metric $g$. For $a=b=\mathbf 1$ these are the doubly stochastic matrices, the usual relaxation of
permutations; a learned $X$ is rounded to a permutation by the Hungarian method.

<p align="center">
  <img src="assets/fig_roam_step.png" width="88%" alt="One ROAM step on the Fisher embedding iota(X) = 2 sqrt(X), drawn as a curved surface above the flat odds-ratio chart. (a) Fisher gauge: the embedded gradient A_t splits into its tangent part T_t and a normal part N_t. (b) Adaptive moments: in the odds-ratio chart the step Delta Theta_t = -eta_t C(u_t), with u_t = m_hat_t / (sqrt(v_hat_t) + eps), is a straight segment from Theta_t to Theta_{t+1}; the momentum direction is dashed. (c) Dual step: the Sinkhorn chart Phi(Theta) = S(exp Theta) maps the segment to the dual geodesic (orange) from iota(X_t) to iota(X_{t+1}), which Sinkhorn sweeps reach by alternating between the row and column constraints.">
  <br>
  <sub><b>A ROAM step on the Fisher embedding.</b> (a) The Fisher gauge keeps the tangent part of the embedded gradient.<br>(b) The second moment turns the momentum (dashed) into a straight step in the flat odds-ratio chart.<br>(c) The chart maps this step to the dual geodesic (orange), whose endpoint a few Sinkhorn sweeps reach.</sub>
</p>

**Odds-ratio chart.** Every $X\in\mathcal U(a,b)$ is the Sinkhorn scaling $X=S(\exp\Theta)$ of a unique matrix
$\Theta$ with zero row and column sums. $\Theta$ carries the log odds ratios $\log(X_{ij}X_{kl}/(X_{il}X_{kj}))$ of
$X$, which Sinkhorn scaling leaves unchanged. The chart is global and dually flat: the adaptive moments are plain
matrices, and a straight step in $\Theta$ is an exact geodesic of the dual connection.

**Fisher gauge.** A Euclidean gradient $G=\nabla f(X)$ is defined only up to row and column offsets $\alpha\oplus\beta$.
ROAM fixes them by a least-squares fit of row and column effects with cell weights $X_{ij}$:

```math
\widehat G=G-\alpha\oplus\beta,\qquad (X\odot\widehat G)\,\mathbf 1=0,\qquad (X\odot\widehat G)^\top\mathbf 1=0 .
```

Then $X\odot\widehat G$ is the Riemannian gradient, and for a linear loss near a permutation $\widehat G$ is the matrix
of reduced costs of the assignment problem.

**One step.** Given the Euclidean gradient $G_t$ at $X_t$,

```math
\begin{aligned}
\widehat G_t&=G_t-\alpha_t\oplus\beta_t, &&\text{Fisher gauge: three warm-started centring sweeps,}\\
m_t&=\beta_1m_{t-1}+(1-\beta_1)\,\widehat G_t, &&\text{first moment, no transport,}\\
v_t&=\beta_2v_{t-1}+(1-\beta_2)\,\widehat G_t\odot\widehat G_t, &&\text{second moment, no transport,}\\
\Theta_{t+1}&=\mathsf C\big(\Theta_t-\eta_t\,\hat m_t\oslash(\sqrt{\hat v_t}+\epsilon)\big), &&\text{step in the chart,}\\
X_{t+1}&=S(\exp\Theta_{t+1}), &&\text{ten warm-started Sinkhorn sweeps,}
\end{aligned}
```

where $\hat m_t,\hat v_t$ are the bias-corrected moments and $\mathsf C$ removes the row and column means. The defaults
are those of the paper: $\beta_1=0$, $\beta_2=0.999$ and $\epsilon=10^{-8}$.

## Installation

```bash
git clone https://github.com/Hik289/manifold-birkhoff-optimization.git
cd manifold-birkhoff-optimization
python -m pip install -e ".[experiments,dev]"
```

The optimizer needs only PyTorch. The package also installs NumPy and SciPy, which the examples use, and the extras
`experiments` and `dev` add torchvision and pytest; `requirements.txt` lists the same packages.

## Quick start

A random linear assignment problem, solved over the doubly stochastic matrices and rounded to a permutation:

```python
import torch
from scipy.optimize import linear_sum_assignment
from roam import ROAM

torch.set_default_dtype(torch.float64)
n = 50
C = torch.rand(n, n)                                # random assignment costs
opt = ROAM(torch.ones(n), torch.ones(n), lr=0.1)    # margins a = b = 1

for step in range(1000):
    X = opt.X().clone().requires_grad_(True)
    (C * X).sum().backward()                        # any differentiable loss of X
    opt.step(X.grad)                                # its Euclidean gradient

row, col = linear_sum_assignment(-opt.X().numpy())  # round X (Hungarian method)
best = linear_sum_assignment(C.numpy())
print('rounded cost', C[row, col].sum().item(), 'optimal cost', C[best].sum().item())
```

`ROAM(a, b, lr)` accepts any positive margins with equal sums and keeps its state in the dtype and on the device of
`a` and `b`. `opt.X()` is the current coupling, and `opt.step(G)` takes any Euclidean gradient at `opt.X()`; the
Fisher gauge is fixed inside.

**Baselines.** `roam.make(name, a, b, lr=..., **kw)` builds every optimizer of the experiments by its registry name,
with the same interface. The experiments pass `sink_iters=10, sink_tol=1e-9` to every method and keep all optimizer
states in double precision.

| `name` | Method |
| :-- | :-- |
| `ours_nomom` | ROAM as run in the experiments; `ROAM(a, b, lr)` makes the same updates |
| `proj_adam` | Projected Adam: Adam on $X$, Euclidean projection onto the polytope by Dykstra's algorithm |
| `radam` | Riemannian Adam: Fisher metric, scalar second moment, projection transport, Sinkhorn retraction |
| `md` | Mirror descent: $X\leftarrow S(X\odot e^{-\eta G})$ |
| `mdm` | Mirror descent with momentum in the dual coordinates |
| `logit_adam_k20` | Sinkhorn logits, unrolled: Adam on logits $W$, gradient through 20 Sinkhorn sweeps from scratch |
| `gumbel_sinkhorn` | Gumbel–Sinkhorn: the same with fresh Gumbel noise on the logits; the loss is evaluated at `opt.forward_X()` |
| `logit_adam` | Sinkhorn logits, implicit: Adam on logits with the exact implicit gradient $X\odot\widehat G$ |

<details>
<summary><b>Ablation variants</b></summary>

`ours` (momentum $\beta_1=0.9$ in the chart), `ours_rgm` (re-gauged momentum), `ours_uniform` (uniform gauge),
`ours_target` (centring with the target margins), `ours_exact` (Fisher gauge by an exact linear solve), `ours_fact`
(factored second moment) and `eradam` (scalar second moment). The job list passes `beta1=0` to the variants that keep
$\beta_1=0$. It also holds two jobs of an earlier exact solve (`ours_exactgauge`, which divides by the target margins)
that were stopped early and are not reported.

</details>

## Results

### Recovering latent patch permutations

A convolutional classifier is trained on clean images and frozen. Every image is cut into $n$ patches and shuffled by
one hidden permutation, and each optimizer learns a doubly stochastic $X$ that reorders the patches before the
classifier, from the classification loss alone. Every method runs for 2000 epochs from the barycentre: on the relaxed
loss $f(X_t)$ up to epoch 999, then on the loss of the Hungarian rounding of $X_t$ with the straight-through gradient.
Each method has four step sizes, successive halving keeps two at epoch 300, and the rounded permutation is evaluated
every 50 epochs.

Test accuracy (%) of the rounded permutation at the evaluation with the best validation accuracy, within the relaxed
phase (left), the objective of the theory, and within the whole run (right). **Bold**: best method;
<ins>underlined</ins>: best baseline; last row: ROAM minus the best baseline. Every configuration is run once.

<table>
<thead>
<tr><th rowspan="2" align="left">Method</th><th colspan="3">Relaxed phase (epochs 1–999)</th><th colspan="3">Whole run (epochs 1–2000)</th></tr>
<tr><th>F&#8209;MNIST<br><sub>n&nbsp;=&nbsp;196</sub></th><th>MNIST<br><sub>n&nbsp;=&nbsp;196</sub></th><th>CIFAR&#8209;10<br><sub>n&nbsp;=&nbsp;256</sub></th><th>F&#8209;MNIST<br><sub>n&nbsp;=&nbsp;196</sub></th><th>MNIST<br><sub>n&nbsp;=&nbsp;196</sub></th><th>CIFAR&#8209;10<br><sub>n&nbsp;=&nbsp;256</sub></th></tr>
</thead>
<tbody>
<tr><td><i>Shuffled images</i></td><td align="right">14.9</td><td align="right">12.3</td><td align="right">18.3</td><td align="right">14.9</td><td align="right">12.3</td><td align="right">18.3</td></tr>
<tr><td><i>True permutation</i></td><td align="right">92.0</td><td align="right">99.2</td><td align="right">86.5</td><td align="right">92.0</td><td align="right">99.2</td><td align="right">86.5</td></tr>
<tr><td>Projected Adam</td><td align="right">41.0</td><td align="right">33.1</td><td align="right"><ins>60.3</ins></td><td align="right">58.4</td><td align="right"><ins><b>43.2</b></ins></td><td align="right"><ins>60.3</ins></td></tr>
<tr><td>Riemannian Adam</td><td align="right">23.6</td><td align="right">24.9</td><td align="right">24.1</td><td align="right">61.4</td><td align="right">24.9</td><td align="right">31.8</td></tr>
<tr><td>Mirror descent</td><td align="right"><ins>58.2</ins></td><td align="right">36.6</td><td align="right">48.4</td><td align="right">63.6</td><td align="right">38.0</td><td align="right">50.5</td></tr>
<tr><td>Mirror descent + momentum</td><td align="right">55.9</td><td align="right"><ins><b>42.7</b></ins></td><td align="right">55.7</td><td align="right">63.5</td><td align="right">42.7</td><td align="right">59.9</td></tr>
<tr><td>Sinkhorn logits, unrolled</td><td align="right">45.4</td><td align="right">28.0</td><td align="right">52.7</td><td align="right">48.7</td><td align="right">31.6</td><td align="right">54.4</td></tr>
<tr><td>Gumbel–Sinkhorn</td><td align="right">50.5</td><td align="right">32.6</td><td align="right">47.0</td><td align="right"><ins><b>68.5</b></ins></td><td align="right">42.2</td><td align="right">47.8</td></tr>
<tr><td>Sinkhorn logits, implicit</td><td align="right">41.2</td><td align="right">27.4</td><td align="right">57.0</td><td align="right">63.5</td><td align="right">38.8</td><td align="right">57.0</td></tr>
<tr><td><b>ROAM (ours)</b></td><td align="right"><b>65.8</b></td><td align="right">33.9</td><td align="right"><b>61.5</b></td><td align="right">67.2</td><td align="right">37.5</td><td align="right"><b>61.5</b></td></tr>
<tr><td><i>Gain over the best baseline</i></td><td align="right">+7.7</td><td align="right">−8.8</td><td align="right">+1.2</td><td align="right">−1.3</td><td align="right">−5.6</td><td align="right">+1.2</td></tr>
</tbody>
</table>

On the relaxed loss, the objective of the theory, ROAM is the most accurate method on F-MNIST and CIFAR-10. The
straight-through phase repairs the rounding of blended solutions and narrows the differences. MNIST is the exception:
its patches are mostly blank and interchangeable, so no method rounds well.

<details>
<summary><b>Settings with 64 patches</b> (whole run, same protocol)</summary>

These problems are small enough that several methods find the hidden permutation exactly; their accuracy then equals
that of the true permutation.

| Method | CIFAR-10<br>n = 64 | CIFAR-100<br>n = 64 | SVHN<br>n = 64 |
|:--|--:|--:|--:|
| *Shuffled images* | 16.3 | 5.4 | 11.2 |
| *True permutation* | 86.5 | 60.4 | 93.6 |
| Projected Adam | 84.5 | **60.4** | 90.7 |
| Riemannian Adam | 78.8 | 48.5 | **93.0** |
| Mirror descent | 86.4 | 58.7 | 87.3 |
| Mirror descent + momentum | 84.7 | **60.4** | 89.1 |
| Sinkhorn logits, unrolled | **86.5** | 58.3 | 91.0 |
| Gumbel–Sinkhorn | **86.5** | **60.4** | 82.6 |
| Sinkhorn logits, implicit | **86.5** | 59.0 | 91.2 |
| **ROAM (ours)** | **86.5** | **60.4** | 91.6 |
| *Gain over the best baseline* | ±0.0 | ±0.0 | −1.4 |

</details>

<details>
<summary><b>Ablations</b> (one component changed at a time)</summary>

Each row changes one component of ROAM on F-MNIST and CIFAR-10, at the two step sizes that the full method keeps
after successive halving; every cell is selected as in the main table (results in `results/abl_v3`, `results/wave_p1`
and `results/final_v3`).

| Changed component | Variant | F-MNIST<br>n = 196 | CIFAR-10<br>n = 256 |
|:--|:--|--:|--:|
| — | **ROAM (full)** | 67.2 | 61.5 |
| Gauge | uniform gauge | 67.6 | 63.1 |
| Gauge | target marginals in centring | 44.0 | 58.5 |
| Gauge | exact Fisher gauge | 57.0 | 57.3 |
| Moments | momentum β<sub>1</sub> = 0.9 in the chart | 63.3 | 56.5 |
| Moments | re-gauged momentum β<sub>1</sub> = 0.9 | 65.6 | 52.0 |
| Moments | factored second moment | 66.0 | 68.6 |
| Moments | scalar second moment | 63.9 | 64.3 |
| Protocol | relaxed loss only | 67.1 | 62.1 |
| Protocol | straight-through from the start | 69.8 | 31.9 |
| Closest baseline: Sinkhorn logits, implicit | β<sub>1</sub> = 0.9 | 63.5 | 57.0 |
| Closest baseline: Sinkhorn logits, implicit | β<sub>1</sub> = 0 | 63.6 | 47.9 |

</details>

All tables are generated by `scripts/summarize_results.py` from the result files in `results/`, with the selection
rule of the paper in `scripts/results_v3.py`; the reference rows are the runs of `results/final_v3/ref`.

<p align="center">
  <img src="assets/fig_curves_v3.png" width="100%" alt="Four line plots against the training epoch. Panels a to c: on F-MNIST and MNIST with 196 patches and on CIFAR-10 with 256 patches, the test accuracy of the rounded permutation at the evaluation with the best validation accuracy up to each epoch, one line per method, the straight-through half of training shaded and a dashed line at the accuracy of the true permutation. Panel d: sharpness on F-MNIST, the mean over rows of the largest entry of X.">
  <br>
  <sub><b>Training on the three large problems.</b> (a–c) Test accuracy at the best validation checkpoint so far;<br>straight-through phase shaded, true permutation dashed. (d) Sharpness, the mean row maximum of X.</sub>
</p>

### Checks of the theory

On problems with known answers, the measured constants match the predicted ones.

<p align="center">
  <img src="assets/fig_theory.png" width="100%" alt="Four panels: (a) assignment gap of the rounded iterate on random linear assignment problems for Adam in the uniform gauge, mirror descent, Sinkhorn logits and ROAM in the Fisher gauge; (b) largest entrywise log-change per step of Riemannian Adam at two step sizes and of ROAM on a quadratic assignment problem, with the proven bound as a dashed line; (c) mass of the iterates off the optimal permutation for mirror descent, Adam on Sinkhorn logits with two momentum values, and ROAM; (d) the same for mirror descent and ROAM with the costs multiplied by c.">
  <br>
  <sub><b>Numerical checks of the theory.</b> (a) Normalized steps fail in the uniform gauge, not in the Fisher gauge.<br>(b) The largest log-change of an entry per step stays below the bound. (c) Mass of the iterates off the optimum.<br>(d) The same with the costs scaled by c: the rate of mirror descent depends on c, that of ROAM does not.</sub>
</p>

<details>
<summary><b>Geometry of the polytope</b></summary>

<p align="center">
  <img src="assets/fig_geometry.png" width="100%" alt="Two panels with log-scale vertical axes: (a) the largest and smallest sectional curvature over random tangent planes at random points of the polytope against the spectral gap, with the two proven bounds as lines; (b) the error of the Fisher gauge per alternating centring sweep for three matrices, with lines at the predicted rate sigma_2 squared.">
  <br>
  <sub>(a) Extreme sectional curvatures over random planes against the spectral gap, with the proven bounds.<br>(b) Error of the Fisher gauge per centring sweep for three matrices, with the predicted rate σ₂(X)².</sub>
</p>

</details>

## Reproducing the experiments

All commands run from the repository root.

```bash
python experiments/download_data.py    # five image datasets, under data/
bash scripts/quick_start.sh            # smoke run: two optimizers, 20 epochs
bash scripts/reproduce_paper.sh 0,1    # reference runs, then all jobs on GPUs 0 and 1
```

**Jobs.** [`experiments/jobs_final_v3.txt`](experiments/jobs_final_v3.txt) is the exact list of the final runs, one
line `<marker.json> <command>` per setting and method. Each command runs
[`experiments/run_unscramble_multi.py`](experiments/run_unscramble_multi.py), which optimizes the four step sizes of a
method side by side on the same mini-batches, applies the successive halving, and writes one result file per
configuration into `final_v3/` (ablations: `abl_v3/`, and `wave_p1/` from
[`experiments/jobs_relaxed_only.txt`](experiments/jobs_relaxed_only.txt)). `scripts/reproduce_paper.sh` first runs the
reference configurations of every setting into `final_v3/ref/`, which also trains and caches the classifiers.

**Queue.** [`experiments/loadqueue.py`](experiments/loadqueue.py) starts the jobs of a list while the machine has
room, each on the listed GPU with the least memory in use, and skips the jobs that are done or started, so it can be
restarted after an interruption:

```bash
mkdir -p final_v3 abl_v3 wave_p1
python experiments/loadqueue.py experiments/jobs_final_v3.txt --gpus 0,1
python experiments/loadqueue.py experiments/jobs_relaxed_only.txt --gpus 0,1
```

**Tables.** Copy the result files of finished runs (not the `_*.json` markers) into `results/` and regenerate the
tables:

```bash
for d in final_v3 final_v3/ref abl_v3 wave_p1; do
  mkdir -p results/$d; cp $d/[!_]*.json results/$d/ 2>/dev/null
done
python scripts/summarize_results.py    # with --results . it reads the runs in place
```

**Protocol.** Every configuration is run once. All configurations of a setting see the same mini-batches, every
optimizer state is kept in double precision, and step sizes and checkpoints are selected on the validation split; the
test split is used for nothing else. Datasets and trained classifiers are not tracked: `experiments/download_data.py`
and the first run on each dataset recreate them.

The runners of the earlier protocol are in [`experiments/legacy/`](experiments/legacy)
(`bash scripts/reproduce_legacy.sh`). The dataset layout is described in
[`data/DATA_INSTRUCTIONS.md`](data/DATA_INSTRUCTIONS.md), and the environment, smoke checks and paper-scale entry
points in [`docs/ARTIFACT.md`](docs/ARTIFACT.md).

## Tests

```bash
python -m pytest tests -q
```

The tests check that

- `ROAM` has the defaults of the paper and makes the same updates as the registry entry `ours_nomom`;
- the iterates stay positive and keep the prescribed margins;
- the reduced gradient is balanced and does not depend on the representative of the gradient;
- alternating weighted centring meets the error bound $\sigma_2(X)^{2k-1}$ after $k$ sweeps;
- a dual step changes every log odds ratio by exactly the step in the chart;
- on the 3×3 costs of the paper, the uniform gauge converges to the wrong permutation and the Fisher gauge to the
  optimal one;
- the quick-start example runs, the job lists hold no machine-specific path, and the runners complete short runs on a
  synthetic dataset.

## Repository layout

```text
.
├── src/roam/
│   ├── __init__.py               # ROAM and the public API
│   └── bkopt.py                  # optimizers, Sinkhorn scaling, Fisher gauge, make()
├── experiments/
│   ├── run_unscramble_multi.py   # runner: all step sizes of a method in one process
│   ├── jobs_final_v3.txt         # exact job list of the final runs and ablations
│   ├── jobs_relaxed_only.txt     # the "relaxed loss only" ablation
│   ├── loadqueue.py              # load-aware job queue
│   ├── download_data.py          # the five datasets, through torchvision
│   └── legacy/                   # earlier protocol, one configuration per process
├── results/                      # final_v3 (with ref/), abl_v3 and wave_p1
├── scripts/                      # result summary, selection rule, reproduction
├── tests/
├── data/DATA_INSTRUCTIONS.md
├── docs/ARTIFACT.md
├── assets/                       # figures of this README
├── pyproject.toml
└── requirements.txt
```

## Citation

```bibtex
@misc{roam2026,
  title        = {ROAM: Adaptive Optimization of Couplings in Odds-Ratio Coordinates},
  author       = {{ROAM Contributors}},
  year         = {2026},
  howpublished = {GitHub},
  url          = {https://github.com/Hik289/manifold-birkhoff-optimization}
}
```

## License

This repository is released under the MIT License; see [`LICENSE`](LICENSE).
