<div align="center">
  <h1>OddsAdam: Adaptive Optimization of Couplings in Odds-Ratio Coordinates</h1>
  <p>
    <a href="pyproject.toml"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB.svg?logo=python&logoColor=white"></a>
    <a href="https://pytorch.org"><img alt="PyTorch 2.0+" src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?logo=pytorch&logoColor=white"></a>
    <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-green.svg"></a>
    <a href="https://github.com/Hik289/manifold-birkhoff-optimization/actions/workflows/checks.yml"><img alt="Checks" src="https://github.com/Hik289/manifold-birkhoff-optimization/actions/workflows/checks.yml/badge.svg"></a>
    <a href="docs/ARTIFACT.md"><img alt="Artifact notes" src="https://img.shields.io/badge/Artifact-notes-8E44E8.svg"></a>
  </p>
  <p>Official code for OddsAdam, an adaptive optimizer for couplings: transport plans and doubly stochastic matrices.</p>
  <p align="center">
    <a href="#-method"><b>Method</b></a> &nbsp;·&nbsp;
    <a href="#-installation"><b>Installation</b></a> &nbsp;·&nbsp;
    <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp;
    <a href="#-results"><b>Results</b></a> &nbsp;·&nbsp;
    <a href="#-reproducing-experiments"><b>Reproducing Experiments</b></a> &nbsp;·&nbsp;
    <a href="#-citation"><b>Citation</b></a>
  </p>
</div>

> A coupling with margins $a$ and $b$ is a two-way contingency table. OddsAdam updates its odds ratios: it keeps the
> table in log-linear coordinates, centres every gradient by a weighted least-squares fit of row and column effects
> (the Fisher gauge), runs Adam on the residuals with its moments in this flat chart, and restores the margins by
> iterative proportional fitting, that is, by warm-started Sinkhorn sweeps. Every iterate is a positive table with
> the prescribed margins, up to the tolerance of the sweeps, whatever the step size.

<p align="center">
  <img src="assets/overview_flow.png" width="96%" alt="One OddsAdam step in five panels: the iterate X is kept in Sinkhorn coordinates Theta, the raw Euclidean gradient G is defined up to row and column offsets, the Fisher gauge subtracts alpha plus beta to give the reduced gradient, Adam's moments m and v are kept in the flat chart, and a dual step returns the next coupling; an arrow loops back for the next iteration. Bottom row: on a 3 x 3 assignment cost the uniform gauge ends at a wrong permutation while the Fisher gauge ends at the optimal one; dual steps stay inside the Birkhoff polytope while a Euclidean step leaves it; bars of the time of one step for each optimizer.">
</p>

## 📌 At A Glance

| Question | Answer |
| :-- | :-- |
| **Problem** | Minimize a differentiable loss over couplings $X\in\mathcal U(a,b)$: contingency tables with fixed margins, doubly stochastic matrices for $a=b=\mathbf 1$. |
| **Method** | Adam on the Fisher-gauge reduced gradient in odds-ratio (Sinkhorn) coordinates, with moments kept in the flat chart and dual steps computed by warm-started Sinkhorn sweeps. |
| **Package** | `from oddsadam import OddsAdam`; every baseline of the paper through `oddsadam.make(name, a, b, ...)`. |
| **Experiments** | Recovering latent patch permutations for frozen classifiers: one runner, the exact job list of the final runs, a load-aware queue. |
| **Fast validation** | `python -m pytest tests -q` |
| **Paper-scale reproduction** | `bash scripts/reproduce_paper.sh`, then `bash scripts/reproduce_figures.sh` |

## 🧩 Method

**The problem.** The variable is a coupling with positive margins $a\in\mathbb R^m$ and $b\in\mathbb R^n$ of equal sum
$s$:

```math
\mathcal U(a,b)=\{X\in\mathbb R^{m\times n}:\ X>0,\ X\mathbf 1=a,\ X^\top\mathbf 1=b\}.
```

Read statistically, $X$ is a two-way contingency table whose row and column margins are fixed. For $a=b=\mathbf 1$ it
is a doubly stochastic matrix, the usual relaxation of a permutation; the vertices of the polytope are then the
permutation matrices, and a learned $X$ is rounded to a permutation by the Hungarian method.

**Odds-ratio coordinates.** Every table in $\mathcal U(a,b)$ follows the saturated log-linear model

```math
\log X_{ij}=\mu+\alpha_i+\beta_j+\Theta_{ij},\qquad \Theta\mathbf 1=0,\quad \Theta^\top\mathbf 1=0 .
```

The interaction terms $\Theta$ are the Sinkhorn coordinates of $X$: $\Theta_{ij}$ is the average of the log odds
ratios $\log\big(X_{ij}X_{kl}/(X_{il}X_{kj})\big)$ of cell $(i,j)$ against all cells $(k,l)$, and $X=S(\exp\Theta)$,
where Sinkhorn scaling $S$ is iterative proportional fitting: it fits the margins and keeps every odds ratio. The
Fisher metric $g_X(U,V)=\sum_{ij}U_{ij}V_{ij}/X_{ij}$ is, up to the factor $s$, the Fisher information of the cell
probabilities $X/s$, and in these coordinates its dual connection is flat: Adam's moments can be stored as plain
matrices without any transport, and a step in $\Theta$ is an exact geodesic of the dual connection.

**The Fisher gauge.** A Euclidean gradient $G=\nabla f(X)$ is defined only up to row and column effects
$\alpha\oplus\beta$, with entries $\alpha_i+\beta_j$, because such offsets change the loss along no direction that
keeps the margins. The Fisher gauge fixes them by a weighted least-squares fit of row and column main effects to $G$
with cell weights $X_{ij}$; the reduced gradient is the matrix of weighted residuals,

```math
\widehat G=G-\alpha\oplus\beta,\qquad \sum_j X_{ij}\widehat G_{ij}=0\ \ \text{for every } i,\qquad \sum_i X_{ij}\widehat G_{ij}=0\ \ \text{for every } j .
```

These are the normal equations of the fit. $X\odot\widehat G$ is the Riemannian gradient, and for a linear loss
$\langle C,X\rangle$ near a permutation, $\widehat G$ is the matrix of reduced costs of the assignment problem.
OddsAdam solves the normal equations approximately, by a few warm-started sweeps of alternating weighted centring
(block Gauss–Seidel), never by a linear solve.

**One step of OddsAdam.** Adam runs on the Fisher-gauge reduced gradient, with its moments kept in the flat chart,
and the dual step is computed by warm-started log-domain Sinkhorn sweeps. Given the Euclidean gradient $G_t$ at $X_t$:

*(i) Reduced gradient (Fisher gauge):*

```math
\widehat G_t=G_t-\alpha\oplus\beta .
```

*(ii) Adam moments in the flat chart:*

```math
\begin{aligned}
m_t&=\beta_1m_{t-1}+(1-\beta_1)\,\widehat G_t, & v_t&=\beta_2v_{t-1}+(1-\beta_2)\,\widehat G_t\odot\widehat G_t,\\
u_t&=\hat m_t\oslash\big(\sqrt{\hat v_t}+\epsilon\big). & &
\end{aligned}
```

*(iii) Dual step and Sinkhorn sweeps:*

```math
\Theta_{t+1}=\mathsf C(\Theta_t-\eta_t u_t),\qquad X_{t+1}=S(\exp\Theta_{t+1}),
```

where $\mathsf C$ removes the row and column means. OddsAdam never transports a moment, never solves a linear system
and never backpropagates through Sinkhorn sweeps, and $X_{t+1}$ lies in $\mathcal U(a,b)$, up to the tolerance of
the sweeps, for every step size. Its defaults are those of the paper: $\beta_1=0$, $\beta_2=0.999$, $\epsilon=10^{-8}$, three warm-started centring sweeps
and ten warm-started log-domain Sinkhorn sweeps per step.

## 💻 Installation

```bash
git clone https://github.com/Hik289/manifold-birkhoff-optimization.git
cd manifold-birkhoff-optimization

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install -r requirements.txt
```

The optimizer itself needs only PyTorch; `pip install -e .` also installs NumPy and SciPy, which the examples use.
The full `requirements.txt` adds Matplotlib, torchvision and pytest for the experiments, figures and tests.

## 🚀 Quick Start

A random linear assignment problem, solved over doubly stochastic matrices and rounded to a permutation:

```python
import torch
from scipy.optimize import linear_sum_assignment
from oddsadam import OddsAdam

torch.set_default_dtype(torch.float64)
n = 50
C = torch.rand(n, n)                                    # costs of a random linear assignment problem
opt = OddsAdam(torch.ones(n), torch.ones(n), lr=0.1)    # margins a = b = 1, start at the barycentre
for step in range(1000):
    X = opt.X().clone().requires_grad_(True)
    (C * X).sum().backward()                            # any differentiable loss of X
    opt.step(X.grad)                                    # any Euclidean gradient: the gauge is fixed inside
row, col = linear_sum_assignment(-opt.X().numpy())      # round X to a permutation (Hungarian method)
print('rounded cost', C[row, col].sum().item(), 'optimal cost', C[linear_sum_assignment(C.numpy())].sum().item())
```

`OddsAdam(a, b, lr)` accepts any positive margins with equal sums and keeps its state in the dtype and on the device
of `a` and `b`. `opt.X()` is the current coupling and `opt.step(G)` takes the Euclidean gradient at `opt.X()`.

**Baselines.** `oddsadam.make(name, a, b, lr=..., **kw)` builds every optimizer of the experiments by its registry
name, with the same interface; keyword arguments go to its constructor. The experiments pass `sink_iters=10,
sink_tol=1e-9` to every method and keep every optimizer state in double precision.

| `name` | Method |
| :-- | :-- |
| `ours_nomom` | OddsAdam as run in the experiments; `OddsAdam(a, b, lr)` performs the same updates |
| `proj_adam` | Projected Adam: Adam on $X$, Euclidean projection onto the polytope by Dykstra's algorithm |
| `radam` | Riemannian Adam: Fisher metric, scalar second moment, projection transport, Sinkhorn retraction |
| `md` | Mirror descent: $X\leftarrow S(X\odot e^{-\eta G})$ |
| `mdm` | Mirror descent + momentum in the dual coordinates |
| `logit_adam_k20` | Sinkhorn logits, unrolled: Adam on logits $W$, gradient through 20 Sinkhorn sweeps unrolled from scratch |
| `gumbel_sinkhorn` | Gumbel–Sinkhorn: the same with fresh Gumbel noise on the logits; the loss is evaluated at `opt.forward_X()` |
| `logit_adam` | Sinkhorn logits, implicit: Adam on logits with the exact implicit gradient $X\odot\widehat G$ |

The ablation variants are `ours` (momentum $\beta_1=0.9$ in the chart), `ours_rgm` (re-gauged momentum),
`ours_uniform` (uniform gauge), `ours_target` (centring with the target margins), `ours_exact` (Fisher gauge by an exact
linear solve), `ours_fact` (factored second moment) and `eradam` (scalar second moment); the job list passes
`beta1=0` to the variants that keep $\beta_1=0$. It also holds two jobs of an earlier exact solve
(`ours_exactgauge`, which divides by the target margins) that were stopped early and are not reported.

## 📊 Results

**Recovering latent patch permutations.** A convolutional classifier is trained on clean images and frozen. Every
image is cut into $n$ patches and shuffled by one hidden permutation, and each optimizer learns a doubly stochastic
$X$ that reorders the patches before the classifier, from the classification loss alone. Every method runs for 2000
epochs from the barycentre: on the relaxed loss $f(X_t)$ up to epoch 999 and, from epoch 1000 on, on the loss of the
Hungarian rounding of $X_t$, with the gradient passed to $X_t$ by the straight-through estimator. Each method has four
step sizes, of which successive halving keeps two at epoch 300, and the rounded permutation is evaluated every 50
epochs.

The table reports the test accuracy (%) of the rounded permutation at the evaluation with the best validation
accuracy, among the evaluations of the relaxed phase (left), the objective of the theory, and among all evaluations
of the run (right). Mean: average over the three problems. **Bold**: best method; <ins>underlined</ins>: best baseline;
last row: OddsAdam minus the best baseline. Every configuration is run once.

<table>
<thead>
<tr><th rowspan="2" align="left">Method</th><th colspan="4">Relaxed phase (epochs 1–999)</th><th colspan="4">Whole run (epochs 1–2000)</th></tr>
<tr><th>F&#8209;MNIST<br><sub>n&nbsp;=&nbsp;196</sub></th><th>MNIST<br><sub>n&nbsp;=&nbsp;196</sub></th><th>CIFAR&#8209;10<br><sub>n&nbsp;=&nbsp;256</sub></th><th>Mean</th><th>F&#8209;MNIST<br><sub>n&nbsp;=&nbsp;196</sub></th><th>MNIST<br><sub>n&nbsp;=&nbsp;196</sub></th><th>CIFAR&#8209;10<br><sub>n&nbsp;=&nbsp;256</sub></th><th>Mean</th></tr>
</thead>
<tbody>
<tr><td><i>Shuffled images</i></td><td align="right">14.9</td><td align="right">12.3</td><td align="right">18.3</td><td align="right">15.2</td><td align="right">14.9</td><td align="right">12.3</td><td align="right">18.3</td><td align="right">15.2</td></tr>
<tr><td><i>True permutation</i></td><td align="right">92.0</td><td align="right">99.2</td><td align="right">86.5</td><td align="right">92.6</td><td align="right">92.0</td><td align="right">99.2</td><td align="right">86.5</td><td align="right">92.6</td></tr>
<tr><td>Projected Adam</td><td align="right">41.0</td><td align="right">33.1</td><td align="right"><ins>60.3</ins></td><td align="right">44.8</td><td align="right">58.4</td><td align="right"><b>43.2</b></td><td align="right">running</td><td align="right">running</td></tr>
<tr><td>Riemannian Adam</td><td align="right">23.6</td><td align="right">24.9</td><td align="right">24.1</td><td align="right">24.2</td><td align="right">61.4</td><td align="right">24.9</td><td align="right">31.8</td><td align="right">39.4</td></tr>
<tr><td>Mirror descent</td><td align="right"><ins>58.2</ins></td><td align="right">36.6</td><td align="right">48.4</td><td align="right">47.7</td><td align="right">63.6</td><td align="right">38.0</td><td align="right">50.5</td><td align="right">50.7</td></tr>
<tr><td>Mirror descent + momentum</td><td align="right">55.9</td><td align="right"><b>42.7</b></td><td align="right">55.7</td><td align="right"><ins>51.4</ins></td><td align="right">63.5</td><td align="right">42.7</td><td align="right">59.9</td><td align="right">55.4</td></tr>
<tr><td>Sinkhorn logits, unrolled</td><td align="right">45.4</td><td align="right">28.0</td><td align="right">52.7</td><td align="right">42.0</td><td align="right">48.7</td><td align="right">31.6</td><td align="right">54.4</td><td align="right">44.9</td></tr>
<tr><td>Gumbel–Sinkhorn</td><td align="right">50.5</td><td align="right">32.6</td><td align="right">47.0</td><td align="right">43.4</td><td align="right"><b>68.5</b></td><td align="right">42.2</td><td align="right">47.8</td><td align="right">52.8</td></tr>
<tr><td>Sinkhorn logits, implicit</td><td align="right">41.2</td><td align="right">27.4</td><td align="right">57.0</td><td align="right">41.9</td><td align="right">63.5</td><td align="right">38.8</td><td align="right">57.0</td><td align="right">53.1</td></tr>
<tr><td><b>OddsAdam (ours)</b></td><td align="right"><b>65.8</b></td><td align="right">33.9</td><td align="right"><b>61.5</b></td><td align="right"><b>53.7</b></td><td align="right">67.2</td><td align="right">37.5</td><td align="right">61.5</td><td align="right">55.4</td></tr>
<tr><td><i>Gain over the best baseline</i></td><td align="right">+7.7</td><td align="right">−8.8</td><td align="right">+1.2</td><td align="right">+2.3</td><td align="right">−1.3</td><td align="right">−5.6</td><td align="right">running</td><td align="right">running</td></tr>
</tbody>
</table>

*running*: the runs of this cell have not finished yet (47 of 48 method–phase–setting cells are complete); the table is regenerated from the result files when they finish.

**Settings with 64 patches** (whole run, same protocol). These problems are small enough that several methods find
the hidden permutation exactly; their accuracy then equals that of the true permutation.

| Method | CIFAR-10<br>n = 64 | CIFAR-100<br>n = 64 | SVHN<br>n = 64 |
|:--|--:|--:|--:|
| *Shuffled images* | 16.3 | 5.4 | 11.2 |
| *True permutation* | 86.5 | 60.4 | 93.6 |
| Projected Adam | 84.5 | **60.4** | running |
| Riemannian Adam | 78.8 | 48.5 | running |
| Mirror descent | 86.4 | 58.7 | 87.3 |
| Mirror descent + momentum | 84.7 | **60.4** | 89.1 |
| Sinkhorn logits, unrolled | **86.5** | 58.3 | running |
| Gumbel–Sinkhorn | **86.5** | **60.4** | running |
| Sinkhorn logits, implicit | **86.5** | 59.0 | 91.2 |
| **OddsAdam (ours)** | **86.5** | **60.4** | 91.6 |
| *Gain over the best baseline* | +0.0 | +0.0 | running |

*running*: the runs of this cell have not finished yet (20 of 24 method–setting cells are complete); the table is regenerated from the result files when they finish.

Both tables are generated by `scripts/summarize_results.py` from the result files in `results/final_v3`, with the
selection rule of the paper in `figures/results_v3.py`; the reference rows are the runs of `results/final_v3/ref`.

**Ablations.** One component of OddsAdam is changed at a time on the two largest settings, with the two step sizes
that the full method keeps after successive halving, and each cell is selected in the same way (results in
`results/abl_v3`, `results/wave_p1` and `results/final_v3`).

| Changed component | Variant | F-MNIST<br>n = 196 | CIFAR-10<br>n = 256 |
|:--|:--|--:|--:|
| — | **OddsAdam (full)** | 67.2 | 61.5 |
| Gauge | uniform gauge | 67.6 | running |
| Gauge | target marginals in centring | 44.0 | running |
| Gauge | exact Fisher gauge | 57.0 | running |
| Moments | momentum β<sub>1</sub> = 0.9 in the chart | 63.3 | running |
| Moments | re-gauged momentum β<sub>1</sub> = 0.9 | 65.6 | running |
| Moments | factored second moment | 66.0 | running |
| Moments | scalar second moment | 63.9 | running |
| Protocol | relaxed loss only | 67.1 | 62.1 |
| Protocol | straight-through from the start | 69.8 | 31.9 |
| Closest baseline: Sinkhorn logits, implicit | β<sub>1</sub> = 0.9 | 63.5 | 57.0 |
| Closest baseline: Sinkhorn logits, implicit | β<sub>1</sub> = 0 | 63.6 | 47.9 |

*running*: the runs of this cell have not finished yet (17 of 24 cells are complete); the table is regenerated from the result files when they finish.

**Training curves.**

<p align="center">
  <img src="assets/fig_curves_v3.png" width="96%" alt="Four line plots against the training epoch. Panels a to c: on F-MNIST and MNIST with 196 patches and on CIFAR-10 with 256 patches, the test accuracy of the rounded permutation at the evaluation with the best validation accuracy up to each epoch, over all step sizes of a method, one line per method, the straight-through half of training shaded and a dashed line at the accuracy of the true permutation. Panel d: sharpness on F-MNIST, the mean over rows of the largest entry of X, for the run that gives each method its whole-run entry.">
</p>

**Numerical checks of the theory.**

<p align="center">
  <img src="assets/fig_theory.png" width="96%" alt="Four panels: (a) assignment gap of the rounded iterate on random linear assignment problems for Adam in the uniform gauge, mirror descent, Sinkhorn logits and OddsAdam in the Fisher gauge; (b) largest entrywise log-change per step of Riemannian Adam at two step sizes and of OddsAdam on a quadratic assignment problem, with the proven bound as a dashed line; (c) mass of the iterates off the optimal permutation on random linear assignment problems for mirror descent, Adam on Sinkhorn logits with two momentum values, and OddsAdam; (d) the same for mirror descent and OddsAdam with the costs multiplied by c.">
</p>

**Geometry of the polytope.**

<p align="center">
  <img src="assets/fig_geometry.png" width="92%" alt="Two panels with log-scale vertical axes: (a) the largest and smallest sectional curvature over random tangent planes at random points of the polytope against the spectral gap, with the two proven bounds as lines; (b) the error of the Fisher gauge per alternating centring sweep for three matrices, with lines at the predicted rate sigma_2 squared.">
</p>

## 🧪 Reproducing Experiments

All commands run from the repository root.

```bash
python experiments/download_data.py      # CIFAR-10, CIFAR-100, SVHN, MNIST, Fashion-MNIST under data/ (torchvision)
bash scripts/quick_start.sh              # smoke run: one frozen classifier, two optimizers, 20 epochs
bash scripts/reproduce_paper.sh 0,1      # reference runs, then the job list on GPUs 0 and 1
```

**The job list.** [`experiments/jobs_final_v3.txt`](experiments/jobs_final_v3.txt) is the exact list of the final
runs: one line per setting and method, with its four step sizes, and the ablation runs. A line reads
`<marker.json> <command>`. The command runs
[`experiments/run_unscramble_multi.py`](experiments/run_unscramble_multi.py), which optimizes all step sizes of a
method side by side on the same mini-batches, applies the successive halving, and writes one result file per
configuration into `final_v3/` (ablations: `abl_v3/`); the marker records that the job has finished. Each run reads
the datasets from `data/` and caches its frozen classifier in `checkpoints/`; `scripts/reproduce_paper.sh` first runs
the reference configurations of every setting (shuffled images and true permutation, into `final_v3/ref/`), which
also trains the classifiers. [`experiments/jobs_relaxed_only.txt`](experiments/jobs_relaxed_only.txt) holds the two
runs of the "relaxed loss only" ablation (`wave_p1/`).

**The queue.** [`experiments/loadqueue.py`](experiments/loadqueue.py) starts the jobs of a list one at a time while
the machine has room (one-minute load below `--max_load` and fewer than `--max_mine` runner processes), each on the
GPU of `--gpus` with the least memory in use, and logs a job to `<marker>.out`. It skips the jobs whose marker reports
done or whose log exists, so it can be restarted after an interruption; delete the log of a failed job to start it
again.

```bash
mkdir -p final_v3 abl_v3 wave_p1
python experiments/loadqueue.py experiments/jobs_final_v3.txt --gpus 0,1
python experiments/loadqueue.py experiments/jobs_relaxed_only.txt --gpus 0,1
```

**Tables and figures.** Once the runs have finished, copy their result files (not the `_*.json` markers) into
`results/` and regenerate the tables and figures:

```bash
for d in final_v3 final_v3/ref abl_v3 wave_p1; do mkdir -p results/$d; cp $d/[!_]*.json results/$d/ 2>/dev/null; done
python scripts/summarize_results.py      # main and ablation tables (also: --results . reads the runs in place)
bash scripts/reproduce_figures.sh        # figures and LaTeX tables of the paper into figures/output/
```

The scripts in [`figures/`](figures) are those of the paper and run from that folder. `make_results_v3.py` (main
table, best checkpoints per phase, numbers quoted in the text), `make_ablation_v3.py`, `fig_curves_v3.py`,
`fig_curves_all.py` and `fig_examples.py` (which also needs the CIFAR-10 test batch) read `results/` through
`results_v3.py`. `fig_theory.py`, `fig_geometry.py`, `fig_centring.py`, `make_constants_table.py`,
`make_cost_table.py` and `fig_overview_flow.py` read the data of the synthetic checks in `figures/data/`, which
`theory_sims.py`, `vertex_sims.py`, `md_exact.py`, `vertex_rates.py`, `centring_sims.py` and `cost_bench.py` recompute
(`bash scripts/reproduce_figures.sh --recompute`).
`make_family_table.py` runs the optimizer on the 3×3 costs of the paper.

**Earlier protocol.** [`experiments/legacy/`](experiments/legacy) keeps the runners of the earlier protocol, one
configuration per process with the relaxed loss for all 2000 epochs and the step size chosen by 50-epoch runs on the
validation split (`bash scripts/reproduce_legacy.sh`).

Dataset layout: [`data/DATA_INSTRUCTIONS.md`](data/DATA_INSTRUCTIONS.md).

## ✅ Tests

```bash
python -m pytest tests -q
```

The test suite checks that:

- `OddsAdam` has the defaults of the paper and makes the same updates as the registry entry `ours_nomom` of the experiments;
- the iterates stay positive with the prescribed margins;
- the reduced gradient is balanced and does not depend on the representative of the gradient;
- alternating weighted centring meets the error bound $\sigma_2(X)^{2k-1}$ after $k$ sweeps;
- a dual step changes every log odds ratio exactly by the step in the chart;
- on the 3×3 assignment costs of the paper the uniform gauge converges to the wrong permutation and the Fisher gauge to the optimal one;
- the quick-start example of this README runs;
- the job lists contain no machine-specific path and run only registered optimizers;
- the runner and the legacy runners complete short runs on a small synthetic dataset, and the result tables are generated from `results/`.

## 📁 Repository Structure

```text
.
├── src/oddsadam/
│   ├── __init__.py               # OddsAdam and the public API
│   └── bkopt.py                  # all optimizers, Sinkhorn scaling, Fisher gauge, registry make(name, ...)
├── experiments/
│   ├── run_unscramble_multi.py   # recovering latent patch permutations, all step sizes of a method in one process
│   ├── jobs_final_v3.txt         # exact job list of the final runs and the ablations
│   ├── jobs_relaxed_only.txt     # the "relaxed loss only" ablation runs
│   ├── loadqueue.py              # starts the jobs of a list while the machine has room
│   ├── download_data.py
│   └── legacy/                   # earlier protocol: one configuration per process
├── figures/                      # scripts of the paper's figures and tables, data of the synthetic checks
├── results/                      # final_v3 (main table, ref: reference runs), abl_v3 and wave_p1 (ablations)
├── scripts/                      # summarize_results.py and the reproduction wrappers
├── tests/
├── data/DATA_INSTRUCTIONS.md
├── docs/ARTIFACT.md
├── assets/                       # figures shown in this README
├── pyproject.toml
└── requirements.txt
```

## 🔁 Reproducibility Notes

- **Release.** The optimizer, the runner with the exact job list of the final runs, the figure and table scripts of the paper and the result files of its runs are tracked here.
- **Runs.** Every configuration was run once; all configurations of a setting see the same mini-batches, and every optimizer state is kept in double precision.
- **Selection.** Step sizes and checkpoints are chosen on the validation split; the test split is used for nothing else.
- **Data.** Datasets and trained classifiers are not tracked; `experiments/download_data.py` and the first run of each dataset recreate them.
- **Reporting.** The tables of this README are generated from `results/` by `scripts/summarize_results.py`, and the figures and LaTeX tables of the paper by `scripts/reproduce_figures.sh`.

## 📝 Citation

```bibtex
@misc{oddsadam2026,
  title        = {OddsAdam: Adaptive Optimization of Couplings in Odds-Ratio Coordinates},
  author       = {{OddsAdam Contributors}},
  year         = {2026},
  howpublished = {GitHub},
  url          = {https://github.com/Hik289/manifold-birkhoff-optimization}
}
```

## 📜 License

This repository is released under the MIT License. See [`LICENSE`](LICENSE).
