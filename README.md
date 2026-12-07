<div align="center">
  <h1>BirkhoffAdam: Adaptive Optimization of Doubly Stochastic Matrices</h1>
  <p>
    <a href="pyproject.toml"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB.svg?logo=python&logoColor=white"></a>
    <a href="https://pytorch.org"><img alt="PyTorch 2.0+" src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?logo=pytorch&logoColor=white"></a>
    <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-green.svg"></a>
    <a href="https://github.com/Hik289/manifold-birkhoff-optimization/actions/workflows/checks.yml"><img alt="Checks" src="https://github.com/Hik289/manifold-birkhoff-optimization/actions/workflows/checks.yml/badge.svg"></a>
    <a href="docs/ARTIFACT.md"><img alt="Artifact notes" src="https://img.shields.io/badge/Artifact-notes-8E44E8.svg"></a>
  </p>
  <p>Official code for BirkhoffAdam, an adaptive optimizer for doubly stochastic matrices and transport plans.</p>
  <p align="center">
    <a href="#-method"><b>Method</b></a> &nbsp;·&nbsp;
    <a href="#-installation"><b>Installation</b></a> &nbsp;·&nbsp;
    <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp;
    <a href="#-results"><b>Results</b></a> &nbsp;·&nbsp;
    <a href="#-reproducing-experiments"><b>Reproducing Experiments</b></a> &nbsp;·&nbsp;
    <a href="#-citation"><b>Citation</b></a>
  </p>
</div>

> Adam normalizes every entry of the gradient, but on the Birkhoff polytope an entry of the gradient is defined only up
> to row and column offsets. BirkhoffAdam fixes these offsets in the Fisher gauge, where the gradient becomes a matrix of
> reduced costs, and runs Adam in the flat Sinkhorn chart, where momentum needs no transport and every step is an exact
> geodesic that stays inside the polytope.

<p align="center">
  <img src="assets/birkhoffadam_overview.png" width="96%" alt="One BirkhoffAdam step: the iterate lives in the Sinkhorn chart, the Euclidean gradient is centred in the Fisher gauge, Adam's moments are kept in the flat chart, and a dual step returns a new doubly stochastic matrix. Bottom: the uniform gauge converges to a wrong permutation on a 3x3 assignment problem while the Fisher gauge finds the optimum; dual steps stay inside the polytope; time per step for n = 1024.">
</p>

## 📌 At A Glance

| Artifact review question | Entry point |
| :-- | :-- |
| **Research question** | How should an adaptive optimizer treat variables that live on the Birkhoff polytope or on a transport polytope? |
| **Core method** | Adam on the Fisher-gauge reduced gradient in the Sinkhorn chart: feasible at every step, no linear solve, no backpropagation through Sinkhorn sweeps. |
| **Included artifacts** | Installable optimizer package with six baselines, experiment and pilot scripts, the result files of every run, figure scripts, tests. |
| **Fast validation** | `python -m pytest tests -q` |
| **Paper-scale reproduction** | `bash scripts/reproduce_paper.sh` and `bash scripts/reproduce_figures.sh` |

## 🧩 Method

The variable lives on the transport manifold, the interior of the transport polytope; for $a=b=\mathbf 1$ it is the set of
positive doubly stochastic matrices:

```math
\mathcal U(a,b)=\{X\in\mathbb R^{m\times n}:\ X>0,\ X\mathbf 1=a,\ X^\top\mathbf 1=b\}.
```

BirkhoffAdam uses the Fisher metric $g_X(U,V)=\sum_{ij}U_{ij}V_{ij}/X_{ij}$ and the Sinkhorn chart
$\Phi(\Theta)=S(\exp\Theta)$, where $S$ is Sinkhorn scaling and $\Theta$ has zero row and column sums. In this chart the
dual connection of information geometry is flat, so Adam's moments can be stored as plain matrices.

**Fisher gauge.** A Euclidean gradient $G$ is defined only up to row and column offsets $\alpha\oplus\beta$. The
reduced gradient is the representative whose $X$-weighted row and column sums vanish:

```math
\widehat G=G-\alpha\oplus\beta,\qquad \sum_j X_{ij}\widehat G_{ij}=0\ \ \text{for every } i,\qquad \sum_i X_{ij}\widehat G_{ij}=0\ \ \text{for every } j.
```

$X\odot\widehat G$ is the Riemannian gradient, and for a linear cost $\widehat G$ is a matrix of reduced costs of the
assignment problem. The potentials are computed by a few warm-started sweeps of alternating weighted centring, which
converge at the rate $\sigma_2(X)^2$ per sweep.

**Update.** Adam runs on the reduced gradient, and the step is the exact geodesic of the dual connection:

```math
\begin{aligned}
m_t&=\beta_1m_{t-1}+(1-\beta_1)\widehat G_t, \qquad v_t=\beta_2v_{t-1}+(1-\beta_2)\widehat G_t\odot\widehat G_t,\\
u_t&=\hat m_t\oslash\big(\sqrt{\hat v_t}+\epsilon\big), \qquad X_{t+1}=S\big(X_t\odot\exp(-\eta_t u_t)\big).
\end{aligned}
```

Every iterate is feasible for every step size, and one step changes each cross-ratio $X_{ij}X_{kl}/(X_{il}X_{kj})$ by at
most a factor $e^{4\kappa\eta_t}$, where $\kappa$ bounds the entries of Adam's direction.

**What the theory says.**

| Topic | Result |
| :-- | :-- |
| Chart | The Sinkhorn chart is a global flat chart; the step is an exact dual geodesic. |
| Curvature | The sectional curvature lies between $-1/(a_{\min}\mathrm{gap})$ and $1/(2a_{\min}\mathrm{gap})$ and is unbounded below near permutations. |
| Gauge | In the uniform gauge, normalized steps can converge to a permutation of arbitrarily large cost; in the Fisher gauge they descend and avoid every permutation that one swap improves. |
| Steps | Each entry changes by at most a factor $e^{2\min(m,n)\kappa\eta_t}$ per step; momentum moved by projection transport gives unbounded steps. |
| Convergence | For stochastic nonconvex objectives, the squared Fisher norm of the Riemannian gradient at a random iterate is $O(T^{-1/2}\log T)$. |
| Learning | A sharp doubly stochastic layer adds $\sqrt{\log n!}$ to the complexity of the network that reads it. |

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

The optimizer needs only PyTorch, NumPy and SciPy (`pip install -e .`). The full `requirements.txt` adds Matplotlib,
torchvision and pytest for the experiments, figures and tests.

## 🚀 Quick Start

```python
import torch
from birkhoffadam import BirkhoffAdam

torch.set_default_dtype(torch.float64)
n = 64
a = torch.ones(n)                       # row marginals
b = torch.ones(n)                       # column marginals (same total mass)
opt = BirkhoffAdam(a, b, lr=0.1)        # starts at the barycentre a b^T / n

for step in range(1000):
    X = opt.X().clone().requires_grad_(True)
    loss = my_loss(X)                   # any differentiable function of the doubly stochastic matrix
    loss.backward()
    opt.step(X.grad)                    # any Euclidean gradient: the gauge is fixed inside the optimizer
X = opt.X()                             # round with scipy.optimize.linear_sum_assignment(-X) if a permutation is needed
```

`birkhoffadam.make(name, a, b, lr=...)` builds the baselines under the names `md` (mirror descent), `mdm` (with
momentum), `logit_adam` (Adam on Sinkhorn logits, implicit gradient), `logit_adam_k20` (20 unrolled sweeps), `radam`
(Riemannian Adam) and `proj_adam` (projected Adam).

## 📊 Results

Every optimizer of the doubly stochastic variables runs for 2000 epochs from the barycentre, with its step size chosen
on a validation split from a grid of three values. Accuracies are test accuracies after the learned matrix is rounded
to a permutation by the Hungarian method; bold marks the best optimizer in each column.


**Assignment problems.** On random linear assignment problems, the trajectory of BirkhoffAdam does not depend on the
scale $c$ of the costs and ends closest to the optimal permutation at $c=1$. Adam on Sinkhorn logits is also scale-free
but stalls near the vertex, and mirror descent moves at a speed proportional to $c$, so its step size must follow the
scale of the gradients.

<p align="center">
  <img src="assets/assignment_problems.png" width="92%" alt="Mass off the optimal permutation on random 12 x 12 linear assignment problems, for BirkhoffAdam, Adam on Sinkhorn logits and mirror descent, and for costs multiplied by c in {0.1, 1, 10}.">
</p>

**Cost of one step** (milliseconds on one CPU thread, double precision, without the gradient computation):

| Method | n = 64 | n = 256 | n = 1024 |
|:--|--:|--:|--:|
| **BirkhoffAdam (ours)** | **5.9** | **14.5** | **184** |
| Mirror descent | 2.5 | 18.2 | 305 |
| Sinkhorn logits, implicit gradient | 9.5 | 18.0 | 426 |
| Sinkhorn logits, 20 unrolled sweeps | 21.4 | 110 | 1941 |
| Riemannian Adam | 3.8 | 35.5 | 773 |
| Projected Adam | 11.8 | 169 | 6218 |

**Numerical checks of the theory.**

<p align="center">
  <img src="assets/theory_checks.png" width="96%" alt="Numerical checks of the theory: assignment gap in the uniform and Fisher gauges, size of a step, curvature against the spectral gap, and the convergence rate of alternating weighted centring.">
</p>

## 🧪 Reproducing Experiments

All scripts assume they are launched from the repository root; the shell wrappers set `PYTHONPATH=src`.

```bash
python experiments/download_data.py          # CIFAR-10, CIFAR-100, MNIST, Fashion-MNIST under data/
bash scripts/quick_start.sh                  # one frozen classifier, 64 shuffled patches, 20 epochs
bash scripts/reproduce_paper.sh 0,1 2        # full pipeline on GPUs 0 and 1, two jobs per GPU
bash scripts/reproduce_figures.sh            # figures from the saved result files
python scripts/summarize_results.py          # main tables from results/
```

The pipeline trains the frozen classifiers and the networks to merge, selects one step size per method and setting
with 50-epoch runs on a validation split, runs every method for 2000 epochs at the chosen value, and finishes with the
ablations. Dataset instructions are in [`data/DATA_INSTRUCTIONS.md`](data/DATA_INSTRUCTIONS.md).

## ✅ Tests

```bash
python -m pytest tests -q
```

The test suite checks that:

- the iterates stay positive with the prescribed row and column sums;
- the reduced gradient is balanced and does not depend on the representative of the gradient;
- alternating weighted centring meets the error bound $\sigma_2(X)^{2k-1}$ after $k$ sweeps;
- a dual step changes every log cross-ratio exactly by the step in the chart;
- on the 3x3 assignment problem of the paper the uniform gauge converges to the wrong permutation and the Fisher gauge finds the optimum.

## 📁 Repository Structure

```text
.
├── src/birkhoffadam/
│   ├── __init__.py             # BirkhoffAdam and the public API
│   └── bkopt.py                # optimizers, Sinkhorn scaling, Fisher gauge, projections
├── experiments/
│   ├── run_unscramble.py       # recovering latent patch permutations for a frozen classifier
│   ├── run_rebasin.py          # merging two networks by soft neuron permutations
│   ├── make_jobs.py            # job lists of the pipeline stages
│   ├── select_lr.py            # step size per method and setting
│   ├── jobqueue.py             # runs job lists on GPUs
│   ├── download_data.py
│   └── pilots/                 # exploratory runs: quadratic assignment, jigsaw puzzles, re-basin
├── figures/                    # figure scripts and the data of the numerical checks
├── results/                    # result files of the selection, final and ablation runs
├── scripts/                    # reproduction wrappers and the result tables
├── tests/
├── data/DATA_INSTRUCTIONS.md
├── docs/ARTIFACT.md
├── assets/                     # figures shown in this README
├── pyproject.toml
└── requirements.txt
```

## 🔁 Reproducibility Notes

- **Release.** The optimizer, every experiment script, the figure scripts and the result files of the paper's runs are tracked here.
- **Runs.** Each configuration was run once, with its step size chosen on a validation split; optimizer states are kept in double precision.
- **Data.** Datasets, trained networks and intermediate outputs are not tracked; `experiments/download_data.py` and the first pipeline stage recreate them.
- **Reporting.** Tables and figures are regenerated from the files in `results/` by `scripts/summarize_results.py` and `scripts/reproduce_figures.sh`.

## 📝 Citation

```bibtex
@misc{birkhoffadam2026,
  title        = {BirkhoffAdam: Adaptive Optimization of Doubly Stochastic Matrices},
  author       = {{BirkhoffAdam Contributors}},
  year         = {2026},
  howpublished = {GitHub},
  url          = {https://github.com/Hik289/manifold-birkhoff-optimization}
}
```

## 📜 License

This repository is released under the MIT License. See [`LICENSE`](LICENSE).
