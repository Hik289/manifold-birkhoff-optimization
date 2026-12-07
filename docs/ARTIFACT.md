# Artifact notes

## Environment

- Python 3.9 or newer, PyTorch 2.0 or newer, NumPy, SciPy; Matplotlib and torchvision for the experiments and figures.
- `python -m pip install -e ".[experiments,dev]"` installs the package and everything the scripts use.
- The optimizer runs on CPU and GPU. The paper's runs used one GPU per job, two jobs per GPU, double precision for
  every optimizer state, and ten warm-started Sinkhorn sweeps and three centring sweeps per step.

## Smoke checks

```bash
python -m pytest tests -q                  # five checks of the optimizer, about 20 s on a laptop CPU
bash scripts/quick_start.sh                # frozen CIFAR-10 classifier, 64 shuffled patches, 20 epochs
```

## Paper-scale entry points

| Experiment | Command | Output |
| :-- | :-- | :-- |
| Recovering latent patch permutations | `bash scripts/reproduce_paper.sh` | `final/uns/*.json` |
| Merging two networks | same pipeline | `final/rb/*.json` |
| Ablations | same pipeline, last stage | `final/abl/*.json` |
| Figures from the result files | `bash scripts/reproduce_figures.sh` | `figures/output/` |
| Main tables from the result files | `python scripts/summarize_results.py` | standard output |

The pipeline chooses one step size per method and setting from a grid of three values by 50-epoch runs on a held-out
validation split, then runs every method for 2000 epochs at the chosen value, once per configuration.

## Data boundaries

The four datasets are downloaded by `experiments/download_data.py` and are not tracked. The trained networks
(frozen classifiers and the networks to merge) are produced by the first pipeline stage and are not tracked either.
The result files of every run used in the paper are in `results/`.
