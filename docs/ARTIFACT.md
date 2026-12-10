# Artifact notes

## Environment

- Python 3.9 or newer, PyTorch 2.0 or newer, NumPy, SciPy; Matplotlib and torchvision for the experiments and figures.
- `python -m pip install -e ".[experiments,dev]"` installs the package and everything the scripts use.
- The optimizer runs on CPU and GPU. In the experiments the frozen classifier runs on one GPU per job and the
  optimizer states of the doubly stochastic variables stay on the CPU in double precision (`--opt_device cpu`).
  OddsAdam uses its defaults: `beta1 = 0`, `beta2 = 0.999`, `eps = 1e-8`, three warm-started centring sweeps and ten
  warm-started log-domain Sinkhorn sweeps per step.

## Smoke checks

```bash
python -m pytest tests -q                  # optimizer checks and short runs on a synthetic dataset, CPU
bash scripts/quick_start.sh                # frozen CIFAR-10 classifier, 64 shuffled patches, 20 epochs (GPU)
```

## Paper-scale entry points

| Experiment | Command | Output |
| :-- | :-- | :-- |
| Reference runs (shuffled images, true permutation) | `bash scripts/reproduce_paper.sh` | `final_v3/ref/*.json` |
| Recovering latent patch permutations, eight methods, six settings | same script: `experiments/jobs_final_v3.txt` | `final_v3/*.json` |
| Ablations | same job list; `experiments/jobs_relaxed_only.txt` | `abl_v3/*.json`, `wave_p1/*.json` |
| Main and ablation tables | `python scripts/summarize_results.py` | standard output |
| Figures and LaTeX tables of the paper | `bash scripts/reproduce_figures.sh` | `figures/output/` |
| Runs of the earlier protocol | `bash scripts/reproduce_legacy.sh` | `final/*.json` |

Every line of a job list is `<marker.json> <command>`; `experiments/loadqueue.py` starts the jobs while the machine has
room and skips those that are done or started. A job of the main table runs the four step sizes of one method in one
setting side by side on the same mini-batches for 2000 epochs: the relaxed loss up to epoch 999, the straight-through
loss of the Hungarian rounding from epoch 1000 on, successive halving to two step sizes at epoch 300, and an
evaluation of the rounded permutation on the validation and test splits every 50 epochs. An ablation job runs one or
two variants at the two step sizes that the full method keeps. The reported number of a method is the test accuracy
at the evaluation with the best validation accuracy; every configuration is run once.

## Data boundaries

The five datasets are downloaded by `experiments/download_data.py` and are not tracked. The frozen classifiers are
trained by the first run of each dataset and are not tracked either. The result files of the runs used in the paper
are in `results/`: `final_v3` (main table, with the reference runs in `final_v3/ref`), `abl_v3` and `wave_p1`
(ablations). Runs that have not finished are marked `running` in the tables until their result files are complete.
