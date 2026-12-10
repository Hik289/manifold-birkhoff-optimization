#!/usr/bin/env bash
# Final runs of the paper: the reference configurations of every setting (shuffled images and true permutation,
# final_v3/ref/; the first run of each dataset also trains its frozen classifier into checkpoints/), then the exact
# job list of the final runs and ablations (experiments/jobs_final_v3.txt -> final_v3/, abl_v3/) and the two runs of
# the "relaxed loss only" ablation (experiments/jobs_relaxed_only.txt -> wave_p1/), started by the load-aware queue.
# The queue returns once every job has started; a job writes its marker <out_dir>/_<name>.json when it finishes and
# logs to <out_dir>/_<name>.out. Rerunning this script skips the reference runs and jobs that are done or started.
# Usage: bash scripts/reproduce_paper.sh [GPU list, default 0]
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
GPUS="${1:-0}"
mkdir -p final_v3/ref abl_v3 wave_p1 checkpoints
for s in "cifar10 8" "cifar100 8" "svhn 8" "fmnist 14" "mnist 14" "cifar10 16"; do
  set -- $s
  if [ ! -f "final_v3/ref/$1_g$2_oracle_0.json" ]; then
    CUDA_VISIBLE_DEVICES="${GPUS%%,*}" "$PYTHON" experiments/run_unscramble_multi.py --data "$1" --grid "$2" \
      --epochs 1 --eval_every 1 --threads 1 --out_dir final_v3/ref --configs "identity:0,oracle:0" \
      > "final_v3/ref/$1_g$2.out" 2>&1
  fi
done
"$PYTHON" experiments/loadqueue.py experiments/jobs_final_v3.txt --gpus "$GPUS"
"$PYTHON" experiments/loadqueue.py experiments/jobs_relaxed_only.txt --gpus "$GPUS"
