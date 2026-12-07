#!/usr/bin/env bash
# Full pipeline of the paper: trained networks, step-size selection, 2000-epoch runs, ablations.
# Usage: bash scripts/reproduce_paper.sh [GPU list, default 0] [jobs per GPU, default 2]
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export BIRKHOFF_ROOT="$PWD"
PYTHON="${PYTHON:-python}"
GPUS="${1:-0}"
PER_GPU="${2:-2}"
mkdir -p final
for stage in prep select; do
  "$PYTHON" experiments/make_jobs.py "$stage"
  "$PYTHON" experiments/jobqueue.py "final/jobs_${stage}.txt" "$PER_GPU" "$GPUS"
done
"$PYTHON" experiments/select_lr.py
for stage in final ablate; do
  "$PYTHON" experiments/make_jobs.py "$stage"
  "$PYTHON" experiments/jobqueue.py "final/jobs_${stage}.txt" "$PER_GPU" "$GPUS"
done
