#!/usr/bin/env bash
# Earlier protocol (experiments/legacy/): one configuration per process, relaxed loss for 2000 epochs, one step size per
# method and setting chosen by 50-epoch runs on the validation split. Stages: prep (frozen classifiers and the two
# networks of every merging setting), select (50-epoch runs), select_lr.py, final (2000-epoch runs, among them the
# model merging runs final/rb/*.json), ablate.
# Usage: bash scripts/reproduce_legacy.sh [GPU list, default 0] [jobs per GPU, default 2]
set -euo pipefail
cd "$(dirname "$0")/.."
export ODDSADAM_ROOT="$PWD"
PYTHON="${PYTHON:-python}"
GPUS="${1:-0}"
PER_GPU="${2:-2}"
mkdir -p final
for stage in prep select; do
  "$PYTHON" experiments/legacy/make_jobs.py "$stage"
  "$PYTHON" experiments/legacy/jobqueue.py "final/jobs_${stage}.txt" "$PER_GPU" "$GPUS"
done
"$PYTHON" experiments/legacy/select_lr.py
for stage in final ablate; do
  "$PYTHON" experiments/legacy/make_jobs.py "$stage"
  "$PYTHON" experiments/legacy/jobqueue.py "final/jobs_${stage}.txt" "$PER_GPU" "$GPUS"
done
