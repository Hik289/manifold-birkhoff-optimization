#!/usr/bin/env bash
# Smoke run: train the frozen CIFAR-10 classifier once, then recover a latent permutation of 64 patches for 20 epochs.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda}"
mkdir -p final/quick checkpoints
"$PYTHON" experiments/run_unscramble.py --data cifar10 --grid 8 --method identity --device "$DEVICE" \
  --out final/quick/identity.json
"$PYTHON" experiments/run_unscramble.py --data cifar10 --grid 8 --method ours --lr 0.3 --epochs 20 \
  --nfit 5000 --bs 250 --eval_every 5 --state_dtype float64 --device "$DEVICE" --out final/quick/birkhoffadam.json
