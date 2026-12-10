#!/usr/bin/env bash
# Smoke run of the runner: trains the frozen CIFAR-10 classifier once (cached in checkpoints/), then recovers a latent
# permutation of 64 patches for 20 epochs with OddsAdam and mirror descent (10 epochs on the relaxed loss, 10
# straight-through), next to the two reference configurations. Writes runs/quick_start/*.json.
# Usage: bash scripts/quick_start.sh            (DEVICE=cpu bash scripts/quick_start.sh without a GPU: much slower)
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda}"
"$PYTHON" experiments/run_unscramble_multi.py --data cifar10 --grid 8 --epochs 20 --eval_every 5 --device "$DEVICE" \
  --out_dir runs/quick_start --configs "identity:0,oracle:0,ours_nomom:0.1:hard_from=10,md:30:hard_from=10"
