#!/usr/bin/env bash
# Figures from the saved result files and the numerical checks of the theory (CPU).
set -euo pipefail
cd "$(dirname "$0")/../figures"
PYTHON="${PYTHON:-python}"
"$PYTHON" fig_overview_flow.py
"$PYTHON" fig_theory.py            # uses data/theory_sims.json; rerun theory_sims.py to recompute it
"$PYTHON" fig_vertex.py            # uses data/vertex_sims.json; rerun vertex_sims.py and md_exact.py to recompute it
"$PYTHON" fig_unscramble.py
"$PYTHON" fig_merge.py
