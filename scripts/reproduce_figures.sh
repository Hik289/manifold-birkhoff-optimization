#!/usr/bin/env bash
# Figures and LaTeX tables of the paper from the result files in results/ and the data of the synthetic checks in
# figures/data/ (CPU). Outputs go to figures/output/.
# Usage: bash scripts/reproduce_figures.sh [--recompute]   (--recompute first reruns the synthetic checks and the
# timing benchmark, which rewrite figures/data/*.json; the timings depend on the machine)
set -euo pipefail
cd "$(dirname "$0")/../figures"
PYTHON="${PYTHON:-python}"
mkdir -p output
if [ "${1:-}" = "--recompute" ]; then
  "$PYTHON" theory_sims.py             # data/theory_sims.json
  "$PYTHON" vertex_sims.py             # data/vertex_sims.json
  "$PYTHON" md_exact.py                # adds the exact mirror-descent curves to data/vertex_sims.json
  "$PYTHON" vertex_rates.py            # data/vertex_rates.json: rates of Theorem 4.9 (Table 3)
  "$PYTHON" centring_sims.py --no-plot # data/centring_sims.json
  "$PYTHON" cost_bench.py              # data/cost_bench.json
fi
"$PYTHON" fig_overview_flow.py         # overview figure (time per step from data/cost_bench.json)
"$PYTHON" fig_theory.py                # numerical checks of the theory
"$PYTHON" make_constants_table.py      # predicted versus measured constants
"$PYTHON" fig_geometry.py              # curvature and centring sweeps (appendix)
"$PYTHON" fig_centring.py              # own versus target margins in the centring
"$PYTHON" make_cost_table.py           # time per step
"$PYTHON" make_family_table.py         # the 3x3 costs C_M (runs the optimizer, a few seconds)
"$PYTHON" make_results_v3.py           # main table, best checkpoints per phase, numbers quoted in the text
"$PYTHON" make_ablation_v3.py          # ablation table
"$PYTHON" fig_curves_v3.py             # training curves of the main table
"$PYTHON" fig_curves_all.py            # training curves in all six settings
if [ -f ../data/cifar10/cifar-10-batches-py/test_batch ]; then
  "$PYTHON" fig_examples.py || echo "fig_examples.py needs the finished CIFAR-10 runs with n = 256 in results/final_v3"
else
  echo "fig_examples.py skipped: it needs the CIFAR-10 test batch (python experiments/download_data.py)"
fi
