#!/bin/bash
# Runs after the VASP jobs: collect DFT, analysis, figures, report.
set -euo pipefail
cd /lustre/orion/lrn110/world-shared/mlupopa/MatterGen/mattergen/experiments/E2_near_equilibrium
source ../E1_chemical_fidelity/scripts/env.sh >/dev/null 2>&1
python scripts/collect_dft.py > logs/collect_dft.log 2>&1
python scripts/plot_e2.py > logs/plot_e2.log 2>&1
python scripts/make_report.py > logs/make_report.log 2>&1
