#!/usr/bin/env bash
# Aggregate all workers' results and regenerate every table, figure and the report (idempotent, CPU only).
set -uo pipefail
E1_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${E1_ROOT}/scripts/env.sh"
cd "${E1_ROOT}"
python scripts/status.py
python scripts/dataset_report.py > /dev/null
for spec in "primary C1b_mattergen_nomask C2b_chemforcegen_nomask" "masked C1_mattergen C2_chemforcegen"; do
  set -- ${spec}
  python scripts/analyze.py --tag "$1" --campaign-a "$2" --campaign-b "$3" > "logs/analyze_$1.log" 2>&1 || echo "analyze $1 failed (see logs/analyze_$1.log)"
  python scripts/plot_figures.py --tag "$1" --campaign-a "$2" --campaign-b "$3" > "logs/plot_$1.log" 2>&1 || echo "plot $1 failed"
  python scripts/verify_outputs.py --manifest "analysis/sample_manifest_$1.csv" --out "analysis/roundtrip_$1.json" > "logs/verify_$1.log" 2>&1 || echo "roundtrip verification reported problems for $1"
  tail -n 1 "logs/verify_$1.log"
done
python scripts/make_report.py
