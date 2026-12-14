#!/bin/bash
# Epoch-47 check, CPU part after generation: manifest + round-trip check, then submit the MLIP jobs and the comparison.
set -euo pipefail
E2=/lustre/orion/lrn110/world-shared/mlupopa/MatterGen/mattergen/experiments/E2_near_equilibrium
E1=${E2}/../E1_chemical_fidelity
cd "${E1}"
source scripts/env.sh >/dev/null 2>&1
python - <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from e1lib.analysis import build_full_manifest
from run_generation import read_plan
E2 = Path("../E2_near_equilibrium").resolve()
cfg = json.load(open(E2 / "configs/plan_config_E2EP.json"))
plan = read_plan(E2 / "configs/sample_plan_E2EP.csv")
rows = [r for v in plan.values() for r in v]
man, audit = build_full_manifest(E2 / "results_ep47", cfg, rows, list(cfg["campaigns"]))
man.to_csv(E2 / "analysis/sample_manifest_ep47.csv", index=False)
a = {k: (len(v) if isinstance(v, list) else v) for k, v in audit.items()}
json.dump(a, open(E2 / "analysis/manifest_audit_ep47.json", "w"), indent=1)
print(a)
EOF
python scripts/verify_outputs.py --manifest "${E2}/analysis/sample_manifest_ep47.csv" --root "${E2}" --out "${E2}/analysis/roundtrip_ep47.json" | tail -1
cd "${E2}"
MACE=$(python -c "import yaml;m=yaml.safe_load(open('configs/mlip_models.yaml'))['models'];print(','.join(k for k,v in m.items() if v['backend']=='mace'))")
ids=$(BACKEND=mace MODELS=${MACE} MANIFESTS=${E2}/analysis/sample_manifest_ep47.csv ROOTS=${E2} OUT=${E2}/results/mlip_ep47 sbatch --parsable -J e2-ep47-mace -t 00:45:00 jobs/e2_mlip.sbatch)
for m in uma-s-1p1-omat uma-s-1p2-omat uma-s-1p2p1-omat uma-m-1p1-omat; do
  ids+=:$(BACKEND=uma MODELS=${m} MANIFESTS=${E2}/analysis/sample_manifest_ep47.csv ROOTS=${E2} OUT=${E2}/results/mlip_ep47 sbatch --parsable -J e2-ep47-${m} -t 00:45:00 jobs/e2_mlip.sbatch)
done
sbatch --parsable -A LRN110 -p batch -N 1 -t 00:30:00 -J e2-ep47-compare -o ${E2}/logs/epoch_check-%j.out --dependency=afterany:${ids} \
  --wrap "cd ${E2} && source ${E1}/scripts/env.sh >/dev/null 2>&1 && python scripts/epoch_check.py"
echo "submitted MLIP ${ids}"
