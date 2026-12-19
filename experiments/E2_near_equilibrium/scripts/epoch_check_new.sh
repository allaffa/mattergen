#!/bin/bash
# After the continuation run: epoch check for its newest checkpoint on the same 1,000 seeds (batch 0 of every system).
# Usage: epoch_check_new.sh [checkpoint file in outputs/chain-5999486-cont/checkpoints]
set -euo pipefail
REPO=/lustre/orion/lrn110/world-shared/mlupopa/MatterGen/mattergen
E2=${REPO}/experiments/E2_near_equilibrium
CK=${1:-$(ls ${REPO}/outputs/chain-5999486-cont/checkpoints/[0-9]*-*.ckpt | sort -t/ -k1 -V | tail -1)}
CK=$(realpath "${CK}")
[[ -s "${CK}" ]] || { echo "checkpoint not found: ${CK}" >&2; exit 1; }
EP=$(basename "${CK}" | cut -d- -f1)
[[ "${EP}" =~ ^[0-9]+$ ]] || { echo "cannot read epoch from ${CK}" >&2; exit 1; }
TAG=ep${EP}
cd "${E2}"
source ../E1_chemical_fidelity/scripts/env.sh >/dev/null 2>&1
mkdir -p "checkpoints/chemforcegen_${TAG}/checkpoints"
cp ../E1_chemical_fidelity/checkpoints/chemforcegen/config.yaml "checkpoints/chemforcegen_${TAG}/"
ln -sfn "${CK}" "checkpoints/chemforcegen_${TAG}/checkpoints/last.ckpt"
python - "${TAG}" "${CK}" <<'EOF'
import json, sys
tag, ck = sys.argv[1], sys.argv[2]
c = json.load(open("configs/plan_config_E2EP.json"))
c["plan_id"] = f"E2{tag.upper()}"
c["models"] = {f"chemforcegen_{tag}": dict(c["models"]["chemforcegen_ep47"], model_path=f"experiments/E2_near_equilibrium/checkpoints/chemforcegen_{tag}", source=ck)}
c["campaigns"] = {k.replace("ep47", tag): dict(v, model=f"chemforcegen_{tag}") for k, v in c["campaigns"].items()}
json.dump(c, open(f"configs/plan_config_E2{tag.upper()}.json", "w"), indent=1)
print(list(c["campaigns"]))
EOF
CAMPS="C2${TAG}_chemforcegen_nomask,C3low${TAG}_chemforcegen_nomask"
ids=""
for i in 1 2; do
  ids+=:$(PLAN_CONFIG=${E2}/configs/plan_config_E2${TAG^^}.json PLAN_CSV=${E2}/configs/sample_plan_E2EP.csv RESULTS_ROOT=${E2}/results_${TAG} CAMPAIGNS=${CAMPS} \
    sbatch --parsable -J e2-${TAG} -N 1 -t 01:00:00 -o ${E2}/logs/gen-${TAG}-%j.out ../E1_chemical_fidelity/jobs/e1_generate.sbatch)
done
sbatch --parsable -A LRN110 -p batch -N 1 -t 00:30:00 -J e2-${TAG}-post -o ${E2}/logs/epoch_post-${TAG}-%j.out --dependency=afterok${ids} \
  --wrap "bash ${E2}/scripts/epoch_check_after_gen.sh ${TAG}"
echo "epoch ${EP}: generation${ids}"
