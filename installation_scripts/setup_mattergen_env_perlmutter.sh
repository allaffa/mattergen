#!/bin/bash

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV="${MATTERGEN_VENV:-${SCRATCH:?set SCRATCH}/mattergen-venvs/mattergen}"
source "${REPO_ROOT}/installation_scripts/module-to-load-perlmutter.sh"
python3 -m venv --system-site-packages "${VENV}"
source "${VENV}/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install --no-deps -e "${REPO_ROOT}"
python -m pip install "adios2>=2.10" hydra-core omegaconf ase pymatgen "torch-geometric>=2.5" mpi4py
python -m pip install --no-build-isolation torch-scatter torch-sparse torch-cluster
python - <<'EOF'
import adios2
import torch
import torch_cluster
import torch_geometric
import torch_scatter
import torch_sparse
print("python environment complete")
print("torch", torch.__version__, "cuda build", torch.version.cuda)
print("adios2", adios2.__version__)
EOF
printf '%s\n' "Activate with: source ${VENV}/bin/activate"
