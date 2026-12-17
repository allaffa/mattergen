#!/bin/bash
#SBATCH -A LRN110
#SBATCH -J e2-vasp
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH -o /lustre/orion/lrn110/world-shared/mlupopa/MatterGen/mattergen/experiments/E2_near_equilibrium/logs/vasp-%x-%j.out
#
# VASP single points: each of the 8 GCDs runs one calculation at a time (1 rank x 7 threads), pulling
# directories from DFT_ROOT that have INCAR but no DONE/FAILED marker (claim via a .lock file naming the owning job).
set -uo pipefail
E2=/lustre/orion/lrn110/world-shared/mlupopa/MatterGen/mattergen/experiments/E2_near_equilibrium
DFT_ROOT="${DFT_ROOT:-${E2}/results/dft}"
source /lustre/orion/lrn110/proj-shared/VASP/vasp-env.sh >/dev/null 2>&1
export OMP_NUM_THREADS=7 OMP_PLACES=cores OMP_PROC_BIND=close MPICH_GPU_SUPPORT_ENABLED=1 OMP_TARGET_OFFLOAD=MANDATORY OMP_STACKSIZE=512M
unset LD_PRELOAD PYTHONPATH
echo "job=${SLURM_JOB_ID} vasp=${VASP_BIN} sha256=$(sha256sum "${VASP_BIN}" | cut -c1-16)"
# Clear locks left by jobs that are no longer running (e.g. hit the time limit); skip if squeue fails.
if q=$(squeue -u "$USER" -h -o %i); then
  running=" $(echo "$q" | tr '\n' ' ') "
  for l in "${DFT_ROOT}"/*/*/*/.lock; do
    [[ -f "$l" ]] || continue  # a directory .lock is an old-style claim whose owner may not be published yet
    j=$(cat "$l" 2>/dev/null) || continue
    [[ -n "$j" && "$running" != *" $j "* ]] && { rm -rf "$l"; echo "cleared stale lock $(dirname "$l") (job $j)"; }
  done
else
  echo "squeue failed; leaving existing locks untouched"
fi
worker() {
  local gpu=$1
  for inc in $(ls -d "${DFT_ROOT}"/*/*/*/INCAR 2>/dev/null | awk -v g="${gpu}" '{print (NR*7919+g*104729)%1000003, $0}' | sort -n | cut -d" " -f2); do
    d=$(dirname "$inc")
    [[ -e "$d/DONE" || -e "$d/FAILED" ]] && continue
    # Lock file carries its owner from the moment it exists: written under a private name, then hard-linked (fails if present).
    tmp="$d/.lock.${SLURM_JOB_ID}.${gpu}"
    echo "${SLURM_JOB_ID}" > "$tmp"
    ln -T "$tmp" "$d/.lock" 2>/dev/null || { rm -f "$tmp"; continue; }
    rm -f "$tmp"
    if [[ -e "$d/DONE" || -e "$d/FAILED" ]]; then rm -rf "$d/.lock"; continue; fi
    ( cd "$d" && timeout "${VASP_TIMEOUT:-3000}" srun --exclusive -N1 -n1 -c7 --gpus=1 --gpu-bind=closest "${VASP_BIN}" > vasp.out 2>&1 )
    rc=$?
    if [[ $rc -ne 0 ]] && grep -q "ZHEGV\|ZPOTRF\|EDDDAV" "$d/vasp.out" 2>/dev/null && ! grep -q "^ALGO = All" "$d/INCAR"; then
      # Davidson breakdown (typically overlapping atoms): one retry with the all-band CG solver, original kept as INCAR.orig.
      cp "$d/INCAR" "$d/INCAR.orig"; mv "$d/vasp.out" "$d/vasp.out.davidson"; sed -i 's/^ALGO = .*/ALGO = All/' "$d/INCAR"
      ( cd "$d" && timeout "${VASP_TIMEOUT:-3000}" srun --exclusive -N1 -n1 -c7 --gpus=1 --gpu-bind=closest "${VASP_BIN}" > vasp.out 2>&1 )
      rc=$?
    fi
    if [[ $rc -eq 0 ]] && grep -q "General timing" "$d/OUTCAR" 2>/dev/null; then touch "$d/DONE"; else echo "rc=$rc" > "$d/FAILED"; fi
    rm -rf "$d/.lock"
    echo "$(date +%T) gpu${gpu} $(basename "$d") rc=$rc"
  done
}
for g in 0 1 2 3 4 5 6 7; do worker $g & done
wait
