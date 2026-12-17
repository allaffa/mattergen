#!/bin/bash
#SBATCH -A LRN110
#SBATCH -J e1-finalize
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH -o /lustre/orion/lrn110/world-shared/mlupopa/MatterGen/mattergen/experiments/E1_chemical_fidelity/logs/finalize-%j.out
# Runs after the generation jobs (sbatch --dependency=afterany:<ids>); partial campaigns are reported as such.
bash /lustre/orion/lrn110/world-shared/mlupopa/MatterGen/mattergen/experiments/E1_chemical_fidelity/scripts/finalize.sh
