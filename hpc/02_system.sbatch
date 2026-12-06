#!/bin/bash
#SBATCH --job-name=pitesqd_system
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32gb
#SBATCH --time=04:00:00
#SBATCH --output=logs/system_%x_%j.log
# Builds integrals, CCSD amplitudes and the FCI reference once (cached in data/).
# Usage: sbatch hpc/02_system.sbatch configs/n2_eq_24q.yaml
set -euo pipefail
CONFIG="${1:?usage: sbatch hpc/02_system.sbatch CONFIG.yaml}"
source "${REPO_DIR:-/scratch/data/${USER}/pite-sqd}/hpc/env.sh"
# PySCF FCI is multithreaded: give it all allocated cores for this step only.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
pitesqd system "${CONFIG}"
