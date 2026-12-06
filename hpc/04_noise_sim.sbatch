#!/bin/bash
#SBATCH --job-name=pitesqd_noise
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32gb
#SBATCH --time=04:00:00
#SBATCH --output=logs/noise_%j.log
# Noisy simulation (Aer + FakeFez noise model) of the exact hardware circuits: noise study and
# rehearsal of the QPU analysis. Usage: sbatch hpc/04_noise_sim.sbatch [--shots 2000] [--params FILE]
set -euo pipefail
source "${REPO_DIR:-/scratch/data/${USER}/pite-sqd}/hpc/env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
python scripts/run_qpu.py --mode ideal "$@"
python scripts/run_qpu.py --mode simulate "$@"
