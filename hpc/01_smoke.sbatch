#!/bin/bash
#SBATCH --job-name=pitesqd_smoke
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8gb
#SBATCH --time=00:30:00
#SBATCH --output=logs/smoke_%j.log
# Unit tests + minutes-scale end-to-end run. Must pass before any benchmark is submitted.
set -euo pipefail
source "${REPO_DIR:-/scratch/data/${USER}/pite-sqd}/hpc/env.sh"
python -m pytest -q
pitesqd all configs/smoke.yaml --workers "${SLURM_CPUS_PER_TASK}"
