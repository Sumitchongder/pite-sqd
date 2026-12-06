#!/bin/bash
#SBATCH --job-name=pitesqd_bench
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32gb
#SBATCH --time=04:00:00
#SBATCH --output=logs/bench_%x_%j.log
# Equal-shot benchmark of all samplers + report, figures and kill test for one system.
# Usage: sbatch hpc/03_bench.sbatch configs/n2_eq_24q.yaml [--set bench.eval_seeds=20]
# 28- and 32-qubit systems: sbatch -p small -t 2-00:00:00 --mem=128gb --cpus-per-task=8 hpc/03_bench.sbatch CONFIG
set -euo pipefail
CONFIG="${1:?usage: sbatch hpc/03_bench.sbatch CONFIG.yaml [pitesqd options]}"
shift || true
source "${REPO_DIR:-/scratch/data/${USER}/pite-sqd}/hpc/env.sh"
# the main process (spectral bounds) may use all cores; workers are set to one thread each in the code
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
# rerunning the same command after a timeout resumes from results/<name>/partial.jsonl
pitesqd all "${CONFIG}" --workers "${SLURM_CPUS_PER_TASK}" "$@"
