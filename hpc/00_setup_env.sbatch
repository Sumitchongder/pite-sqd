#!/bin/bash
#SBATCH --job-name=pitesqd_setup
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8gb
#SBATCH --time=01:00:00
#SBATCH --output=logs/setup_%j.log
# One-time: virtual environment in /scratch/data/$USER/venvs/pitesqd. Needs internet from the compute node.
set -euo pipefail
export PITESQD_SETUP=1
source "${REPO_DIR:-/scratch/data/${USER}/pite-sqd}/hpc/env.sh"
if ! curl -fsS --max-time 15 -o /dev/null https://pypi.org/simple/; then
  echo "ERROR: this compute node cannot reach pypi.org. Ask the HPC admins how packages should be installed."
  exit 2
fi
if [ ! -f "${VENV_DIR}/bin/activate" ]; then
  mkdir -p "$(dirname "${VENV_DIR}")"
  python -m venv "${VENV_DIR}"
fi
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip wheel
python -m pip install -e ".[dev,hardware]"
python -c "import pitesqd, ffsim, pyscf, qiskit, qiskit_addon_sqd; print('OK', pitesqd.__version__, pyscf.__version__, qiskit.__version__)"
