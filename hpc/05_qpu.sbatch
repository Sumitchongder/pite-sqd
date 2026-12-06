#!/bin/bash
#SBATCH --job-name=pitesqd_qpu
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=04:00:00
#SBATCH --output=logs/qpu_%j.log
# Hardware run from a compute node (PySCF/ffsim do not run on Windows).
# Credentials: put the key and CRN in ~/.ibm_pending with the read -s commands in docs/commands.md;
# this job saves the account, deletes the file and never prints the secrets.
# Usage: sbatch hpc/05_qpu.sbatch            (env: PARAMS, BACKEND, SHOTS)
#        sbatch hpc/05_qpu.sbatch --resume results/qpu/<folder>
set -euo pipefail
source "${REPO_DIR:-/scratch/data/${USER}/pite-sqd}/hpc/env.sh"
if [ -f "${HOME}/.ibm_pending" ]; then
  python - <<'PY'
from pathlib import Path
from qiskit_ibm_runtime import QiskitRuntimeService as S
p = Path.home() / ".ibm_pending"
token, crn = (line.strip() for line in p.read_text().splitlines()[:2])
S.save_account(channel="ibm_quantum_platform", token=token, instance=crn, overwrite=True, set_as_default=True)
p.unlink()
print("account saved; ~/.ibm_pending removed")
PY
  chmod 600 "${HOME}/.qiskit/qiskit-ibm.json"
fi
python -c "from qiskit_ibm_runtime import QiskitRuntimeService as S; print('backends:', [b.name for b in S().backends(simulator=False, operational=True)])"
PARAMS="${PARAMS:-results/hubbard6_u4/hw_params.json}"
if [ "${1:-}" != "--resume" ]; then
  python scripts/run_qpu.py --mode ideal --shots 2000 --params "${PARAMS}"
fi
python scripts/run_qpu.py --mode qpu --backend "${BACKEND:-ibm_fez}" --shots "${SHOTS:-20000}" --max-seconds 300 --params "${PARAMS}" "$@"
