#!/bin/bash
# Submit system -> benchmark job pairs. Run from the repository root on the login node: it only calls sbatch.
#   bash hpc/submit_all.sh configs/hubbard10_u4.yaml configs/n2_eq_24q.yaml
# Each benchmark waits only for its own system job. The QOS (16 CPUs per user) makes the pairs run
# one after another by itself, so one failed system never blocks the other configs.
set -euo pipefail
[ "$#" -ge 1 ] || { echo "usage: bash hpc/submit_all.sh CONFIG.yaml [CONFIG.yaml ...]"; exit 1; }
mkdir -p logs
for cfg in "$@"; do
  [ -f "${cfg}" ] || { echo "no such config: ${cfg}"; exit 1; }
  name=$(basename "${cfg}" .yaml)
  s=$(sbatch --parsable -J "sys_${name}" hpc/02_system.sbatch "${cfg}")
  b=$(sbatch --parsable --dependency=afterok:${s} -J "bench_${name}" hpc/03_bench.sbatch "${cfg}")
  echo "${name}: system job ${s}, bench job ${b}"
done
echo "Monitor with: squeue -u \$USER ; tail -f logs/bench_bench_<name>_<jobid>.log"
