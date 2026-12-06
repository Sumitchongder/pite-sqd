#!/bin/bash
# Submit system -> benchmark job pairs. Run from the repository root on the login node: it only calls sbatch.
#   bash hpc/submit_all.sh configs/hubbard10_u4.yaml configs/n2_eq_24q.yaml
# The QOS allows 16 CPUs per user, so jobs run one after another; the queue handles that.
set -euo pipefail
[ "$#" -ge 1 ] || { echo "usage: bash hpc/submit_all.sh CONFIG.yaml [CONFIG.yaml ...]"; exit 1; }
mkdir -p logs
prev=""
for cfg in "$@"; do
  [ -f "${cfg}" ] || { echo "no such config: ${cfg}"; exit 1; }
  name=$(basename "${cfg}" .yaml)
  dep=${prev:+--dependency=afterany:${prev}}
  s=$(sbatch --parsable ${dep} -J "sys_${name}" hpc/02_system.sbatch "${cfg}")
  b=$(sbatch --parsable --dependency=afterok:${s} -J "bench_${name}" hpc/03_bench.sbatch "${cfg}")
  echo "${name}: system job ${s}, bench job ${b}"
  prev=${b}
done
echo "Monitor with: squeue -u \$USER ; tail -f logs/bench_bench_<name>_<jobid>.log"
