# Commands

GitHub user: `Sumitchongder`. Laptop: Windows PowerShell. HPC: IITJ (`ssh m25iqt013@hpclogin.iitj.ac.in`),
code and data in `/scratch/data/m25iqt013/pite-sqd`. **Nothing heavier than git/ls/cat/tail/grep/
sbatch/squeue/sacct runs on the login node; every computation goes through `sbatch`.**

## 1. Create the GitHub repository (laptop, once)
1. On github.com: New repository → name `pite-sqd`, Public, **no** README/.gitignore/licence (the zip has them).
2. PowerShell:
```powershell
mkdir E:\Projects -Force | Out-Null
Expand-Archive -Force E:\Downloads\pite-sqd.zip -DestinationPath E:\Projects
cd E:\Projects\pite-sqd
git init -b main
git add .
git commit -m "pite-sqd: PITE vs LUCJ vs SKQD samplers for SQD (pipeline, configs, HPC, QPU notebook)"
git remote add origin https://github.com/Sumitchongder/pite-sqd.git
git push -u origin main
```
Optional local environment (needs Python 3.11+):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,hardware]"
pytest -q
```

## 2. HPC setup (once)
```bash
ssh m25iqt013@hpclogin.iitj.ac.in
cd /scratch/data/m25iqt013
git clone https://github.com/Sumitchongder/pite-sqd.git
cd pite-sqd
mkdir -p logs
sbatch hpc/00_setup_env.sbatch          # builds /scratch/data/m25iqt013/venvs/pitesqd
squeue -u $USER                          # wait until it disappears
tail -n 5 logs/setup_*.log               # expect: OK 0.1.0 ...
sbatch hpc/01_smoke.sbatch               # 38 unit tests + smoke run
tail -n 30 logs/smoke_*.log
```

## 3. Kill test first (weeks 3-5)
```bash
cd /scratch/data/m25iqt013/pite-sqd && git pull
bash hpc/submit_all.sh configs/hubbard10_u4.yaml configs/n2_eq_24q.yaml
squeue -u $USER
tail -f logs/bench_bench_hubbard10_u4_*.log        # Ctrl-C to stop watching
```
When both are done (still on the login node, this only reads files):
```bash
cat results/hubbard10_u4/REPORT.md
cat results/n2_eq_24q/REPORT.md
```
The summary script is light but runs Python, so submit it:
```bash
sbatch -p test -t 00:10:00 -c 1 -N 1 -n 1 --wrap "source hpc/env.sh && python scripts/summarize.py results" -o logs/summary_%j.log
cat results/SUMMARY.md
```
Decision: CONTINUE if any paper system passes; otherwise STOP and write up the negative result.

## 4. Remaining systems (weeks 6-8)
```bash
bash hpc/submit_all.sh configs/hubbard10_u8.yaml configs/n2_str_24q.yaml configs/h2o_eq_24q.yaml configs/h2o_str_24q.yaml configs/hubbard6_u4.yaml
# large systems on the long partition, fewer workers, more memory:
sbatch -p small -t 1-00:00:00 --mem=128gb -c 8 -J hubbard14 hpc/02_system.sbatch configs/hubbard14_u4.yaml
sbatch -p small -t 2-00:00:00 --mem=128gb -c 8 -J hubbard14 --dependency=singleton hpc/03_bench.sbatch configs/hubbard14_u4.yaml
sbatch -p small -t 1-00:00:00 --mem=128gb -c 8 -J n2_32 hpc/02_system.sbatch configs/n2_eq_32q.yaml
sbatch -p small -t 3-00:00:00 --mem=160gb -c 8 -J n2_32 --dependency=singleton hpc/03_bench.sbatch configs/n2_eq_32q.yaml
```
(`--dependency=singleton` makes the second job wait for the first, which has the same name; if your cluster rejects it,
submit the bench job after the system job has finished.)

Copy results to the laptop (PowerShell):
```powershell
cd E:\Projects\pite-sqd
scp -r m25iqt013@hpclogin.iitj.ac.in:/scratch/data/m25iqt013/pite-sqd/results ./results_hpc
```

## 5. Hardware (week 9)
Freeze the hardware settings from the noiseless 12-qubit benchmark (HPC):
```bash
sbatch -p test -t 00:10:00 -c 1 -N 1 -n 1 --wrap "source hpc/env.sh && python scripts/select_hw_params.py results/hubbard6_u4 --hw-budget 1000" -o logs/hwparams_%j.log
cat results/hubbard6_u4/hw_params.json
mkdir -p configs/hardware && cp results/hubbard6_u4/hw_params.json configs/hardware/hubbard6_u4_params.json
git add configs/hardware/hubbard6_u4_params.json && git commit -m "Freeze hardware sampler settings" && git push
```
Noise rehearsal of the exact circuits (HPC, optional but recommended):
```bash
sbatch hpc/04_noise_sim.sbatch --shots 2000 --params configs/hardware/hubbard6_u4_params.json
```
Save the IBM account once on the laptop. The key is typed into a hidden prompt and never written to a file in the repo:
```powershell
cd E:\Projects\pite-sqd; git pull
$s = Read-Host "IBM Quantum API key" -AsSecureString
$env:T = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($s))
$c = Read-Host "Instance CRN" -AsSecureString
$env:C = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($c))
python -c "import os; from qiskit_ibm_runtime import QiskitRuntimeService as S; S.save_account(channel='ibm_quantum_platform', token=os.environ['T'], instance=os.environ['C'], overwrite=True, set_as_default=True); print('saved')"
Remove-Item Env:T, Env:C
```
Run (dry run first, then one QPU job; 9 circuits x 10,000 shots, estimated ~60 s):
```powershell
python scripts/run_qpu.py --mode ideal --shots 2000 --params configs/hardware/hubbard6_u4_params.json
python scripts/run_qpu.py --mode qpu --backend ibm_fez --shots 10000 --max-seconds 300 --params configs/hardware/hubbard6_u4_params.json
```
or open `notebooks/qpu_execution.ipynb`. If the session drops after submission:
```powershell
python scripts/run_qpu.py --mode qpu --resume results/qpu/<folder> --params configs/hardware/hubbard6_u4_params.json
```
Check your remaining QPU time on quantum.cloud.ibm.com before submitting (Open plan: 10 min per month).

## 6. Paper
```bash
cd paper && latexmk -pdf main.tex
```
Every number comes from `results/*/benchmark.json` and the hardware `summary.json`; the red `[pending]`
markers must all be replaced before submission.
