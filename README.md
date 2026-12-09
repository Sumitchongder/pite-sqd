# pite-sqd

[![arXiv](https://img.shields.io/badge/arXiv-2612.12947-b31b1b.svg)](https://arxiv.org/abs/2612.12947)
[![DOI](https://img.shields.io/badge/DOI-10.48550%2FarXiv.2612.12947-blue.svg)](https://doi.org/10.48550/arXiv.2612.12947)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

Code and analysis for **S. T. Chongder, "Probabilistic imaginary-time evolution as a sampler for sample-based
quantum diagonalization: an equal-shot and gate-cost benchmark", [arXiv:2612.12947](https://arxiv.org/abs/2612.12947) (2026).**

An equal-shot comparison of three ways to generate the configurations that SQD diagonalizes over: LUCJ
circuits, sample-based Krylov (SKQD) states, and probabilistic imaginary-time evolution (PITE) with ancilla
post-selection, counting every rejected PITE shot against the budget, plus a two-qubit-gate cost comparison
and a hardware test on two IBM Heron processors.

| | |
| --- | --- |
| Question | At a fixed number of circuit executions, do 1-2 PITE steps give a lower SQD energy than LUCJ or SKQD samples, for which systems, and does the answer survive counting two-qubit gates? |
| Systems | Hubbard rings (20, 28 qubits), N2 and H2O at equilibrium and stretched (24 qubits), N2 bond scan 1.10-2.40 A (24 qubits), N2 (32 qubits); 12-qubit Hubbard ring on ibm_fez and ibm_kingston |
| Protocol | settings selected by SQD energy on independent sample sets, evaluated on fresh sets; bootstrap CIs; decision rule fixed in `docs/research_plan.md` before the main runs; every later change in `docs/deviations.md` |
| Findings | PITE needs fewer executions than CCSD-initialized LUCJ for stretched N2 (ratio 4.25 at 2.00 A, 1.5-11.3 over 1.30-2.40 A), never fewer than SKQD; counting two-qubit gates reverses the PITE-LUCJ result; the number of distinct strings a sampler finds is predicted by its string distribution (median deviation 1.3%) |
| Data | all benchmark outputs, logs and hardware counts: archive attached to [release v1.0](https://github.com/Sumitchongder/pite-sqd/releases/tag/v1.0) |

## Citation
```bibtex
@misc{chongder2026pitesqd,
  title         = {Probabilistic imaginary-time evolution as a sampler for sample-based quantum diagonalization: an equal-shot and gate-cost benchmark},
  author        = {Chongder, Sumit Tapas},
  year          = {2026},
  eprint        = {2612.12947},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  doi           = {10.48550/arXiv.2612.12947}
}
```

## Reproduce the paper's figures and tables
```bash
# unpack the release archive into ./results and ./logs, then
python paper/analysis/lucj_variants.py results 1000
python paper/analysis/make_assets.py results logs      # -> paper/figures, paper/tables, paper/numbers.json
```

## Install
```bash
pip install -e ".[dev,hardware]"     # Python >= 3.10
pytest -q                            # 52 tests
pitesqd all configs/smoke.yaml       # end-to-end in seconds
```

## Run one system
```bash
pitesqd all configs/hubbard10_u4.yaml --workers 16
```
writes `results/hubbard10_u4/`: `runs.csv` (every SQD run), `samplers.json` (success probability,
ground-state overlap and energy of every setting), `benchmark.json` (selection, curves, shots to target,
kill test), `REPORT.md` and `figures/`. `python scripts/summarize.py results` gives the cross-system
table and the overall kill-test decision.

## Hardware
`notebooks/qpu_execution.ipynb` or `scripts/run_qpu.py` runs LUCJ, SKQD and PITE circuits for the
12-qubit Hubbard ring in one IBM Runtime job with equal executions per sampler, then SQD (strict
post-selection and configuration recovery), the ancilla-as-error-flag analysis and energy-versus-shots
curves. `--mode ideal` / `--mode simulate` run the identical pipeline on noiseless / noisy simulators.

## Layout
```
src/pitesqd/
  systems.py     molecules (PySCF active spaces) and Hubbard rings; HF/MP2/CCSD/FCI references
  linalg.py      Chebyshev exp(-iHt), cos(x(H-E)), exp(-tau H) on ffsim linear operators
  samplers.py    LUCJ, SKQD, PITE (cosine form of first-order PITE), ideal ITE, ground state
  sqd.py         shot accounting (rejected shots count) and SQD via qiskit-addon-sqd
  benchmark.py   selection/evaluation protocol, shots to target, kill test
  circuits.py    Qiskit circuits: HF, LUCJ, Trotterized SKQD and PITE (verified against exact states)
  hardware.py    one-job hardware/simulator experiment and analysis
  report.py      figures and Markdown report
configs/         one YAML per system (grids and decision rule fixed in the plan)
hpc/             IITJ Slurm scripts (setup, smoke, system, benchmark, noise simulation)
scripts/         run_qpu.py, select_hw_params.py, summarize.py
notebooks/       qpu_execution.ipynb
docs/            research_plan.md, methods.md, commands.md
paper/           manuscript skeleton (methods written; results pending) and verified references
```

## Reproducibility
Random streams are keyed by (system, family, setting, budget, phase, seed), so adding settings never
changes existing numbers. `provenance.json` records the git commit and package versions of every run.

## Citation
See `CITATION.cff`. Builds on SQD (Robledo-Moreno et al., Sci. Adv. 2025), SKQD (arXiv:2501.09702),
PITE (Kosugi et al., PRR 2022; Nishi et al., PRR 2023), ffsim, PySCF and qiskit-addon-sqd.

Licence: Apache-2.0.
