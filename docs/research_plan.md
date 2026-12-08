# Research plan: imaginary-time-filtered sampling for SQD

Fixed on 2026-12-06, before the full runs. Changes after this date are listed at the end with the reason.

## Gap
SQD (Robledo-Moreno et al., Sci. Adv. 11, eadu9991, 2025) is only as good as the configurations its
samples contain. Samples come from CCSD-initialised LUCJ circuits, time-evolved Krylov states (SKQD,
arXiv:2501.09702), amplitude amplification (arXiv:2605.02565), auxiliary-field circuits
(arXiv:2609.01264) or a DMRG-derived unitary filter (FSQD, arXiv:2605.28040, spin chains only).
Probabilistic imaginary-time evolution (PITE; Kosugi et al., PRR 4, 033121, 2022) is a non-variational
filter with a built-in success flag. A literature search on 2026-12-06 found no study of PITE (or any
post-selected imaginary-time filter) as an SQD sampler at equal shots.

## Question
At a fixed number of circuit executions (rejected PITE shots included), do samples drawn after one or
two PITE steps give a lower SQD energy than LUCJ or SKQD samples, and for which systems?

## Claim to test
PITE filtering raises the sampled weight on the configurations that matter enough to offset its
success-probability cost, for a stated class of systems. The paper reports where it does and where it
does not. A known counter-argument (Reinholdt et al., JCTC 21, 6811, 2025; SQD-AA) is that states close
to the ground state concentrate samples on few configurations; the `Ground` and `ITE-ideal` references
test this directly.

## Systems
| config | system | qubits | FCI dim |
| --- | --- | --- | --- |
| hubbard10_u4 / hubbard10_u8 | Hubbard ring, 10 sites, half filling, U/t = 4, 8 | 20 | 63,504 |
| n2_eq_24q / n2_str_24q | N2 1.10 / 2.00 A, cc-pVDZ (10e,12o) | 24 | 627,264 |
| h2o_eq_24q / h2o_str_24q | H2O eq. / both O-H x2, cc-pVDZ (8e,12o) | 24 | 245,025 |
| hubbard14_u4 | Hubbard ring, 14 sites, U/t = 4 | 28 | 11,778,624 |
| n2_eq_32q | N2 1.10 A, cc-pVDZ (10e,16o), reduced grid | 32 | 19,079,424 |
| hubbard6_u4 | Hubbard ring, 6 sites (hardware companion) | 12 | 400 |

**Scope change from the original 12-20-qubit plan.** The 12- and 16-qubit pilots (hubbard6_u4,
n2_eq_16q, n2_str_16q) showed that the SQD subspace, the product of the distinct sampled alpha and beta
strings, reaches the full Hilbert space after 300 shots (12 qubits) or 1e4-1e5 shots (16 qubits), so
every sampler converges and the comparison has no resolving power. The comparison therefore uses
20-32 qubits, where FCI references are still affordable on the cluster.

## Samplers (families and grids; see configs/)
* LUCJ: 1-2 layers, heavy-hex or all-to-all pairs, plain or compressed CCSD initialisation.
* SKQD: Krylov dimension 2/4/8, dt = {0.5,1,2,4} pi/W.
* PITE: base HF or LUCJ, 1-2 steps, strength x = {0.5,1,2,4}/sigma, centre = CCSD energy.
* PITE-centre (ablation): centre = HF, MP2 or exact energy (oracle).
* ITE-ideal and Ground: idealised references (not implementable as stated).

## Metrics
* SQD energy error versus circuit executions (rejected shots included); shots to 10, 5, 1.6, 1 mHa.
* Ground-state weight inside the subspace versus subspace dimension.
* PITE success probability versus shot saving relative to LUCJ.

## Protocol
Selection on 3 sample sets per budget by lowest mean SQD energy (variational, no reference needed);
evaluation on 10 fresh sample sets. Label-keyed random streams.

## Kill test (pre-registered)
Per system: ratio = shots(LUCJ) / shots(PITE) to reach 1.6 mHa on the evaluation sets.
Decision (scripts/summarize.py): **continue** to the sweeps and hardware if the ratio is >= 1.5 on at
least one 20-32-qubit system; otherwise **stop** and write up the negative result. Either outcome is
reported in full, together with the PITE-vs-SKQD comparison (secondary, no threshold).

## Hardware (week 9)
12-qubit Hubbard ring (13 qubits with the ancilla), one Runtime job: LUCJ, SKQD (3 Krylov circuits)
and PITE (1 step, 1 Trotter step), equal executions per sampler. Settings frozen from the noiseless
benchmark of the same system (scripts/select_hw_params.py) and committed before the job. Measured:
strict and configuration-recovery SQD errors, PITE acceptance, valid-particle-number fraction for
accepted versus rejected PITE shots (ancilla as an error flag), energy versus shots by subsampling.
Expected two-qubit gates on Heron (FakeFez transpilation): LUCJ ~140, SKQD up to ~490, PITE ~560;
the PITE circuit may be dominated by noise, which is itself a reportable result. At 12 qubits the
subspace saturates quickly, so the hardware part tests noise robustness, not scaling.

## Timeline (12 weeks)
| weeks | work |
| --- | --- |
| 1-2 | pipeline validated against FCI; 16-qubit pilot (done) |
| 3-5 | 20-24-qubit benchmarks, kill test (week 5) |
| 6-8 | full sweeps incl. 28/32 qubits, ablations (centre, steps, Trotter error with circuits) |
| 9 | noise simulation, hardware run |
| 10-12 | paper (arXiv, then journal) |

## Risks
* PITE circuits are deeper than LUCJ; noise may erase the filter on hardware.
* Crowded area: re-check arXiv weekly (search "sample-based quantum diagonalization", "QSCI", "imaginary-time" + "SQD").
* CCSD may not converge for stretched geometries; LUCJ then uses MP2 amplitudes (reported).

## Changes after 2026-12-06
* 2026-12-07, hubbard14_u4 (28 qubits): shot budgets capped at 1e5 (as for n2_eq_32q). With budgets up to 1e6
  the first four settings (LUCJ, whose samples fill SQD subspaces of ~1e7 configurations at 1e6 shots) had not
  finished after 17 h, which would not fit the 5-day partition limit. Decided before any 28-qubit result existed.
* 2026-12-07, 28- and 32-qubit systems: the lower spectral bound uses the known ground energy (padded by 5% of
  the width) instead of a second Lanczos run, to save hours of single-node time; it only rescales the SKQD
  time step dt = c pi / W by a few percent. The 20- and 24-qubit runs are unchanged.
* CCSD did not converge for hubbard14_u4; as pre-specified, LUCJ uses MP2 amplitudes and the PITE centre uses
  the MP2 energy for this system.
* 2026-12-07, Hubbard systems: SQD energies come from the exact block solver `solve_diag_coulomb`
  (docs/methods.md) instead of `solve_fermion`. Two reasons: (1) `solve_fermion` can return the lowest
  state of one uncoupled block of the projected Hamiltonian rather than its lowest eigenvalue, which is the
  quantity the protocol defines as the SQD energy; (2) at 28 qubits it takes tens of minutes per
  near-full subspace (about 10x slower than the block solver at 4e6 configurations), so hubbard14_u4 would
  not finish within the partition limit. The hubbard14_u4 job started on 2026-12-07 was cancelled before any
  setting had finished and rerun with the new solver; hubbard10_u4 and hubbard10_u8 are rerun with it too,
  and `scripts/check_sqd_solver.py` reports the per-subspace differences from the first runs. Molecular
  systems are unchanged.
* 2026-12-08, all systems, shots-to-target: the pre-registered log-log interpolation did not say what to do
  with an error of exactly zero (the whole space sampled; returned exactly since the full-space shortcut) or a
  tiny negative one (solver round-off); the code then returned the next grid budget, a step instead of an
  interpolation. Found when LUCJ on hubbard10_u4 moved from 3.2e3 to exactly 1e4 shots after the rerun
  (kill ratio 0.505 -> 1.56) although no LUCJ subspace at or above 1e3 shots had changed by more than 1 uHa (scripts/check_sqd_solver.py).
  Errors are now floored at 1e-9 Ha (PySCF's selected-CI convergence tolerance) before interpolating, for
  every system (benchmark.json recomputed from runs.csv with `pitesqd summary`; no SQD rerun).
  `scripts/s2t_sensitivity.py` reports the kill ratio for floors 1e-12 and 1e-6 Ha, for linear-in-error
  interpolation and for no interpolation (first grid budget), and the paper reports this table.

## Secondary analyses added 2026-12-08 (after the primary results, before any of their own results)
These are not part of the pre-registered kill test. They are fixed here before they are run.

### N2 bond-length scan (24 qubits)
Configs n2_r130_24q, n2_r150_24q, n2_r170_24q, n2_r240_24q (R = 1.30, 1.50, 1.70, 2.40 A) join n2_eq_24q
(1.10 A) and n2_str_24q (2.00 A). Same basis, active space, budget grid, seeds, sampler grid and selection
rule; CCSD -> MP2 fallback as before.
* H1: the ratio shots(LUCJ)/shots(PITE) at 1.6 mHa grows with R. Test: Spearman rank correlation between R
  and the ratio over the six geometries (reported with its value, no significance claim from n = 6), and
  the ratio with its bootstrap 95% CI at every R.
* H2: the ratio tracks the quality of the CCSD-initialised LUCJ state. Test: rank correlation of the ratio
  with the LUCJ ground-state overlap and with |E_CCSD - E_FCI| (samplers.json, benchmark.json) across R.
* H3: SKQD needs fewer shots than PITE at every R (bootstrap CI of SKQD/PITE below 1).
Any outcome is reported, including a non-monotonic one.

### Mechanism (scripts/mechanism.py)
For the selected settings: distinct sampled strings, subspace dimension and ground-state weight outside the
subspace against executions; string tail weight 1 - max_s q_s and expected distinct strings at the budget.
Expectation: samplers closer to the ground state (Ground, ITE-ideal, strong PITE filters) put more weight on
the dominant string, discover fewer strings per shot and need more shots.

### Gate cost (scripts/gate_costs.py)
Two-qubit gates per execution after transpilation to FakeFez (optimization level 1), and shots x gates to
the targets. LUCJ exact; SKQD and PITE lower bounds (one first-order Trotter step per dt / per filter
application; double factorization truncated at 1e-3). Reported next to the equal-shot results, not instead.
