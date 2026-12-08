# Methods (implementation notes)

## State simulation
States live in ffsim's fixed-particle-number basis (index `ia * nb + ib`, PySCF string order).
The Hamiltonian is an `ffsim.linear_operator`; no dense matrix is formed. Matrix functions use
Chebyshev expansions on Lanczos spectral bounds padded by 2% of the width (`linalg.py`):

* `exp(-i t H) v`: Jacobi-Anger, coefficients `2 (-i)^k J_k(t r)`;
* `cos(x (H - E)) v`: forward and backward sums from one recursion;
* `exp(-tau (H - E)) v`: exponentially scaled modified Bessel `ive`.

The truncation is checked at run time (tail < 1e-13 of the largest coefficient). Unit tests compare all
three against dense `scipy.linalg` results.

## PITE
First-order PITE (Kosugi et al. 2022; Nishi et al. 2023, Eq. 8) applies, for ancilla outcome 0,
`f(H) = gamma [cos(x(H-E)) - sin(x(H-E))/s]`, `s = tan(phi)`, `gamma = sin(phi)`. Since
`sin(phi) cos(y) - cos(phi) sin(y) = sin(phi - y) = cos(y + pi/2 - phi)`, this is `cos(x (H - E_c))` with
`E_c = E + (phi - pi/2)/x`; the optimal-shift choice of Nishi et al. (Eq. 20) is the special case
centred at the ground energy. We therefore parametrise PITE by `(x, E_c)`. Success probability
`P = ||f^K psi||^2`. Hardware circuit per step: `H_a exp(-i x (H - E_c) (x) Z_a) H_a`; with
`exp(-i x A (x) Z_a) = |0><0| e^{-ixA} + |1><1| e^{ixA}`, the ancilla-0 branch is
`(e^{-ixA} + e^{ixA})/2 = cos(xA)` exactly (test: `tests/test_circuits.py`).

## Shot accounting
`draw()` splits S executions over the circuits by weight (largest-remainder rounding); each circuit
returns `Binomial(n, accept)` samples drawn from `|state|^2`. Executions, not accepted samples, are the
budget.

## SQD
Distinct sampled configurations give distinct alpha and beta strings; for `N_alpha = N_beta` their
union is used for both spins (closed under spin flip). The subspace is the Cartesian product; the SQD
energy is the lowest eigenvalue of the projected Hamiltonian P H P plus the core energy. If every string
was sampled, the subspace is the full space and the FCI energy is returned. The ground-state weight in
the subspace is `sum |c_FCI[a, b]|^2` over the product.

* Molecules: `qiskit_addon_sqd.fermion.solve_fermion` (PySCF selected-CI Davidson).
* Hubbard in the site basis (two-body part diagonal in the sampling basis, detected from the integrals):
  `solve_diag_coulomb`. With C the |A| x |B| coefficient matrix, P H P C = Ta C + C Tb^T + D * C (Ta, Tb:
  one-body hopping on the sampled strings, PySCF string signs; D: diagonal two-body energy). Only hopping
  couples configurations, so P H P is block diagonal over pairs of connected components of the hopping
  graphs on A and B. Each block is diagonalised exactly (dense up to dimension 1500, else ARPACK Lanczos
  from a positive start vector, tol 1e-12); blocks are visited in order of a Gershgorin lower bound and the
  search stops when no remaining block can be lower. Reason: `solve_fermion` starts Davidson on the single
  lowest-diagonal configuration and, when P H P has uncoupled blocks, can return the lowest state of one
  block only (tests/test_sqd.py shows cases off by > 0.5 Ha on sparse random Hubbard subspaces; molecular
  subspaces agreed with dense diagonalisation to 1e-10). `scripts/check_sqd_solver.py` replays the
  benchmark draws: for Hubbard it compares `solve_fermion` with the block solver; for molecules it compares
  the stored energies (runs.csv) with `solve_selected_ci_lanczos` (same selected-CI sigma vector; dense up
  to dimension 1500, else Lanczos from a dense start vector). Replayed subspaces are matched to runs.csv by
  dimension, string count, distinct-sample count and ground-state weight; mismatches are excluded and counted.

## Hyper-parameter selection
Per family and budget: lowest mean SQD energy on the selection seeds (variational, reference-free);
then evaluation on fresh seeds. Shots to a target error: log-log interpolation on the monotone
(running-minimum) envelope of the mean evaluation error, with errors floored at 1e-9 Ha (an exactly-zero
error, when the whole space was sampled, has no logarithm). `scripts/s2t_sensitivity.py` repeats the
kill-test numbers with other floors, linear-in-error interpolation and no interpolation.

## Circuits (Hubbard, site basis)
`T = W diag(eps) W^T`; `exp(-i th K) = R(W) exp(-i th sum eps n) R(W)^dag` with ffsim orbital
rotations; the diagonal parts (orbital energies, on-site U, shift) are exact products of commuting Z
rotations. Second-order Trotter by default. HF in the site basis: `PrepareSlaterDeterminantJW` with
the RHF coefficients; LUCJ: HF + `UCJOpSpinBalancedJW` (MO basis) + orbital rotation to the site basis.
Verified against exact ffsim states (fidelity > 1 - 1e-5 with 30 Trotter steps).
