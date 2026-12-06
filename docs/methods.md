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
union is used for both spins (closed under spin flip). The subspace is the Cartesian product, solved by
`qiskit_addon_sqd.fermion.solve_fermion`; the reported energy adds the core energy. The ground-state
weight in the subspace is `sum |c_FCI[a, b]|^2` over the product.

## Hyper-parameter selection
Per family and budget: lowest mean SQD energy on the selection seeds (variational, reference-free);
then evaluation on fresh seeds. Shots to a target error: log-log interpolation on the monotone
(running-minimum) envelope of the mean evaluation error.

## Circuits (Hubbard, site basis)
`T = W diag(eps) W^T`; `exp(-i th K) = R(W) exp(-i th sum eps n) R(W)^dag` with ffsim orbital
rotations; the diagonal parts (orbital energies, on-site U, shift) are exact products of commuting Z
rotations. Second-order Trotter by default. HF in the site basis: `PrepareSlaterDeterminantJW` with
the RHF coefficients; LUCJ: HF + `UCJOpSpinBalancedJW` (MO basis) + orbital rotation to the site basis.
Verified against exact ffsim states (fidelity > 1 - 1e-5 with 30 Trotter steps).
