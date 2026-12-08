"""Shot-level sampling and sample-based quantum diagonalization (SQD).

Sampling counts every circuit execution against the budget: a circuit that is
run ``n`` times with acceptance probability ``p`` returns ``Binomial(n, p)``
configurations. The SQD step follows Robledo-Moreno et al. (2025): the
subspace is the Cartesian product of the distinct alpha and beta strings that
were sampled (their union when ``n_alpha == n_beta``, which keeps the
subspace closed under spin flip), and the Hamiltonian is diagonalised in it.
Molecular Hamiltonians use ``qiskit_addon_sqd.fermion.solve_fermion``. Hubbard
Hamiltonians in the site basis (two-body part diagonal in the sampling basis)
use the exact block solver :func:`solve_diag_coulomb`. Noiseless samples always have
the right particle numbers, so configuration recovery is not needed here; the
hardware path in ``hardware.py`` uses ``diagonalize_fermionic_hamiltonian``
with configuration recovery.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from pyscf import ao2mo
from pyscf.fci import cistring, direct_spin1, selected_ci
from qiskit_addon_sqd.fermion import solve_fermion
from scipy.sparse import csgraph

from .samplers import SamplerOutput
from .systems import System


@dataclass
class Samples:
    indices: np.ndarray  # distinct sampled configurations (ffsim index ia * nb + ib)
    counts: np.ndarray
    executions: int  # circuit executions (the shot budget actually spent)
    accepted: int  # executions that passed post-selection


def draw(output: SamplerOutput, shots: int, rng: np.random.Generator) -> Samples:
    """Spend ``shots`` circuit executions on the sampler and pool accepted samples."""
    weights = np.array([c.weight for c in output.circuits])
    alloc = np.floor(shots * weights).astype(int)
    for i in np.argsort(-(shots * weights - alloc))[: shots - alloc.sum()]:
        alloc[i] += 1
    pooled: dict[int, int] = {}
    accepted = 0
    for c, n in zip(output.circuits, alloc):
        if n == 0:
            continue
        n_acc = int(rng.binomial(n, c.accept)) if c.accept < 1.0 else int(n)
        accepted += n_acc
        if n_acc == 0:
            continue
        p = np.abs(c.state) ** 2
        p = p / p.sum()
        idx = rng.choice(len(p), size=n_acc, p=p)
        u, k = np.unique(idx, return_counts=True)
        for a, b in zip(u, k):
            pooled[int(a)] = pooled.get(int(a), 0) + int(b)
    keys = np.fromiter(pooled.keys(), dtype=np.int64, count=len(pooled))
    vals = np.fromiter(pooled.values(), dtype=np.int64, count=len(pooled))
    return Samples(keys, vals, int(alloc.sum()), accepted)


@dataclass
class SQDResult:
    energy: float | None  # None if no configuration was accepted
    error: float | None
    dim: int
    n_alpha: int
    n_beta: int
    gs_weight: float  # weight of the exact ground state inside the subspace
    distinct: int  # distinct sampled configurations
    executions: int
    accepted: int


def subspace_addresses(system: System, indices: np.ndarray, symmetrize_spin: bool = True) -> tuple[np.ndarray, np.ndarray]:
    nb = cistring.num_strings(system.norb, system.nelec[1])
    ia, ib = np.divmod(indices, nb)
    ua, ub = np.unique(ia), np.unique(ib)
    if symmetrize_spin and system.nelec[0] == system.nelec[1]:
        ua = ub = np.union1d(ua, ub)
    return ua, ub


# ---------------------------------------------------------------------------
# projected-Hamiltonian eigensolvers
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# exact solver for Hamiltonians whose two-body part is diagonal in the sampling basis (Hubbard, site basis)
# ---------------------------------------------------------------------------
DENSE_MAX = 1500  # blocks up to this dimension are diagonalised densely


def diag_coulomb_matrix(eri: np.ndarray) -> np.ndarray | None:
    """Return V with eri[p,p,q,q] = V[p,q] if eri has no other non-zero element, else None."""
    n = eri.shape[0]
    V = np.einsum("ppqq->pq", eri).copy()
    rest = eri.copy()
    idx = np.arange(n)
    rest[idx[:, None], idx[:, None], idx[None, :], idx[None, :]] = 0.0
    return V if np.max(np.abs(rest), initial=0.0) < 1e-12 else None


def _hopping_matrix(h1: np.ndarray, norb: int, nelec: int) -> sp.csr_matrix:
    """One-spin block of sum_pq h1[p,q] a+_p a_q on the strings of ``nelec`` electrons (PySCF ordering and signs)."""
    link = cistring.gen_linkstr_index(range(norb), nelec)  # link[str0] = [(p, q, str1, sign)]: a+_p a_q |str0> = sign |str1>
    n = link.shape[0]
    p, q, tgt, sgn = (link[:, :, k] for k in range(4))
    src = np.repeat(np.arange(n), link.shape[1])
    val = h1[p.ravel(), q.ravel()] * sgn.ravel()
    keep = val != 0
    return sp.csr_matrix((val[keep], (tgt.ravel()[keep], src[keep])), shape=(n, n))


def _occupations(norb: int, nelec: int, addrs: np.ndarray) -> np.ndarray:
    strs = cistring.addrs2str(norb, nelec, addrs)
    return ((np.asarray(strs)[:, None] >> np.arange(norb)) & 1).astype(float)


def _block_lowest(Ta: sp.csr_matrix, Tb: sp.csr_matrix, D: np.ndarray, tol: float) -> float:
    """Lowest eigenvalue of kron(Ta, 1) + kron(1, Tb) + diag(D.ravel()) for one connected block."""
    na, nb = D.shape
    if na * nb <= DENSE_MAX:
        H = np.kron(Ta.toarray(), np.eye(nb)) + np.kron(np.eye(na), Tb.toarray()) + np.diag(D.ravel())
        return float(np.linalg.eigvalsh(H)[0])
    TbT = Tb.T.tocsr()

    def matvec(x):
        C = np.ravel(x).reshape(na, nb)
        return (Ta @ C + (TbT.T @ C.T).T + D * C).ravel()

    op = spla.LinearOperator((na * nb, na * nb), matvec=matvec, dtype=float)
    v0 = 1.0 / (1.0 + D.ravel() - D.min())  # positive, weighted to low diagonal energies
    e = spla.eigsh(op, k=1, which="SA", v0=v0 / np.linalg.norm(v0), tol=tol, ncv=24, maxiter=5000, return_eigenvectors=False)
    return float(e[0])


def solve_diag_coulomb(system: System, ua: np.ndarray, ub: np.ndarray, V: np.ndarray, tol: float = 1e-12) -> float:
    """Lowest eigenvalue of P H P on span{|a>|b> : a in ua, b in ub} for H = h1 (one-body) + diagonal Coulomb V.

    With C the |ua| x |ub| coefficient matrix, (P H P) C = Ta C + C Tb^T + D * C, where Ta, Tb are the one-body
    blocks restricted to the sampled strings and D[a, b] is the diagonal two-body energy. This is the projected
    Hamiltonian that ``solve_fermion`` builds, applied in O(nnz * dim) per step.

    Only one-body terms couple configurations here, so P H P is block diagonal, with one block per pair of
    connected components of the hopping graphs on ua and on ub. Each block is diagonalised on its own (densely,
    or by Lanczos from a positive start vector) and the lowest block eigenvalue is returned. Diagonalising the
    whole subspace from a single start configuration, as ``solve_fermion`` does, can return the lowest state
    of one block only; ``tests/test_sqd.py`` compares both against dense diagonalisation.
    """
    norb, (na, nb) = system.norb, system.nelec
    cache = system.__dict__.setdefault("_sqd_cache", {})
    if ("hop", na, nb) not in cache:
        cache[("hop", na, nb)] = (_hopping_matrix(system.h1, norb, na), _hopping_matrix(system.h1, norb, nb))
    Ta_full, Tb_full = cache[("hop", na, nb)]
    Ta = Ta_full[ua][:, ua].tocsr()
    Tb = Tb_full[ub][:, ub].tocsr()
    xa, xb = _occupations(norb, na, ua), _occupations(norb, nb, ub)
    # chemists' notation: 1/2 sum_pq V_pq (n_p n_q - delta_pq n_p), n = n_alpha + n_beta
    da = 0.5 * np.einsum("ap,pq,aq->a", xa, V, xa) - 0.5 * xa @ np.diag(V)
    db = 0.5 * np.einsum("bp,pq,bq->b", xb, V, xb) - 0.5 * xb @ np.diag(V)
    D = da[:, None] + db[None, :] + xa @ V @ xb.T
    _, la = csgraph.connected_components(Ta, directed=False)
    _, lb = csgraph.connected_components(Tb, directed=False)
    comps_a = [np.flatnonzero(la == c) for c in range(la.max() + 1)]
    comps_b = [np.flatnonzero(lb == c) for c in range(lb.max() + 1)]
    norm_a = [float(abs(Ta[c][:, c]).sum(axis=1).max()) for c in comps_a]  # Gershgorin bounds on the block spectra
    norm_b = [float(abs(Tb[c][:, c]).sum(axis=1).max()) for c in comps_b]
    blocks = []
    for i, ca in enumerate(comps_a):
        for j, cb in enumerate(comps_b):
            Dij = D[np.ix_(ca, cb)]
            blocks.append((float(Dij.min()) - norm_a[i] - norm_b[j], i, j))
    best = np.inf
    for bound, i, j in sorted(blocks):  # blocks in order of their lower bound; stop when none can be lower
        if bound >= best:
            break
        ca, cb = comps_a[i], comps_b[j]
        best = min(best, _block_lowest(Ta[ca][:, ca], Tb[cb][:, cb], D[np.ix_(ca, cb)], tol))
    return best


# ---------------------------------------------------------------------------
# reference solver for any Hamiltonian (used to check molecular results)
# ---------------------------------------------------------------------------
def solve_selected_ci_lanczos(system: System, ua: np.ndarray, ub: np.ndarray, tol: float = 1e-12) -> float:
    """Lowest eigenvalue of P H P using PySCF's selected-CI sigma vector (the operator of ``solve_fermion``).

    Dense diagonalisation up to ``DENSE_MAX``, otherwise ARPACK Lanczos from a dense start vector with weight on
    every configuration, so that blocks of P H P that are not coupled to the lowest-diagonal configuration
    (e.g. other point-group irreps, or strings more than a double excitation away from all others) are
    included. Slower than ``solve_fermion``; used by ``scripts/check_sqd_solver.py``.
    """
    norb, nelec = system.norb, tuple(system.nelec)
    strs = (np.asarray(cistring.addrs2str(norb, nelec[0], ua)), np.asarray(cistring.addrs2str(norb, nelec[1], ub)))
    myci = selected_ci.SelectedCI()
    myci.verbose = 0
    h2e = ao2mo.restore(1, direct_spin1.absorb_h1e(system.h1, system.eri, norb, nelec, 0.5), norb)
    link = selected_ci._all_linkstr_index(strs, norb, nelec)
    hdiag = np.asarray(myci.make_hdiag(system.h1, system.eri, strs, norb, nelec, compress=True)).ravel()
    shape = (len(ua), len(ub))

    def matvec(x):
        x = np.ascontiguousarray(np.ravel(x), dtype=float)
        return np.asarray(myci.contract_2e(h2e, selected_ci._as_SCIvector(x.reshape(shape), strs), norb, nelec, link)).ravel()

    dim = hdiag.size
    if dim <= DENSE_MAX:
        M = np.column_stack([matvec(c) for c in np.eye(dim)])
        return float(np.linalg.eigvalsh(0.5 * (M + M.T))[0])
    v0 = np.random.default_rng(12345).uniform(0.5, 1.0, dim) / (1.0 + hdiag - hdiag.min())
    op = spla.LinearOperator((dim, dim), matvec=matvec, dtype=float)
    e = spla.eigsh(op, k=1, which="SA", v0=v0 / np.linalg.norm(v0), tol=tol, ncv=30, maxiter=5000, return_eigenvectors=False)
    return float(e[0])


def _diag_v(system: System) -> np.ndarray | None:
    cache = system.__dict__.setdefault("_sqd_cache", {})
    if "V" not in cache:
        cache["V"] = diag_coulomb_matrix(system.eri)
    return cache["V"]


def run_sqd(system: System, samples: Samples, symmetrize_spin: bool = True) -> SQDResult:
    if len(samples.indices) == 0:
        return SQDResult(None, None, 0, 0, 0, 0.0, 0, samples.executions, samples.accepted)
    norb, (na, nb_) = system.norb, system.nelec
    ua, ub = subspace_addresses(system, samples.indices, symmetrize_spin)
    n_a, n_b = cistring.num_strings(norb, na), cistring.num_strings(norb, nb_)
    if len(ua) == n_a and len(ub) == n_b:
        energy = system.fci_energy  # the subspace is the full space: SQD is FCI exactly
    elif (V := _diag_v(system)) is not None:
        energy = solve_diag_coulomb(system, ua, ub, V) + system.ecore
    else:
        sa = cistring.addrs2str(norb, na, ua)
        sb = cistring.addrs2str(norb, nb_, ub)
        e, *_ = solve_fermion((np.asarray(sa), np.asarray(sb)), system.h1, system.eri)
        energy = float(e) + system.ecore
    c0 = system.fci_vec.reshape(cistring.num_strings(norb, na), cistring.num_strings(norb, nb_))
    gsw = float(np.sum(np.abs(c0[np.ix_(ua, ub)]) ** 2))
    return SQDResult(
        energy=energy, error=energy - system.fci_energy, dim=len(ua) * len(ub), n_alpha=len(ua), n_beta=len(ub),
        gs_weight=gsw, distinct=len(samples.indices), executions=samples.executions, accepted=samples.accepted,
    )
