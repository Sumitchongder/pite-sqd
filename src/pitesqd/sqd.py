"""Shot-level sampling and sample-based quantum diagonalization (SQD).

Sampling counts every circuit execution against the budget: a circuit that is
run ``n`` times with acceptance probability ``p`` returns ``Binomial(n, p)``
configurations. The SQD step follows Robledo-Moreno et al. (2025): the
subspace is the Cartesian product of the distinct alpha and beta strings that
were sampled (their union when ``n_alpha == n_beta``, which keeps the
subspace closed under spin flip), and the Hamiltonian is diagonalised in it
with ``qiskit_addon_sqd.fermion.solve_fermion``. Noiseless samples always have
the right particle numbers, so configuration recovery is not needed here; the
hardware path in ``hardware.py`` uses ``diagonalize_fermionic_hamiltonian``
with configuration recovery.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pyscf.fci import cistring
from qiskit_addon_sqd.fermion import solve_fermion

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


def run_sqd(system: System, samples: Samples, symmetrize_spin: bool = True) -> SQDResult:
    if len(samples.indices) == 0:
        return SQDResult(None, None, 0, 0, 0, 0.0, 0, samples.executions, samples.accepted)
    norb, (na, nb_) = system.norb, system.nelec
    ua, ub = subspace_addresses(system, samples.indices, symmetrize_spin)
    n_a, n_b = cistring.num_strings(norb, na), cistring.num_strings(norb, nb_)
    if len(ua) == n_a and len(ub) == n_b:
        energy = system.fci_energy  # the subspace is the full space: SQD is FCI exactly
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
