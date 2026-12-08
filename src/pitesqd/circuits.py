"""Qiskit circuits for the three samplers on Hamiltonians of diagonal-Coulomb form.

The hardware system is the Fermi-Hubbard ring in the site basis,
``H = sum_{ij,s} T_ij a+_is a_js + U sum_i n_i,up n_i,dn``, under the
Jordan-Wigner map used by ffsim (qubits ``0..L-1`` alpha, ``L..2L-1`` beta).

* Hopping: ``T = W diag(eps) W^T`` so ``exp(-i th K) = R(W) exp(-i th sum eps_p n_p) R(W)^dag``
  with ``R`` an ffsim orbital rotation (a Givens network).
* Interaction and orbital energies are diagonal in occupation numbers and are
  compiled exactly as products of commuting Z rotations.

PITE (first order) uses one ancilla per step, prepared and measured in the X
basis: ``H_a  exp(-i x (H - E_c) (x) Z_a)  H_a``. For ancilla outcome 0 the system
undergoes ``cos(x (H - E_c))``, the cosine form of the first-order PITE
operator (see ``samplers``). Coupling to the ancilla only adds a ``Z_a`` factor
to the diagonal rotations: the orbital rotations are unchanged, because
``R exp(-i th D Z_a) R^dag = exp(-i th R D R^dag Z_a)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import ffsim
import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp, Statevector

from .systems import System


@dataclass
class DiagCoulombForm:
    """``H = sum_ij T_ij (a+_ia a_ja + a+_ib a_jb) + sum_i U_i n_ia n_ib + const`` (site basis)."""

    T: np.ndarray
    U: np.ndarray
    const: float = 0.0

    @classmethod
    def from_system(cls, system: System) -> "DiagCoulombForm":
        L = system.norb
        eri = system.eri
        mask = np.zeros_like(eri, dtype=bool)
        for i in range(L):
            mask[i, i, i, i] = True
        if np.abs(eri[~mask]).max(initial=0.0) > 1e-12:
            raise ValueError("circuits.py supports on-site (Hubbard-type) interactions in the sampling basis only")
        if system.mo_to_sample is None and system.meta.get("kind") == "hubbard":
            raise ValueError("use sample_basis: site for hardware circuits")
        return cls(T=np.asarray(system.h1), U=np.array([eri[i, i, i, i] for i in range(L)]), const=system.ecore)

    @property
    def norb(self) -> int:
        return self.T.shape[0]


def _diag_op(lin: dict[int, float], quad: dict[tuple[int, int], float], const: float, nq: int,
             control: int | None) -> SparsePauliOp:
    """``sum lin_q n_q + sum quad_qr n_q n_r + const`` in Z form, optionally times ``Z_control``."""
    terms: dict[tuple[int, ...], float] = {}

    def add(qs: tuple[int, ...], c: float) -> None:
        terms[qs] = terms.get(qs, 0.0) + c

    for q, c in lin.items():  # n = (1 - Z)/2
        add((), c / 2)
        add((q,), -c / 2)
    for (q, r), c in quad.items():  # n_q n_r = (1 - Z_q - Z_r + Z_q Z_r)/4
        add((), c / 4)
        add((q,), -c / 4)
        add((r,), -c / 4)
        add(tuple(sorted((q, r))), c / 4)
    add((), const)
    sparse = []
    for qs, c in terms.items():
        if abs(c) < 1e-14:
            continue
        idx = list(qs) + ([control] if control is not None else [])
        if not idx:
            continue  # global phase of an uncontrolled evolution
        sparse.append(("Z" * len(idx), idx, c))
    if not sparse:
        return SparsePauliOp.from_sparse_list([("I", [0], 0.0)], num_qubits=nq)
    return SparsePauliOp.from_sparse_list(sparse, num_qubits=nq)


def _evolve_diag(qc: QuantumCircuit, op: SparsePauliOp, time: float) -> None:
    if np.allclose(op.coeffs, 0):
        return
    qc.append(PauliEvolutionGate(op, time=time), qc.qubits[: op.num_qubits])


def trotter_steps(form: DiagCoulombForm, time: float, n_steps: int, shift: float = 0.0, control: int | None = None,
                  nq: int | None = None, order: int = 2) -> QuantumCircuit:
    """``exp(-i time (H - shift) [x Z_control])`` with ``n_steps`` Trotter steps (order 1 or 2)."""
    L = form.norb
    nq = nq if nq is not None else 2 * L
    qc = QuantumCircuit(nq)
    eps, W = np.linalg.eigh(form.T)
    dt = time / n_steps
    lin_k = {p + s * L: eps[p] for p in range(L) for s in (0, 1)}
    quad_v = {(i, L + i): form.U[i] for i in range(L) if abs(form.U[i]) > 0}
    V = _diag_op({}, quad_v, form.const - shift, nq, control)
    Kd = _diag_op(lin_k, {}, 0.0, nq, control)
    rot = ffsim.qiskit.OrbitalRotationJW(L, W)
    rot_dag = ffsim.qiskit.OrbitalRotationJW(L, W.T)
    sys_q = list(range(2 * L))
    for _ in range(n_steps):
        if order == 2:
            _evolve_diag(qc, V, dt / 2)
        else:
            _evolve_diag(qc, V, dt)
        qc.append(rot_dag, sys_q)
        _evolve_diag(qc, Kd, dt)
        qc.append(rot, sys_q)
        if order == 2:
            _evolve_diag(qc, V, dt / 2)
    return qc


def df_hamiltonian(system: System, tol: float = 1e-3, max_vecs: int | None = None):
    """Double factorization of the (molecular) Hamiltonian in the sampling basis (ffsim, Cholesky)."""
    mol = ffsim.MolecularHamiltonian(np.asarray(system.h1), np.asarray(system.eri), system.ecore)
    return ffsim.DoubleFactorizedHamiltonian.from_molecular_hamiltonian(mol, tol=tol, max_vecs=max_vecs)


def _df_diag_op(J: np.ndarray, L: int, nq: int, control: int | None, scale: float = 1.0) -> SparsePauliOp:
    """``scale * 1/2 sum_{ij,st} J_ij n_is n_jt`` on qubits ``i + s L`` (n_is n_is = n_is), optionally times ``Z_control``."""
    lin: dict[int, float] = {}
    quad: dict[tuple[int, int], float] = {}
    for i in range(L):
        for j in range(L):
            for s in (0, 1):
                for t in (0, 1):
                    q, r = i + s * L, j + t * L
                    c = 0.5 * scale * J[i, j]
                    if q == r:
                        lin[q] = lin.get(q, 0.0) + c
                    else:
                        key = (min(q, r), max(q, r))
                        quad[key] = quad.get(key, 0.0) + c
    return _diag_op(lin, quad, 0.0, nq, control)


def df_trotter_step(system: System, time: float, shift: float = 0.0, control: int | None = None, nq: int | None = None,
                    df=None, tol: float = 1e-3) -> QuantumCircuit:
    """One first-order Trotter step of ``exp(-i time (H - shift) [x Z_control])`` for a molecular Hamiltonian.

    Double-factorized form: one-body term in its eigenbasis, then each factor t as R(U_t) exp(-i time D_t) R(U_t)^dag,
    with D_t diagonal in occupation numbers. A Z_control factor multiplies only the diagonal rotations
    (R exp(-i th D Z_a) R^dag = exp(-i th R D R^dag Z_a)), as in :func:`trotter_steps`.
    """
    L = system.norb
    nq = nq if nq is not None else 2 * L
    df = df if df is not None else df_hamiltonian(system, tol=tol)
    qc = QuantumCircuit(nq)
    sys_q = list(range(2 * L))
    kappa = np.asarray(df.one_body_tensor)
    eps, W = np.linalg.eigh(kappa)
    Kd = _diag_op({p + s * L: eps[p] for p in range(L) for s in (0, 1)}, {}, float(df.constant) - shift, nq, control)
    qc.append(ffsim.qiskit.OrbitalRotationJW(L, W.conj().T), sys_q)
    _evolve_diag(qc, Kd, time)
    qc.append(ffsim.qiskit.OrbitalRotationJW(L, W), sys_q)
    for J, U in zip(df.diag_coulomb_mats, df.orbital_rotations):
        qc.append(ffsim.qiskit.OrbitalRotationJW(L, np.asarray(U).conj().T), sys_q)
        _evolve_diag(qc, _df_diag_op(np.asarray(J), L, nq, control), time)
        qc.append(ffsim.qiskit.OrbitalRotationJW(L, np.asarray(U)), sys_q)
    return qc


def hf_prep(system: System) -> QuantumCircuit:
    L, (na, nb) = system.norb, system.nelec
    qc = QuantumCircuit(2 * L)
    if system.mo_to_sample is None:
        qc.append(ffsim.qiskit.PrepareHartreeFockJW(L, system.nelec), range(2 * L))
    else:
        qc.append(ffsim.qiskit.PrepareSlaterDeterminantJW(L, (range(na), range(nb)), orbital_rotation=system.mo_to_sample), range(2 * L))
    return qc


def lucj_circuit(system: System, n_reps: int = 1, pairs: str = "heavy-hex", optimize: bool = False) -> QuantumCircuit:
    from .samplers import lucj_operator

    L = system.norb
    op = lucj_operator(system, n_reps, pairs, optimize)
    qc = QuantumCircuit(2 * L)
    qc.append(ffsim.qiskit.PrepareHartreeFockJW(L, system.nelec), range(2 * L))
    qc.append(ffsim.qiskit.UCJOpSpinBalancedJW(op), range(2 * L))
    if system.mo_to_sample is not None:
        qc.append(ffsim.qiskit.OrbitalRotationJW(L, system.mo_to_sample), range(2 * L))
    return qc


def skqd_circuits(system: System, krylov_dim: int, dt: float, steps_per_dt: int = 1, order: int = 2) -> list[QuantumCircuit]:
    form = DiagCoulombForm.from_system(system)
    out = []
    for k in range(krylov_dim):
        qc = hf_prep(system)
        if k > 0:
            qc.compose(trotter_steps(form, k * dt, k * steps_per_dt, order=order), inplace=True)
        out.append(qc)
    return out


def pite_circuit(system: System, x: float, centre: float, steps: int = 1, n_trotter: int = 1, order: int = 2,
                 base: QuantumCircuit | None = None) -> QuantumCircuit:
    """First-order PITE with ``steps`` ancillas (qubits ``2L .. 2L+steps-1``), all to be post-selected on 0."""
    form = DiagCoulombForm.from_system(system)
    L = form.norb
    sysq = QuantumRegister(2 * L, "q")
    anc = QuantumRegister(steps, "anc")
    qc = QuantumCircuit(sysq, anc)
    qc.compose(base if base is not None else hf_prep(system), qubits=list(range(2 * L)), inplace=True)
    nq = 2 * L + steps
    for j in range(steps):
        a = 2 * L + j
        qc.h(a)
        qc.compose(trotter_steps(form, x, n_trotter, shift=centre, control=a, nq=nq, order=order), qubits=list(range(nq)), inplace=True)
        qc.h(a)
    return qc


# ---------------------------------------------------------------------------
# verification helpers
# ---------------------------------------------------------------------------
def postselected_state(qc: QuantumCircuit, system: System, n_anc: int = 0) -> tuple[np.ndarray, float]:
    """System state (ffsim basis) for all ancillas in |0>, and the post-selection probability."""
    L = system.norb
    sv = Statevector(qc.decompose(reps=4)).data
    block = sv[: 2 ** (2 * L)]
    p = float(np.vdot(block, block).real)
    vec = ffsim.qiskit.qiskit_vec_to_ffsim_vec(block / np.sqrt(p), L, system.nelec)
    return vec, p


def two_qubit_count(qc: QuantumCircuit, backend=None, optimization_level: int = 3, seed: int = 0) -> int:
    from qiskit.transpiler import generate_preset_pass_manager

    if backend is None:
        from qiskit_ibm_runtime.fake_provider import FakeFez

        backend = FakeFez()
    pm = generate_preset_pass_manager(optimization_level=optimization_level, backend=backend, seed_transpiler=seed)
    pm.pre_init = ffsim.qiskit.PRE_INIT
    t = pm.run(qc)
    return int(sum(v for k, v in t.count_ops().items() if k in ("cz", "ecr", "cx", "rzz")))
