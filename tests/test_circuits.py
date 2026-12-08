import numpy as np
import pytest

from pitesqd.circuits import (
    DiagCoulombForm,
    hf_prep,
    lucj_circuit,
    pite_circuit,
    postselected_state,
    skqd_circuits,
    trotter_steps,
)
from pitesqd.linalg import expm_i
from pitesqd.samplers import Context, build_sampler


def fid(a, b):
    return abs(np.vdot(a / np.linalg.norm(a), b / np.linalg.norm(b))) ** 2


def test_state_preparation(hub4):
    ctx = Context(hub4)
    assert fid(postselected_state(hf_prep(hub4), hub4)[0], hub4.hf_state()) > 1 - 1e-10
    assert fid(postselected_state(lucj_circuit(hub4, 1, "all"), hub4)[0], ctx.lucj_state(1, "all")) > 1 - 1e-10


def test_trotter_converges(hub4):
    ctx = Context(hub4)
    qc = hf_prep(hub4)
    qc.compose(trotter_steps(DiagCoulombForm.from_system(hub4), 0.7, 30), inplace=True)
    exact = expm_i(ctx.H, hub4.hf_state().astype(complex), 0.7, ctx.spec)
    assert fid(postselected_state(qc, hub4)[0], exact) > 1 - 1e-5


@pytest.mark.parametrize("steps", [1, 2])
def test_pite_circuit_matches_cosine_filter(hub4, steps):
    ctx = Context(hub4)
    o = build_sampler(ctx, dict(kind="pite", base="hf", x_units=1.5, centre="ccsd", steps=steps))
    vec, p = postselected_state(pite_circuit(hub4, o.meta["x"], o.meta["centre"], steps=steps, n_trotter=30), hub4, steps)
    assert fid(vec, o.circuits[0].state) > 1 - 1e-5
    assert abs(p - o.circuits[0].accept) < 1e-3


def test_skqd_circuit_count(hub4):
    assert len(skqd_circuits(hub4, 3, 0.4)) == 3


def test_molecular_integrals_rejected(h4chain):
    with pytest.raises(ValueError):
        DiagCoulombForm.from_system(h4chain)


def test_df_trotter_step_converges_and_ancilla_sign(h4chain):
    """Molecular (double-factorized) Trotter step: converges to exp(-iTH); ancilla |1> reverses time."""
    import ffsim
    import scipy.linalg as sla
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    from pitesqd.circuits import df_hamiltonian, df_trotter_step

    s, L, T = h4chain, h4chain.norb, 0.7
    Hd = ffsim.linear_operator(ffsim.MolecularHamiltonian(s.h1, s.eri, s.ecore), L, s.nelec) @ np.eye(s.dim)
    psi0 = ffsim.hartree_fock_state(L, s.nelec) + 0.3 * np.random.default_rng(0).normal(size=s.dim)
    psi0 = psi0 / np.linalg.norm(psi0)
    df = df_hamiltonian(s, tol=1e-10)
    for anc, sign in ((None, -1), (0, -1), (1, +1)):
        nq = 2 * L + (0 if anc is None else 1)
        qc = QuantumCircuit(nq)
        qc.initialize(ffsim.qiskit.ffsim_vec_to_qiskit_vec(psi0, L, s.nelec), range(2 * L))
        if anc == 1:
            qc.x(2 * L)
        for _ in range(32):
            qc.compose(df_trotter_step(s, T / 32, df=df, control=None if anc is None else 2 * L, nq=nq), inplace=True)
        sv = Statevector(qc.decompose(reps=6)).data
        blk = sv[2 ** (2 * L):] if anc == 1 else sv[: 2 ** (2 * L)]
        v = ffsim.qiskit.qiskit_vec_to_ffsim_vec(blk, L, s.nelec)
        assert abs(np.vdot(sla.expm(sign * 1j * T * Hd) @ psi0, v)) ** 2 > 0.9999
