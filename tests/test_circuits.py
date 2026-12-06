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
