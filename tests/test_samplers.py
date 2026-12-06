import numpy as np
import scipy.linalg as sla

from pitesqd.samplers import Context, build_sampler


def test_pite_is_cosine_filter_with_success_probability(hub4):
    ctx = Context(hub4)
    o = build_sampler(ctx, dict(kind="pite", base="hf", x_units=1.0, centre="ccsd", steps=2))
    D = ctx.H @ np.eye(hub4.dim)
    f = sla.cosm(o.meta["x"] * (D - o.meta["centre"] * np.eye(hub4.dim)))
    v = f @ f @ hub4.hf_state()
    assert abs(o.circuits[0].accept - np.vdot(v, v).real) < 1e-10
    assert abs(abs(np.vdot(v / np.linalg.norm(v), o.circuits[0].state)) - 1) < 1e-10


def test_first_order_pite_general_gamma_is_shifted_cosine():
    # gamma [cos(y) - sin(y)/s] = cos(y + pi/2 - phi), s = tan(phi), gamma = sin(phi)
    phi, y = 0.63, np.linspace(-3, 3, 11)
    lhs = np.sin(phi) * (np.cos(y) - np.sin(y) / np.tan(phi))
    np.testing.assert_allclose(lhs, np.cos(y + np.pi / 2 - phi), atol=1e-12)


def test_skqd_and_ground(hub4):
    ctx = Context(hub4)
    o = build_sampler(ctx, dict(kind="skqd", base="hf", krylov_dim=3, dt_units=1.0))
    assert len(o.circuits) == 3 and abs(sum(c.weight for c in o.circuits) - 1) < 1e-12
    assert abs(abs(np.vdot(o.circuits[0].state, hub4.hf_state())) - 1) < 1e-12
    g = build_sampler(ctx, dict(kind="ground"))
    assert abs(g.meta["gs_overlap"] - 1) < 1e-12


def test_ideal_ite_converges_to_ground_state(hub4):
    o = build_sampler(Context(hub4), dict(kind="ite", base="hf", x_units=20.0))
    assert o.meta["gs_overlap"] > 0.999


def test_lucj_normalized(h4chain):
    o = build_sampler(Context(h4chain), dict(kind="lucj", n_reps=1, pairs="all"))
    assert abs(np.linalg.norm(o.circuits[0].state) - 1) < 1e-10
