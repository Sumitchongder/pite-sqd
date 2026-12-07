import numpy as np

from pitesqd.samplers import Context, build_sampler
from pitesqd.sqd import Samples, draw, run_sqd


def test_full_subspace_reproduces_fci(hub4):
    s = Samples(np.arange(hub4.dim), np.ones(hub4.dim, dtype=int), hub4.dim, hub4.dim)
    r = run_sqd(hub4, s)
    assert abs(r.error) < 1e-7 and r.dim == hub4.dim and abs(r.gs_weight - 1) < 1e-10


def test_shot_accounting_counts_rejected_shots(hub4):
    o = build_sampler(Context(hub4), dict(kind="pite", base="hf", x_units=2.0, centre="hf"))
    rng = np.random.default_rng(1)
    s = draw(o, 5000, rng)
    assert s.executions == 5000 and s.counts.sum() == s.accepted
    assert abs(s.accepted / 5000 - o.accept) < 0.03


def test_skqd_shots_split_equally(hub4):
    o = build_sampler(Context(hub4), dict(kind="skqd", base="hf", krylov_dim=3, dt_units=1.0))
    s = draw(o, 1000, np.random.default_rng(2))
    assert s.executions == 1000 == s.accepted


def test_sqd_is_variational(h4chain):
    o = build_sampler(Context(h4chain), dict(kind="lucj", n_reps=1, pairs="all"))
    r = run_sqd(h4chain, draw(o, 50, np.random.default_rng(3)))
    assert r.error >= -1e-8


def test_empty_samples(hub4):
    r = run_sqd(hub4, Samples(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), 10, 0))
    assert r.energy is None and r.dim == 0



def test_full_space_shortcut_is_fci(hub4):
    s = Samples(np.arange(hub4.dim), np.ones(hub4.dim, dtype=int), hub4.dim, hub4.dim)
    assert run_sqd(hub4, s).error == 0.0
