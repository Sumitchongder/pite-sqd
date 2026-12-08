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


# ---------------------------------------------------------------------------
# exact block solver for diagonal-Coulomb Hamiltonians (Hubbard, site basis)
# ---------------------------------------------------------------------------
def _ring(L, U, Vnn=0.0, onsite=0.0, seed=0):
    rng = np.random.default_rng(seed)
    h1 = np.zeros((L, L))
    for i in range(L):
        h1[i, (i + 1) % L] = h1[(i + 1) % L, i] = -1.0
    h1 += np.diag(rng.normal(0.0, onsite, L)) if onsite else 0.0
    eri = np.zeros((L,) * 4)
    for i in range(L):
        j = (i + 1) % L
        eri[i, i, i, i] = U
        eri[i, i, j, j] = eri[j, j, i, i] = Vnn
    return h1, eri


def _dense_h(h1, eri, L, nelec):
    from pyscf.fci import cistring, direct_spin1

    n, m = cistring.num_strings(L, nelec[0]), cistring.num_strings(L, nelec[1])
    h2 = direct_spin1.absorb_h1e(h1, eri, L, nelec, 0.5)
    H = np.zeros((n * m, n * m))
    for k in range(n * m):
        v = np.zeros(n * m)
        v[k] = 1.0
        H[:, k] = direct_spin1.contract_2e(h2, v, L, nelec).ravel()
    return H, n, m


def test_diag_coulomb_detection(h4chain):
    from pitesqd.sqd import diag_coulomb_matrix

    _, eri = _ring(6, 4.0, Vnn=0.5)
    V = diag_coulomb_matrix(eri)
    assert V is not None and V[0, 0] == 4.0 and V[0, 1] == 0.5
    assert diag_coulomb_matrix(h4chain.eri) is None


def test_block_solver_matches_dense_diagonalisation():
    """Sparse random subspaces (many uncoupled blocks) and large ones (Lanczos path), with and without V_nn."""
    from types import SimpleNamespace

    from pyscf.fci import cistring
    from qiskit_addon_sqd.fermion import solve_fermion

    from pitesqd.sqd import diag_coulomb_matrix, solve_diag_coulomb

    rng = np.random.default_rng(3)
    for (L, nel, U, Vnn, onsite) in [(8, (4, 4), 4.0, 0.0, 0.0), (8, (4, 4), 8.0, 0.0, 0.2), (7, (4, 3), 3.0, 0.7, 0.1)]:
        h1, eri = _ring(L, U, Vnn, onsite)
        H, n, m = _dense_h(h1, eri, L, nel)
        sysm = SimpleNamespace(norb=L, nelec=nel, h1=h1)
        V = diag_coulomb_matrix(eri)
        for frac in (0.05, 0.1, 0.25, 0.6, 0.95):
            ua = np.sort(rng.choice(n, max(2, int(frac * n)), replace=False))
            ub = np.sort(rng.choice(m, max(2, int(frac * m)), replace=False))
            idx = (ua[:, None] * m + ub[None, :]).ravel()
            e_exact = np.linalg.eigvalsh(H[np.ix_(idx, idx)])[0]
            e = solve_diag_coulomb(sysm, ua, ub, V)
            assert abs(e - e_exact) < 1e-8, (L, frac, e, e_exact)
            sa, sb = cistring.addrs2str(L, nel[0], ua), cistring.addrs2str(L, nel[1], ub)
            e_sf, *_ = solve_fermion((np.asarray(sa), np.asarray(sb)), h1, eri)
            assert e <= e_sf + 1e-8  # solve_fermion can only be above the exact subspace minimum


def test_hubbard_site_basis_uses_block_solver():
    from pitesqd.sqd import _diag_v
    from pitesqd.systems import SystemConfig, build_system

    s = build_system(SystemConfig(kind="hubbard", name="hub6s", norb=6, nelec=[3, 3], U=4.0, periodic=True, sample_basis="site"))
    assert _diag_v(s) is not None
    o = build_sampler(Context(s), dict(kind="lucj", n_reps=1, pairs="all"))
    for shots in (20, 200, 2000):
        r = run_sqd(s, draw(o, shots, np.random.default_rng(shots)))
        assert r.error >= -1e-9


def test_selected_ci_lanczos_matches_dense():
    """Reference solver for molecules: dense path and Lanczos path against dense diagonalisation (H8, STO-3G)."""
    from types import SimpleNamespace

    from pyscf import ao2mo, gto, scf

    from pitesqd.sqd import solve_selected_ci_lanczos

    mol = gto.M(atom="; ".join(f"H 0 0 {0.9 * i}" for i in range(8)), basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    C = mf.mo_coeff
    h1, eri = C.T @ mf.get_hcore() @ C, ao2mo.restore(1, ao2mo.full(mol, C), 8)
    H, n, m = _dense_h(h1, eri, 8, (4, 4))
    s = SimpleNamespace(norb=8, nelec=(4, 4), h1=h1, eri=eri)
    rng = np.random.default_rng(4)
    for k in (5, 20, 45, 62):  # 62^2 > DENSE_MAX: Lanczos path
        ua, ub = np.sort(rng.choice(n, k, replace=False)), np.sort(rng.choice(m, k, replace=False))
        idx = (ua[:, None] * m + ub[None, :]).ravel()
        assert abs(solve_selected_ci_lanczos(s, ua, ub) - np.linalg.eigvalsh(H[np.ix_(idx, idx)])[0]) < 1e-8
