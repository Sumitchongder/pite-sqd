import numpy as np

from pitesqd.systems import System, SystemConfig, build_system, hubbard_integrals


def test_fci_matches_dense(h4chain, hub4):
    for s in (h4chain, hub4):
        D = s.linear_operator() @ np.eye(s.dim)
        assert abs(np.linalg.eigvalsh(D)[0] - s.fci_energy) < 1e-8
        assert abs(s.fci_vec @ D @ s.fci_vec - s.fci_energy) < 1e-8


def test_hf_state_energy(h4chain, hub4):
    for s in (h4chain, hub4):
        hf = s.hf_state()
        assert abs(np.vdot(hf, s.linear_operator() @ hf).real - s.hf_energy) < 1e-8


def test_hubbard_basis_independent():
    a = build_system(SystemConfig(kind="hubbard", name="a", norb=6, nelec=[3, 3], U=4.0, sample_basis="site"))
    b = build_system(SystemConfig(kind="hubbard", name="b", norb=6, nelec=[3, 3], U=4.0, sample_basis="mo"))
    assert abs(a.fci_energy - b.fci_energy) < 1e-8


def test_hubbard_integrals_ring():
    h1, eri = hubbard_integrals(4, 2.0, 1.0, True)
    assert h1[0, 3] == -1.0 and eri[2, 2, 2, 2] == 2.0


def test_save_load(tmp_path, hub4):
    p = tmp_path / "s"
    hub4.save(p)
    s = System.load(p)
    assert s.nelec == hub4.nelec and np.allclose(s.fci_vec, hub4.fci_vec) and np.allclose(s.mo_to_sample, hub4.mo_to_sample)
