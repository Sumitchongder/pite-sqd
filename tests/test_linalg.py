import numpy as np
import scipy.linalg as sla

from pitesqd.linalg import cos_filter, energy_moments, expm_i, expm_neg, spectral_bounds


def dense(H):
    return H @ np.eye(H.shape[0])


def test_matrix_functions_match_dense(h4chain):
    H = h4chain.linear_operator()
    D = dense(H)
    spec = spectral_bounds(H)
    w = np.linalg.eigvalsh(D)
    assert spec.e_min <= w[0] and spec.e_max >= w[-1]
    rng = np.random.default_rng(0)
    v = rng.standard_normal(D.shape[0]) + 1j * rng.standard_normal(D.shape[0])
    v /= np.linalg.norm(v)
    np.testing.assert_allclose(expm_i(H, v, 1.3, spec), sla.expm(-1j * 1.3 * D) @ v, atol=1e-10)
    E = w[0] + 0.1
    np.testing.assert_allclose(cos_filter(H, v, 0.7, E, spec), sla.cosm(0.7 * (D - E * np.eye(len(D)))) @ v, atol=1e-10)
    np.testing.assert_allclose(expm_neg(H, v, 0.9, w[0], spec), sla.expm(-0.9 * (D - w[0] * np.eye(len(D)))) @ v, atol=1e-10)


def test_energy_moments(h4chain):
    H = h4chain.linear_operator()
    hf = h4chain.hf_state()
    mean, sigma = energy_moments(H, hf)
    assert abs(mean - h4chain.hf_energy) < 1e-10 and sigma > 0


def test_bounds_from_ground_contain_spectrum(h4chain):
    from pitesqd.linalg import spectral_bounds_from_ground

    H = h4chain.linear_operator()
    w = np.linalg.eigvalsh(dense(H))
    spec = spectral_bounds_from_ground(H, h4chain.fci_energy)
    assert spec.e_min <= w[0] and spec.e_max >= w[-1]
