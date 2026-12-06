"""Matrix functions of a Hamiltonian applied to state vectors.

All functions act on vectors in ffsim's fixed-particle-number basis through a
``scipy.sparse.linalg.LinearOperator`` (``ffsim.linear_operator``), so no dense
matrix is ever formed. Matrix functions are evaluated with Chebyshev expansions
on spectral bounds ``[e_min, e_max]``:

* ``exp(-i t H) v``   Jacobi-Anger expansion (Bessel J_k)
* ``exp(-tau H) v``   modified-Bessel expansion (I_k, exponentially scaled)
* ``cos(x (H - E)) v``  combination of the forward and backward propagators

The expansions are exact up to a truncation tail below ``1e-13`` relative to
the leading coefficient (checked at run time).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.special import ive, jv


@dataclass(frozen=True)
class Spectrum:
    """Spectral interval of a Hamiltonian (with padding for Chebyshev stability)."""

    e_min: float
    e_max: float

    @property
    def center(self) -> float:
        return 0.5 * (self.e_max + self.e_min)

    @property
    def radius(self) -> float:
        return 0.5 * (self.e_max - self.e_min)

    @property
    def width(self) -> float:
        return self.e_max - self.e_min


def spectral_bounds(H: LinearOperator, pad: float = 0.02, tol: float = 1e-5, seed: int = 0) -> Spectrum:
    """Lowest and highest eigenvalues of ``H`` (Lanczos), padded by ``pad * width``."""
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(H.shape[0])
    if H.shape[0] <= 3:
        dense = H @ np.eye(H.shape[0])
        w = np.linalg.eigvalsh(0.5 * (dense + dense.conj().T))
        lo, hi = float(w[0]), float(w[-1])
    else:
        lo = float(eigsh(H, k=1, which="SA", v0=v0, tol=tol, return_eigenvectors=False)[0])
        hi = float(eigsh(H, k=1, which="LA", v0=v0, tol=tol, return_eigenvectors=False)[0])
    w = max(hi - lo, 1e-12)
    return Spectrum(lo - pad * w, hi + pad * w)


def spectral_bounds_from_ground(H: LinearOperator, e_ground: float, pad: float = 0.05, tol: float = 1e-4, seed: int = 0) -> Spectrum:
    """Spectral interval using the known ground energy; only the top eigenvalue is computed (Lanczos).

    The lower edge is padded by ``pad * width`` so that a lower state in another spin sector of the
    same particle-number space (not expected for the closed-shell systems here) stays inside.
    """
    rng = np.random.default_rng(seed)
    hi = float(eigsh(H, k=1, which="LA", v0=rng.standard_normal(H.shape[0]), tol=tol, return_eigenvectors=False)[0])
    w = max(hi - e_ground, 1e-12)
    return Spectrum(e_ground - pad * w, hi + 0.02 * w)


def _n_terms(z: float) -> int:
    z = abs(z)
    return int(np.ceil(z + 10.0 * z ** (1.0 / 3.0) + 30))


def _chebyshev_sums(H: LinearOperator, v: np.ndarray, spec: Spectrum, coeffs: list[np.ndarray]) -> list[np.ndarray]:
    """Return ``sum_k coeffs[j][k] T_k(Hs) v`` for every coefficient list ``j``.

    ``Hs = (H - c) / r`` maps the spectrum into ``[-1, 1]``. One three-term
    recursion is shared by all coefficient lists.
    """
    c, r = spec.center, spec.radius
    n = max(len(cf) for cf in coeffs)

    def hs(x: np.ndarray) -> np.ndarray:
        return (H @ x - c * x) / r

    t_prev = v.astype(complex)
    out = [cf[0] * t_prev for cf in coeffs]
    if n == 1:
        return out
    t_cur = hs(t_prev)
    for j, cf in enumerate(coeffs):
        if len(cf) > 1:
            out[j] = out[j] + cf[1] * t_cur
    for k in range(2, n):
        t_next = 2.0 * hs(t_cur) - t_prev
        for j, cf in enumerate(coeffs):
            if k < len(cf):
                out[j] = out[j] + cf[k] * t_next
        t_prev, t_cur = t_cur, t_next
    return out


def _check_tail(cf: np.ndarray) -> None:
    lead = np.max(np.abs(cf))
    if lead > 0 and np.abs(cf[-1]) > 1e-13 * lead and np.abs(cf[-2]) > 1e-13 * lead:
        raise RuntimeError("Chebyshev expansion not converged; increase the number of terms")


def expm_i(H: LinearOperator, v: np.ndarray, t: float, spec: Spectrum) -> np.ndarray:
    """``exp(-i t H) v``."""
    z = t * spec.radius
    k = np.arange(_n_terms(z))
    cf = 2.0 * (-1j) ** k * jv(k, z)
    cf[0] = jv(0, z)
    _check_tail(cf)
    (s,) = _chebyshev_sums(H, v, spec, [cf])
    return np.exp(-1j * t * spec.center) * s


def cos_filter(H: LinearOperator, v: np.ndarray, x: float, shift: float, spec: Spectrum) -> np.ndarray:
    """``cos(x (H - shift)) v`` (the first-order PITE operator, see ``samplers``)."""
    z = x * spec.radius
    k = np.arange(_n_terms(z))
    j = jv(k, z)
    fwd = 2.0 * (-1j) ** k * j
    bwd = 2.0 * (1j) ** k * j
    fwd[0] = bwd[0] = j[0]
    _check_tail(fwd)
    s_fwd, s_bwd = _chebyshev_sums(H, v, spec, [fwd, bwd])
    phase = x * (spec.center - shift)
    return 0.5 * (np.exp(-1j * phase) * s_fwd + np.exp(1j * phase) * s_bwd)


def expm_neg(H: LinearOperator, v: np.ndarray, tau: float, shift: float, spec: Spectrum) -> np.ndarray:
    """``exp(-tau (H - shift)) v`` for ``tau >= 0`` (ideal imaginary-time filter)."""
    if tau < 0:
        raise ValueError("tau must be non-negative")
    z = tau * spec.radius
    k = np.arange(_n_terms(z) + int(4 * np.sqrt(z + 1)))
    # exp(-tau r y) = I_0(z) + 2 sum_k (-1)^k I_k(z) T_k(y); ive = e^{-z} I_k(z)
    cf = 2.0 * (-1.0) ** k * ive(k, z)
    cf[0] = ive(0, z)
    _check_tail(cf.astype(complex))
    (s,) = _chebyshev_sums(H, v, spec, [cf.astype(complex)])
    # e^{-tau (c - shift)} e^{z} = e^{-tau (e_min - shift)}
    return np.exp(-tau * (spec.e_min - shift)) * s


def energy_moments(H: LinearOperator, v: np.ndarray) -> tuple[float, float]:
    """Mean energy and energy standard deviation of the normalized state ``v``."""
    v = v / np.linalg.norm(v)
    hv = H @ v
    mean = float(np.real(np.vdot(v, hv)))
    second = float(np.real(np.vdot(hv, hv)))
    return mean, float(np.sqrt(max(second - mean**2, 0.0)))
