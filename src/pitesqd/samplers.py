"""Samplers: the quantum states whose computational-basis samples feed SQD.

A sampler is a set of circuits. Each circuit ``j`` receives a fraction
``weight_j`` of the total shot budget, accepts a shot with probability
``accept_j`` (1 for unitary circuits; the post-selection probability of the
PITE ancilla otherwise) and, when it accepts, returns a configuration drawn
from ``|state_j|^2``. Rejected shots still count towards the budget.

Implemented samplers
--------------------
``lucj``    LUCJ circuit initialised from CCSD amplitudes (MP2 if CCSD fails),
            as in Robledo-Moreno et al., Sci. Adv. 11, eadu9991 (2025).
``skqd``    Krylov states ``exp(-i k dt H)|base>``, ``k = 0..d-1``, equal shots
            per state, as in sample-based Krylov diagonalization (Yu et al.,
            arXiv:2501.09702). Exact propagation; Trotter error is studied with
            the circuits in ``circuits.py``.
``pite``    First-order probabilistic imaginary-time evolution (Kosugi et al.,
            PRR 4, 033121 (2022); Nishi et al., arXiv:2305.04600). For outcome 0
            of the ancilla, one PITE step applies
            ``f(H) = gamma [cos(x(H-E)) - sin(x(H-E))/s]`` with ``s = tan(phi)``,
            ``gamma = sin(phi)``, which equals ``cos(x (H - E'))`` with
            ``E' = E + (phi - pi/2)/x``. All first-order PITE steps are
            therefore cosine filters ``cos(x (H - E_c))``; we parametrise them by
            the step strength ``x`` and the filter centre ``E_c``. ``K`` steps
            use ``K`` ancillas, all post-selected on 0.
``ite``     Ideal imaginary-time filter ``exp(-tau (H - E_0))`` (exact PITE with
            the exact ground energy as shift); an *idealised* reference only.
``ground``  Samples of the exact ground state (oracle ceiling for any filter).
``pite-circuit``  The Trotterized PITE circuit of ``circuits.py`` (Hubbard, <= 24 qubits),
            simulated as an exact statevector: isolates the effect of Trotter error.

Hyper-parameters are dimensionless: SKQD ``dt = dt_units * pi / W`` with ``W``
the spectral width; PITE/ITE strengths ``x = x_units / sigma`` with ``sigma``
the energy standard deviation of the base state, which is measurable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import ffsim
import numpy as np

from .linalg import Spectrum, cos_filter, energy_moments, expm_i, expm_neg, spectral_bounds, spectral_bounds_from_ground
from .systems import System


@dataclass
class CircuitState:
    state: np.ndarray  # normalized post-selected state, sampling basis
    accept: float  # probability that a shot passes the circuit's post-selection
    weight: float  # fraction of the total shots given to this circuit


@dataclass
class SamplerOutput:
    label: str
    spec: dict
    circuits: list[CircuitState]
    meta: dict = field(default_factory=dict)

    @property
    def accept(self) -> float:
        """Shot-weighted acceptance probability."""
        return float(sum(c.weight * c.accept for c in self.circuits))


class Context:
    """Per-system cache of the Hamiltonian operator, spectrum and base states."""

    def __init__(self, system: System):
        self.system = system
        self.H = system.linear_operator()
        self._spec: Spectrum | None = None
        self._lucj: dict = {}

    @property
    def spec(self) -> Spectrum:
        if self._spec is None:
            if self.system.dim > 5_000_000:  # 28- and 32-qubit systems: reuse the known ground energy, one Lanczos run
                self._spec = spectral_bounds_from_ground(self.H, self.system.fci_energy)
            else:
                self._spec = spectral_bounds(self.H)
        return self._spec

    def lucj_state(self, n_reps: int = 1, pairs: str = "heavy-hex", optimize: bool = False) -> np.ndarray:
        key = (n_reps, pairs, optimize)
        if key not in self._lucj:
            s = self.system
            op = lucj_operator(s, n_reps, pairs, optimize)
            vec = ffsim.apply_unitary(ffsim.hartree_fock_state(s.norb, s.nelec), op, s.norb, s.nelec)
            self._lucj[key] = s.to_sample_basis(vec)
        return self._lucj[key]

    def base_state(self, spec: dict) -> np.ndarray:
        base = spec.get("base", "hf")
        if base == "hf":
            return self.system.hf_state().astype(complex)
        if base == "lucj":
            return self.lucj_state(spec.get("n_reps", 1), spec.get("pairs", "heavy-hex"), spec.get("optimize", False))
        raise ValueError(f"unknown base state {base!r}")

    def energy_estimate(self, name: str) -> float:
        s = self.system
        if name == "ccsd":
            return s.ccsd_energy if s.ccsd_energy is not None else s.mp2_energy
        if name == "mp2":
            return s.mp2_energy
        if name == "hf":
            return s.hf_energy
        if name == "fci":  # oracle; only for idealised references
            return s.fci_energy
        raise ValueError(f"unknown energy estimate {name!r}")


def lucj_operator(system: System, n_reps: int = 1, pairs: str = "heavy-hex", optimize: bool = False) -> ffsim.UCJOpSpinBalanced:
    """LUCJ operator from CCSD (or MP2) amplitudes; ``optimize`` fits the compressed double factorisation."""
    return ffsim.UCJOpSpinBalanced.from_t_amplitudes(
        system.t2, t1=system.t1, n_reps=n_reps, interaction_pairs=interaction_pairs(system.norb, pairs), optimize=optimize
    )


def interaction_pairs(norb: int, pairs: str):
    """LUCJ interaction pairs: ``heavy-hex`` (IBM hardware layout), ``square`` or ``all``."""
    if pairs == "all":
        return None
    aa = [(p, p + 1) for p in range(norb - 1)]
    if pairs == "heavy-hex":
        ab = [(p, p) for p in range(0, norb, 4)]
    elif pairs == "square":
        ab = [(p, p) for p in range(norb)]
    else:
        raise ValueError(f"unknown interaction pairs {pairs!r}")
    return aa, ab


def _normalize(v: np.ndarray) -> tuple[np.ndarray, float]:
    n = float(np.linalg.norm(v))
    return v / n, n


def build_sampler(ctx: Context, spec: dict) -> SamplerOutput:
    """Build the post-selected states of the sampler described by ``spec``."""
    kind = spec["kind"]
    s = ctx.system
    label = spec.get("label", kind)
    meta: dict = {}
    if kind == "lucj":
        vec = ctx.lucj_state(spec.get("n_reps", 1), spec.get("pairs", "heavy-hex"), spec.get("optimize", False))
        circuits = [CircuitState(vec, 1.0, 1.0)]
    elif kind == "ground":
        circuits = [CircuitState(s.fci_vec.astype(complex), 1.0, 1.0)]
    elif kind == "skqd":
        base = ctx.base_state(spec)
        d = int(spec["krylov_dim"])
        dt = float(spec["dt_units"]) * np.pi / ctx.spec.width
        meta["dt"] = dt
        circuits = []
        v = base
        for k in range(d):
            if k > 0:
                v = expm_i(ctx.H, v, dt, ctx.spec)
            circuits.append(CircuitState(v / np.linalg.norm(v), 1.0, 1.0 / d))
    elif kind in ("pite", "ite"):
        base = ctx.base_state(spec)
        _, sigma = energy_moments(ctx.H, base)
        steps = int(spec.get("steps", 1))
        v = base / np.linalg.norm(base)
        if kind == "pite":
            x = float(spec["x_units"]) / sigma
            centre = ctx.energy_estimate(spec.get("centre", "ccsd")) + float(spec.get("centre_offset_sigma", 0.0)) * sigma
            for _ in range(steps):
                v = cos_filter(ctx.H, v, x, centre, ctx.spec)
            meta.update(x=x, centre=centre)
        else:
            tau = float(spec["x_units"]) / sigma
            for _ in range(steps):
                v = expm_neg(ctx.H, v, tau, s.fci_energy, ctx.spec)
            meta.update(tau=tau, shift=s.fci_energy, idealised=True)
        v, norm = _normalize(v)
        circuits = [CircuitState(v, min(norm**2, 1.0), 1.0)]
        meta["sigma_base"] = sigma
    elif kind == "pite-circuit":
        # Trotterized PITE circuit (Hubbard systems in the site basis), exact statevector
        from .circuits import pite_circuit, postselected_state

        if 2 * s.norb + int(spec.get("steps", 1)) > 24:
            raise ValueError("pite-circuit statevector simulation is limited to 24 qubits")
        exact = build_sampler(ctx, {**spec, "kind": "pite", "base": "hf"})
        steps = int(spec.get("steps", 1))
        qc = pite_circuit(s, exact.meta["x"], exact.meta["centre"], steps=steps, n_trotter=int(spec.get("n_trotter", 1)))
        vec, p = postselected_state(qc, s, steps)
        circuits = [CircuitState(vec, p, 1.0)]
        meta.update(x=exact.meta["x"], centre=exact.meta["centre"],
                    fidelity_to_exact=float(abs(np.vdot(exact.circuits[0].state, vec)) ** 2))
    else:
        raise ValueError(f"unknown sampler kind {kind!r}")
    gs = s.fci_vec
    meta["gs_overlap"] = float(sum(c.weight * abs(np.vdot(gs, c.state)) ** 2 for c in circuits))
    meta["accept"] = float(sum(c.weight * c.accept for c in circuits))
    meta["energy"] = float(sum(c.weight * energy_moments(ctx.H, c.state)[0] for c in circuits))
    return SamplerOutput(label=label, spec=dict(spec), circuits=circuits, meta=meta)
