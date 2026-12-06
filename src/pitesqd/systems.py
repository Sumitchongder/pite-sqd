"""Benchmark systems: active-space molecules (PySCF) and the 1D Fermi-Hubbard ring.

Every system is reduced to the same data: one- and two-electron integrals in
the *sampling basis* (the orbital basis in which configurations are measured
and in which SQD builds its subspace), the same integrals in the canonical RHF
molecular-orbital basis (used to build LUCJ from coupled-cluster amplitudes),
the orbital rotation between the two bases, classical reference energies and
the FCI ground state.

* Molecules are sampled in the RHF MO basis (as in Robledo-Moreno et al.).
* Hubbard rings are sampled in the site basis by default, which is the basis in
  which the hardware circuits measure; ``basis: mo`` switches to momentum orbitals.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import ffsim
import numpy as np
from pyscf import ao2mo, cc, fci, gto, mp, scf

log = logging.getLogger(__name__)


@dataclass
class SystemConfig:
    kind: str  # "molecule" | "hubbard"
    name: str
    # molecule
    atom: str | None = None
    basis: str | None = None
    norb: int | None = None  # active orbitals (molecule) or sites (hubbard)
    nelec: list[int] | None = None  # active (n_alpha, n_beta)
    symmetry: bool = False
    # hubbard
    U: float = 4.0
    t: float = 1.0
    periodic: bool = True
    sample_basis: str = "auto"  # "auto" | "mo" | "site"

    def key(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha1(blob).hexdigest()[:10]


@dataclass
class System:
    name: str
    norb: int
    nelec: tuple[int, int]
    h1: np.ndarray  # sampling basis
    eri: np.ndarray  # sampling basis, chemists' notation, 4-index
    ecore: float
    h1_mo: np.ndarray
    eri_mo: np.ndarray
    mo_to_sample: np.ndarray | None  # orbital rotation MO -> sampling basis (None = identity)
    hf_energy: float
    mp2_energy: float
    ccsd_energy: float | None
    ccsd_converged: bool
    t1: np.ndarray | None
    t2: np.ndarray
    fci_energy: float
    fci_vec: np.ndarray  # sampling basis, ffsim ordering, real
    meta: dict = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return len(self.fci_vec)

    @property
    def nqubits(self) -> int:
        return 2 * self.norb

    def hamiltonian(self) -> ffsim.MolecularHamiltonian:
        return ffsim.MolecularHamiltonian(self.h1, self.eri, self.ecore)

    def linear_operator(self):
        if self.meta.get("kind") == "hubbard" and self.meta.get("sample_basis") == "site":
            # on-site interaction only: the diagonal-Coulomb operator avoids PySCF's
            # norb^2 x dim intermediate and keeps 28-qubit rings within a few GB per worker
            return _diag_coulomb_operator(self.h1, self.eri, self.norb, self.nelec, self.ecore)
        return ffsim.linear_operator(self.hamiltonian(), self.norb, self.nelec)

    def hf_state(self) -> np.ndarray:
        """Hartree-Fock determinant in the sampling basis."""
        vec = ffsim.hartree_fock_state(self.norb, self.nelec)
        return self.to_sample_basis(vec)

    def to_sample_basis(self, vec_mo: np.ndarray) -> np.ndarray:
        if self.mo_to_sample is None:
            return vec_mo
        return ffsim.apply_orbital_rotation(vec_mo, self.mo_to_sample, self.norb, self.nelec)

    # ------------------------------------------------------------------ io
    def save(self, path: Path) -> None:
        d = asdict(self)
        arrays = {k: v for k, v in d.items() if isinstance(v, np.ndarray)}
        scalars = {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}
        scalars["nelec"] = list(self.nelec)
        np.savez_compressed(path.with_suffix(".npz"), **arrays)
        path.with_suffix(".json").write_text(json.dumps(scalars, indent=1, default=float))

    @classmethod
    def load(cls, path: Path) -> "System":
        kwargs = json.loads(path.with_suffix(".json").read_text())
        kwargs.update(dict(np.load(path.with_suffix(".npz"))))
        kwargs["nelec"] = tuple(kwargs["nelec"])
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# builders
# ---------------------------------------------------------------------------
LANCZOS_DIM = 1_000_000  # above this, Hubbard ground states come from Lanczos on the cheap operator


def _diag_coulomb_operator(h1: np.ndarray, eri: np.ndarray, norb: int, nelec: tuple[int, int], ecore: float):
    """``sum T a+a + sum_i U_i n_ia n_ib`` as an ffsim diagonal-Coulomb linear operator."""
    V = np.zeros((2, norb, norb))
    V[1] = np.diag([eri[i, i, i, i] for i in range(norb)])  # opposite-spin block
    return ffsim.linear_operator(ffsim.DiagonalCoulombHamiltonian(h1, V, ecore), norb, nelec)


def _lanczos_ground_state(op, v0: np.ndarray) -> tuple[float, np.ndarray]:
    from scipy.sparse.linalg import eigsh

    w, v = eigsh(op, k=1, which="SA", v0=v0, tol=1e-12, ncv=40, maxiter=5000)
    vec = v[:, 0]
    k = int(np.argmax(np.abs(vec)))
    vec = (vec * np.conj(vec[k]) / abs(vec[k])).real
    return float(w[0]), vec / np.linalg.norm(vec)


def _fci(h1: np.ndarray, eri: np.ndarray, norb: int, nelec: tuple[int, int], ecore: float) -> tuple[float, np.ndarray]:
    solver = fci.direct_spin1.FCI()
    solver.conv_tol = 1e-12
    solver.max_cycle = 500
    if nelec[0] == nelec[1]:
        solver = fci.addons.fix_spin_(solver, ss=0.0)
    e, vec = solver.kernel(h1, eri, norb, nelec, ecore=ecore)
    return float(e), np.asarray(vec).reshape(-1).real


def _amplitudes(mf, frozen: list[int] | None) -> tuple[float, float | None, bool, np.ndarray | None, np.ndarray]:
    """MP2 energy, CCSD energy/convergence and amplitudes (MP2 t2 if CCSD fails)."""
    pt = mp.MP2(mf, frozen=frozen).run(verbose=0)
    mycc = cc.CCSD(mf, frozen=frozen)
    mycc.max_cycle = 200
    mycc.verbose = 0
    try:
        mycc.kernel()
        converged = bool(mycc.converged)
    except Exception as exc:  # pragma: no cover - pyscf failure path
        log.warning("CCSD failed: %s", exc)
        converged = False
    if converged:
        return float(pt.e_tot), float(mycc.e_tot), True, np.asarray(mycc.t1), np.asarray(mycc.t2)
    log.warning("CCSD did not converge; LUCJ falls back to MP2 amplitudes")
    return float(pt.e_tot), None, False, None, np.asarray(pt.t2)


def build_molecule(cfg: SystemConfig) -> System:
    mol = gto.M(atom=cfg.atom, basis=cfg.basis, symmetry=cfg.symmetry, verbose=0, unit="Angstrom")
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-11
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"RHF did not converge for {cfg.name}")
    norb = int(cfg.norb)
    nelec = (int(cfg.nelec[0]), int(cfg.nelec[1]))
    ncore = (mol.nelectron - sum(nelec)) // 2
    active = list(range(ncore, ncore + norb))
    md = ffsim.MolecularData.from_scf(mf, active_space=active)
    if tuple(md.nelec) != nelec:
        raise ValueError(f"active space gives nelec={md.nelec}, expected {nelec}")
    h1 = np.asarray(md.one_body_integrals)
    eri = ao2mo.restore(1, np.asarray(md.two_body_integrals), norb)
    frozen = [i for i in range(mf.mo_coeff.shape[1]) if i not in active]
    e_mp2, e_cc, conv, t1, t2 = _amplitudes(mf, frozen or None)
    e_fci, vec = _fci(h1, eri, norb, nelec, md.core_energy)
    hf_vec = ffsim.hartree_fock_state(norb, nelec)
    e_hf = float(np.real(np.vdot(hf_vec, ffsim.linear_operator(ffsim.MolecularHamiltonian(h1, eri, md.core_energy), norb, nelec) @ hf_vec)))
    return System(
        name=cfg.name, norb=norb, nelec=nelec, h1=h1, eri=eri, ecore=float(md.core_energy),
        h1_mo=h1, eri_mo=eri, mo_to_sample=None, hf_energy=e_hf, mp2_energy=e_mp2,
        ccsd_energy=e_cc, ccsd_converged=conv, t1=t1, t2=t2, fci_energy=e_fci, fci_vec=vec,
        meta={"kind": "molecule", "atom": cfg.atom, "basis": cfg.basis, "ncore": ncore,
              "rhf_energy": float(mf.e_tot), "sample_basis": "mo"},
    )


def hubbard_integrals(L: int, U: float, t: float, periodic: bool) -> tuple[np.ndarray, np.ndarray]:
    h1 = np.zeros((L, L))
    for i in range(L - 1 + int(periodic)):
        j = (i + 1) % L
        h1[i, j] = h1[j, i] = -t
    eri = np.zeros((L, L, L, L))
    for i in range(L):
        eri[i, i, i, i] = U
    return h1, eri


def build_hubbard(cfg: SystemConfig) -> System:
    L = int(cfg.norb)
    nelec = (int(cfg.nelec[0]), int(cfg.nelec[1])) if cfg.nelec else (L // 2, L // 2)
    if nelec[0] != nelec[1]:
        raise ValueError("only closed-shell Hubbard references are supported")
    h1, eri = hubbard_integrals(L, cfg.U, cfg.t, cfg.periodic)
    eps = np.linalg.eigvalsh(h1)
    if nelec[0] < L and abs(eps[nelec[0]] - eps[nelec[0] - 1]) < 1e-8:
        raise ValueError(f"open-shell non-interacting reference for L={L}, nelec={nelec}; choose another filling")
    mol = gto.M(verbose=0)
    mol.nelectron = sum(nelec)
    mol.incore_anyway = True
    mf = scf.RHF(mol)
    mf.get_hcore = lambda *a: h1
    mf.get_ovlp = lambda *a: np.eye(L)
    mf._eri = ao2mo.restore(8, eri, L)
    mf.conv_tol = 1e-12
    mf.kernel(dm0=np.diag([2.0 * sum(nelec) / (2 * L)] * L))
    C = np.asarray(mf.mo_coeff)
    h1_mo = C.T @ h1 @ C
    eri_mo = ao2mo.restore(1, ao2mo.incore.full(ao2mo.restore(8, eri, L), C), L)
    e_mp2, e_cc, conv, t1, t2 = _amplitudes(mf, None)
    basis = "site" if cfg.sample_basis in ("auto", "site") else "mo"
    if basis == "site":
        h1_s, eri_s, rot = h1, eri, C
    else:
        h1_s, eri_s, rot = h1_mo, eri_mo, None
    from pyscf.fci import cistring

    dim = cistring.num_strings(L, nelec[0]) * cistring.num_strings(L, nelec[1])
    if basis == "site" and dim > LANCZOS_DIM:
        hf = ffsim.apply_orbital_rotation(ffsim.hartree_fock_state(L, nelec), rot, L, nelec).real
        e_fci, vec = _lanczos_ground_state(_diag_coulomb_operator(h1_s, eri_s, L, nelec, 0.0), hf)
    else:
        e_fci, vec = _fci(h1_s, eri_s, L, nelec, 0.0)
    return System(
        name=cfg.name, norb=L, nelec=nelec, h1=h1_s, eri=eri_s, ecore=0.0, h1_mo=h1_mo, eri_mo=eri_mo,
        mo_to_sample=rot, hf_energy=float(mf.e_tot), mp2_energy=e_mp2, ccsd_energy=e_cc, ccsd_converged=conv,
        t1=t1, t2=t2, fci_energy=e_fci, fci_vec=vec,
        meta={"kind": "hubbard", "L": L, "U": cfg.U, "t": cfg.t, "periodic": cfg.periodic, "sample_basis": basis},
    )


def build_system(cfg: SystemConfig) -> System:
    if cfg.kind == "molecule":
        return build_molecule(cfg)
    if cfg.kind == "hubbard":
        return build_hubbard(cfg)
    raise ValueError(f"unknown system kind {cfg.kind!r}")


def load_or_build(cfg: SystemConfig, cache_dir: str | Path) -> System:
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{cfg.name}_{cfg.key()}"
    if path.with_suffix(".npz").exists():
        return System.load(path)
    log.info("building system %s", cfg.name)
    system = build_system(cfg)
    system.save(path)
    return system
