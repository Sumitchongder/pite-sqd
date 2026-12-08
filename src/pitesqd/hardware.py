"""Hardware experiment: LUCJ, SKQD and PITE samples at equal shots, SQD classically.

One Runtime job holds every circuit, so all samplers see the same calibration.
SamplerV2 jobs use one shot count for all circuits, so each sampler is given
``krylov_dim`` circuits: the ``krylov_dim`` SKQD Krylov states, and
``krylov_dim`` copies of the LUCJ and PITE circuits (independently twirled).
Every sampler therefore spends ``krylov_dim * shots`` executions.

Analysis per sampler
--------------------
* strict: keep shots with the right (N_alpha, N_beta) (and PITE ancillas = 0),
  then the same SQD as in simulation (``sqd.run_sqd``);
* recovery: ``qiskit_addon_sqd`` self-consistent configuration recovery on all
  shots (PITE: ancilla-accepted shots only);
* ancilla as an error flag: fraction of shots with the right particle numbers
  among PITE shots with ancilla 0 and with ancilla 1;
* energy-vs-shots curves by subsampling the stored shots.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from pyscf.fci import cistring

from .circuits import lucj_circuit, pite_circuit, skqd_circuits
from .config import load_config
from .samplers import Context, build_sampler
from .sqd import Samples, run_sqd
from .systems import System, load_or_build

log = logging.getLogger(__name__)


@dataclass
class HWConfig:
    system_config: str = "configs/hubbard6_u4.yaml"
    mode: str = "simulate"  # "simulate" (Aer + fake-backend noise) | "ideal" (noiseless Aer) | "qpu"
    backend: str | None = None  # None: least busy (qpu) / FakeFez (simulate)
    shots: int = 10_000  # per circuit
    lucj: dict = field(default_factory=lambda: {"n_reps": 1, "pairs": "heavy-hex", "optimize": False})
    skqd: dict = field(default_factory=lambda: {"krylov_dim": 3, "dt_units": 2.0, "steps_per_dt": 1})
    pite: dict = field(default_factory=lambda: {"x_units": 1.0, "centre": "ccsd", "steps": 1, "n_trotter": 1})
    max_execution_time: int = 300  # seconds of QPU time the job may use
    twirl_randomizations: int = 8
    dynamical_decoupling: bool = True
    twirling: bool = True
    optimization_level: int = 3
    seed: int = 2026
    shot_grid: list[int] = field(default_factory=lambda: [100, 300, 1000, 3000, 10000, 30000])
    subsample_repeats: int = 20
    recovery: dict = field(default_factory=lambda: {"samples_per_batch": 300, "num_batches": 5, "max_iterations": 5})
    out_root: str = "results/qpu"


# ---------------------------------------------------------------------------
# circuits
# ---------------------------------------------------------------------------
def build_circuits(system: System, cfg: HWConfig) -> tuple[list, list[dict]]:
    ctx = Context(system)
    d = int(cfg.skqd["krylov_dim"])
    dt = float(cfg.skqd["dt_units"]) * np.pi / ctx.spec.width
    p = build_sampler(ctx, dict(kind="pite", base="hf", x_units=cfg.pite["x_units"], centre=cfg.pite["centre"]))
    x, centre = p.meta["x"], p.meta["centre"]
    items = []
    lucj = lucj_circuit(system, **cfg.lucj)
    for r in range(d):
        items.append(dict(sampler="LUCJ", copy=r, n_anc=0, qc=lucj.copy()))
    for k, qc in enumerate(skqd_circuits(system, d, dt, int(cfg.skqd.get("steps_per_dt", 1)))):
        items.append(dict(sampler="SKQD", copy=k, n_anc=0, qc=qc))
    pite = pite_circuit(system, x, centre, steps=int(cfg.pite.get("steps", 1)), n_trotter=int(cfg.pite.get("n_trotter", 1)))
    for r in range(d):
        items.append(dict(sampler="PITE", copy=r, n_anc=int(cfg.pite.get("steps", 1)), qc=pite.copy()))
    for it in items:
        it["qc"].measure_all()
    params = dict(dt=dt, x=x, centre=centre, krylov_dim=d)
    return items, [params]


def _backend(cfg: HWConfig):
    if cfg.mode == "qpu":
        from qiskit_ibm_runtime import QiskitRuntimeService

        service = QiskitRuntimeService()
        return service.backend(cfg.backend) if cfg.backend else service.least_busy(operational=True, simulator=False)
    from qiskit_ibm_runtime import fake_provider

    return getattr(fake_provider, cfg.backend or "FakeFez")()


def _transpile(circuits: list, backend, cfg: HWConfig) -> list:
    import ffsim
    from qiskit.transpiler import generate_preset_pass_manager

    pm = generate_preset_pass_manager(optimization_level=cfg.optimization_level, backend=backend, seed_transpiler=cfg.seed)
    pm.pre_init = ffsim.qiskit.PRE_INIT
    return pm.run(circuits)


def estimate_seconds(n_circuits: int, shots: int) -> float:
    """Conservative QPU-time estimate for a twirled SamplerV2 job (empirical, Heron devices)."""
    return n_circuits * (shots * 3e-4 + 3.0) + 10.0


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def run(cfg: HWConfig, resume: str | None = None) -> Path:
    exp = load_config(cfg.system_config)
    system = load_or_build(exp.system, exp.cache_dir)
    items, (params,) = build_circuits(system, cfg)
    backend = _backend(cfg)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = Path(resume) if resume else Path(cfg.out_root) / f"{stamp}_{cfg.mode}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    isa = _transpile([it["qc"] for it in items], backend, cfg)
    resources = []
    for it, c in zip(items, isa):
        ops = c.count_ops()
        resources.append(dict(sampler=it["sampler"], copy=it["copy"], n_anc=it["n_anc"], depth=c.depth(),
                              two_qubit=int(sum(v for k, v in ops.items() if k in ("cz", "ecr", "cx"))), num_qubits=c.num_qubits))
    est = estimate_seconds(len(isa), cfg.shots)
    log.info("%d circuits x %d shots, estimated %.0f s (cap %d s)", len(isa), cfg.shots, est, cfg.max_execution_time)
    if cfg.mode == "qpu" and est > cfg.max_execution_time:
        raise RuntimeError(f"estimated {est:.0f} s exceeds max_execution_time={cfg.max_execution_time}; reduce shots")
    job_file = out / "job.json"
    if cfg.mode == "qpu":
        from qiskit_ibm_runtime import SamplerV2

        if resume and job_file.exists():
            from qiskit_ibm_runtime import QiskitRuntimeService

            job = QiskitRuntimeService().job(json.loads(job_file.read_text())["job_id"])
        else:
            sampler = SamplerV2(mode=backend)
            sampler.options.default_shots = cfg.shots
            sampler.options.max_execution_time = cfg.max_execution_time
            sampler.options.dynamical_decoupling.enable = cfg.dynamical_decoupling
            sampler.options.twirling.enable_gates = cfg.twirling
            sampler.options.twirling.enable_measure = cfg.twirling
            sampler.options.twirling.num_randomizations = cfg.twirl_randomizations
            job = sampler.run(isa)
            job_file.write_text(json.dumps(dict(job_id=job.job_id(), backend=backend.name, submitted=stamp)))
            log.info("submitted job %s on %s", job.job_id(), backend.name)
        result = job.result()
        meta = dict(job_id=job.job_id(), backend=backend.name)
        try:
            meta["usage"] = job.usage()
        except Exception:
            meta["usage"] = None
        try:
            meta["calibration_time"] = str(backend.properties().last_update_date)
        except Exception as exc:
            meta["calibration_time"] = repr(exc)
    else:
        from qiskit_aer import AerSimulator
        from qiskit_aer.primitives import SamplerV2 as AerSampler

        if cfg.mode == "simulate":
            sim = AerSimulator.from_backend(backend)
            circs = isa
        else:
            sim = AerSimulator()
            circs = _transpile([it["qc"] for it in items], sim, cfg)
        sampler = AerSampler.from_backend(sim)
        sampler.options.run_options = {"seed_simulator": cfg.seed}
        result = sampler.run(circs, shots=cfg.shots).result()
        meta = dict(job_id=None, backend=backend.name if cfg.mode == "simulate" else "aer-ideal", usage=None)
    raw = []
    for it, res in zip(items, result):
        counts = res.data.meas.get_counts()
        raw.append(dict(sampler=it["sampler"], copy=it["copy"], n_anc=it["n_anc"], counts=counts))
    (out / "raw.json").write_text(json.dumps(dict(meta=meta, params=params, resources=resources, circuits=raw)))
    summary = analyse(out, system, cfg)
    summary.update(meta=meta, params=params, resources=resources)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    write_report(out, summary, system)
    return out


def reanalyse(out: str | Path) -> Path:
    """Analyse stored counts (raw.json) again with the current SQD code; no circuits, no IBM access.

    The previous summary.json / REPORT_QPU.md are kept as *_solver1.* the first time this is run.
    """
    import shutil

    out = Path(out)
    cfg = HWConfig(**json.loads((out / "config.json").read_text()))
    exp = load_config(cfg.system_config)
    system = load_or_build(exp.system, exp.cache_dir)
    for name in ("summary.json", "REPORT_QPU.md"):
        old = out / name
        keep = out / name.replace(".", "_solver1.", 1)
        if old.exists() and not keep.exists():
            shutil.copy2(old, keep)
    raw = json.loads((out / "raw.json").read_text())
    summary = analyse(out, system, cfg)
    summary.update(meta=raw["meta"], params=raw["params"], resources=raw["resources"])
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    write_report(out, summary, system)
    return out


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------
def _split(bitstring: str, n_anc: int, L: int) -> tuple[str, int, int]:
    anc = bitstring[:n_anc]
    sysb = bitstring[n_anc:]
    return anc, int(sysb[L:], 2), int(sysb[:L], 2)  # (ancilla bits, alpha string, beta string)


def shots_of(raw: dict, sampler: str, L: int) -> list[tuple[str, int, int]]:
    """Expand stored counts of one sampler into a shot list (ancilla bits, alpha, beta)."""
    out = []
    for c in raw["circuits"]:
        if c["sampler"] != sampler:
            continue
        for b, n in c["counts"].items():
            out += [_split(b, c["n_anc"], L)] * int(n)
    return out


def strict_samples(system: System, shots: list[tuple[str, int, int]]) -> Samples:
    L, (na, nb) = system.norb, system.nelec
    keep = [(a, b) for anc, a, b in shots if set(anc) <= {"0"} and bin(a).count("1") == na and bin(b).count("1") == nb]
    if not keep:
        return Samples(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), len(shots), 0)
    a, b = np.array(keep).T
    ia = cistring.strs2addr(L, na, a)
    ib = cistring.strs2addr(L, nb, b)
    idx = ia * cistring.num_strings(L, nb) + ib
    u, k = np.unique(idx, return_counts=True)
    return Samples(u.astype(np.int64), k.astype(np.int64), len(shots), len(keep))


def recovery_energy(system: System, shots: list[tuple[str, int, int]], cfg: HWConfig, seed: int) -> float | None:
    from qiskit.primitives import BitArray
    from qiskit_addon_sqd.fermion import diagonalize_fermionic_hamiltonian

    L = system.norb
    kept = [(a, b) for anc, a, b in shots if set(anc) <= {"0"}]
    if len(kept) < 10:
        return None
    strings = [format(b, f"0{L}b") + format(a, f"0{L}b") for a, b in kept]
    bits = BitArray.from_samples(strings, num_bits=2 * L)
    rec = cfg.recovery
    res = diagonalize_fermionic_hamiltonian(
        system.h1, system.eri, bits, samples_per_batch=min(rec["samples_per_batch"], len(kept)), norb=L, nelec=system.nelec,
        num_batches=rec["num_batches"], max_iterations=rec["max_iterations"], symmetrize_spin=True, seed=seed,
    )
    return float(res.energy) + system.ecore


def analyse(out: Path, system: System, cfg: HWConfig) -> dict:
    raw = json.loads((out / "raw.json").read_text())
    L, (na, nb) = system.norb, system.nelec
    rng = np.random.default_rng(cfg.seed)
    summary: dict = dict(fci_energy=system.fci_energy, hf_energy=system.hf_energy, samplers={})
    for name in ("LUCJ", "SKQD", "PITE"):
        shots = shots_of(raw, name, L)
        if not shots:
            continue
        valid = [bin(a).count("1") == na and bin(b).count("1") == nb for _, a, b in shots]
        acc = [set(anc) <= {"0"} for anc, _, _ in shots]
        entry = dict(executions=len(shots), valid_fraction=float(np.mean(valid)), accept_fraction=float(np.mean(acc)))
        if name == "PITE":
            v, a = np.array(valid), np.array(acc)
            entry["valid_given_accept"] = float(v[a].mean()) if a.any() else None
            entry["valid_given_reject"] = float(v[~a].mean()) if (~a).any() else None
        r = run_sqd(system, strict_samples(system, shots))
        entry["strict"] = dict(energy=r.energy, error=r.error, dim=r.dim, accepted=r.accepted, gs_weight=r.gs_weight)
        e_rec = recovery_energy(system, shots, cfg, cfg.seed)
        entry["recovery"] = dict(energy=e_rec, error=(e_rec - system.fci_energy) if e_rec is not None else None)
        curve = {}
        idx = np.arange(len(shots))
        for S in [s for s in cfg.shot_grid if s <= len(shots)]:
            errs = []
            for _ in range(cfg.subsample_repeats):
                sub = [shots[i] for i in rng.choice(idx, size=S, replace=False)]
                rr = run_sqd(system, strict_samples(system, sub))
                errs.append(rr.error if rr.error is not None else np.inf)
            curve[S] = float(np.mean(errs))
        entry["strict_curve"] = curve
        summary["samplers"][name] = entry
    return summary


def write_report(out: Path, summary: dict, system: System) -> None:
    L = [f"# Hardware SQD samplers: {system.name}", "", f"Mode/backend: {summary.get('meta', {}).get('backend')}, "
         f"job {summary.get('meta', {}).get('job_id')}", f"E_FCI = {system.fci_energy:.6f}, E_HF = {system.hf_energy:.6f}", "",
         "| sampler | executions | valid N | accepted | strict error (mHa) | strict dim | recovery error (mHa) |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, e in summary["samplers"].items():
        se = e["strict"]["error"]
        re_ = e["recovery"]["error"]
        L.append(f"| {name} | {e['executions']} | {e['valid_fraction']:.3f} | {e['accept_fraction']:.3f} | "
                 f"{se * 1e3 if se is not None else float('nan'):.2f} | {e['strict']['dim']} | "
                 f"{re_ * 1e3 if re_ is not None else float('nan'):.2f} |")
    p = summary["samplers"].get("PITE")
    if p:
        L += ["", f"PITE ancilla as error flag: valid fraction {p['valid_given_accept']} (ancilla 0) vs {p['valid_given_reject']} (ancilla 1)."]
    L += ["", "## Two-qubit gates after transpilation", ""]
    for r in summary.get("resources", []):
        if r["copy"] == 0 or r["sampler"] == "SKQD":
            L.append(f"- {r['sampler']} #{r['copy']}: {r['two_qubit']} two-qubit gates, depth {r['depth']}, {r['num_qubits']} qubits")
    (out / "REPORT_QPU.md").write_text("\n".join(L) + "\n")
