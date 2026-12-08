"""Equal-shot benchmark of SQD samplers with a selection/evaluation split.

Protocol (fixed before the full runs; see ``docs/research_plan.md``)
--------------------------------------------------------------------
1. Every sampler *family* (LUCJ, SKQD, PITE, ...) has a grid of
   hyper-parameter settings, listed in the config file.
2. For every shot budget ``S`` (circuit executions, rejected PITE shots
   included) and every setting, SQD is run on ``select_seeds`` independent
   sample sets. The setting with the lowest mean SQD *energy* is selected.
   SQD energies are variational, so this choice uses no reference energy.
3. The selected setting is evaluated on ``eval_seeds`` fresh sample sets; only
   these enter the reported errors, shots-to-target and the kill test.
4. Random streams are keyed by (family, setting, budget, seed, phase) labels,
   so adding a family or a setting never changes existing results.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import logging
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .samplers import Context, build_sampler
from .sqd import draw, run_sqd
from .systems import System

log = logging.getLogger(__name__)

SELECT, EVAL = "select", "eval"


@dataclass
class BenchConfig:
    shots: list[int] = field(default_factory=lambda: [100, 316, 1000, 3162, 10000, 31623, 100000])
    select_seeds: int = 3
    eval_seeds: int = 10
    targets_mha: list[float] = field(default_factory=lambda: [10.0, 5.0, 1.6, 1.0])
    primary_target_mha: float = 1.6
    kill_candidate: str = "PITE"
    kill_baseline: str = "LUCJ"
    kill_threshold: float = 1.5
    symmetrize_spin: bool = True
    families: dict[str, list[dict]] = field(default_factory=dict)


def expand_grid(spec: dict) -> list[dict]:
    """Cartesian product over list-valued entries of a sampler spec."""
    keys = [k for k, v in spec.items() if isinstance(v, list)]
    if not keys:
        return [dict(spec)]
    out = []
    for combo in itertools.product(*(spec[k] for k in keys)):
        d = dict(spec)
        d.update(dict(zip(keys, combo)))
        out.append(d)
    return out


def setting_label(spec: dict) -> str:
    parts = [spec["kind"]]
    for k in sorted(spec):
        if k in ("kind", "label"):
            continue
        parts.append(f"{k}={spec[k]}")
    return ",".join(parts)


def _seed(*parts) -> np.random.Generator:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


# ---------------------------------------------------------------------------
# worker
# ---------------------------------------------------------------------------
_W: dict = {}


def _init_worker(system: System, spec_bounds) -> None:
    ctx = Context(system)
    ctx._spec = spec_bounds
    _W["ctx"] = ctx


def _run_setting(args) -> tuple[list[dict], dict]:
    family, spec, shots, seeds, symmetrize = args
    ctx: Context = _W["ctx"]
    label = setting_label(spec)
    t0 = time.time()
    out = build_sampler(ctx, spec)
    rows = []
    for phase, n in seeds:
        for S in shots:
            for k in range(n):
                rng = _seed(ctx.system.name, family, label, S, phase, k)
                r = run_sqd(ctx.system, draw(out, S, rng), symmetrize)
                rows.append(dict(family=family, setting=label, shots=S, phase=phase, seed=k, **asdict(r)))
    meta = dict(family=family, setting=label, spec=spec, seconds=time.time() - t0, **out.meta)
    return rows, meta


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def run_benchmark(system: System, cfg: BenchConfig, outdir: str | Path, workers: int | None = None) -> dict:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ctx = Context(system)
    spec_file = outdir / "spectrum.json"
    if spec_file.exists():  # cached from an earlier (interrupted) run
        from .linalg import Spectrum

        spec_bounds = Spectrum(*json.loads(spec_file.read_text()))
    else:
        t0 = time.time()
        spec_bounds = ctx.spec
        spec_file.write_text(json.dumps([spec_bounds.e_min, spec_bounds.e_max]))
        log.info("spectral bounds [%.6f, %.6f] in %.0f s", spec_bounds.e_min, spec_bounds.e_max, time.time() - t0)
    tasks = []
    for family, specs in cfg.families.items():
        for spec in specs:
            for s in expand_grid(spec):
                seeds = [(SELECT, cfg.select_seeds), (EVAL, cfg.eval_seeds)]
                tasks.append((family, s, cfg.shots, seeds, cfg.symmetrize_spin))
    workers = workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    # checkpoint: every finished setting is appended to partial.jsonl; a rerun skips those settings
    partial = outdir / "partial.jsonl"
    rows: list[dict] = []
    metas: list[dict] = []
    done: set[tuple[str, str]] = set()
    if partial.exists():
        for line in partial.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                rows += rec["rows"]
                metas.append(rec["meta"])
                done.add((rec["meta"]["family"], rec["meta"]["setting"]))
        log.info("resuming: %d settings already done", len(done))
    todo = [t for t in tasks if (t[0], setting_label(t[1])) not in done]
    log.info("%s: %d settings (%d to run) on %d workers", system.name, len(tasks), len(todo), workers)

    def record(r: list[dict], m: dict) -> None:
        rows.extend(r)
        metas.append(m)
        with partial.open("a") as f:
            f.write(json.dumps({"rows": r, "meta": m}, default=_default) + "\n")
        log.info("  %-10s %-70s %.1fs", m["family"], m["setting"][:70], m["seconds"])

    if workers > 1 and todo:
        # one BLAS/OpenMP thread per worker; spawn avoids fork-after-threads deadlocks
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = "1"
        ctx_mp = mp.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=ctx_mp, initializer=_init_worker, initargs=(system, spec_bounds)) as ex:
            futures = [ex.submit(_run_setting, t) for t in todo]
            for fut in as_completed(futures):
                record(*fut.result())
    elif todo:
        _init_worker(system, spec_bounds)
        for t in todo:
            record(*_run_setting(t))
    _write_csv(rows, outdir / "runs.csv")
    (outdir / "samplers.json").write_text(json.dumps(metas, indent=1, default=_default))
    result = summarize(system, cfg, rows, metas)
    result["spectrum"] = [spec_bounds.e_min, spec_bounds.e_max]
    (outdir / "benchmark.json").write_text(json.dumps(result, indent=1, default=_default))
    return result


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------
ERR_FLOOR = 1e-9  # Ha; SQD errors below this (solver tolerance; exactly 0 when the full space is sampled) are set to it


def shots_to_target(shots: list[int], err: list[float], eps: float, floor: float = ERR_FLOOR, rule: str = "loglog") -> float:
    """Budget at which the monotone (running-minimum) envelope of the error first reaches ``eps``.

    ``rule="loglog"`` (pre-registered): interpolate log(error) linearly in log(shots) between the two grid
    budgets that bracket the crossing. Errors are floored at ``floor`` first: without a floor, an error of
    exactly zero (the whole space sampled) or a tiny negative one (solver round-off) has no logarithm.
    ``rule="loglin"`` interpolates the error linearly in log(shots); ``rule="grid"`` returns the first grid
    budget that reaches ``eps``. The last two are used only for the sensitivity analysis.
    """
    env = np.maximum(np.minimum.accumulate(np.asarray(err, dtype=float)), floor)
    s = np.asarray(shots, dtype=float)
    if env[0] <= eps:
        return float(s[0])
    for i in range(1, len(s)):
        if env[i] <= eps:
            if rule == "grid" or not math.isfinite(env[i - 1]):
                return float(s[i])
            x0, x1 = math.log(s[i - 1]), math.log(s[i])
            if rule == "loglog":
                y0, y1 = math.log(env[i - 1]), math.log(env[i])
                frac = (math.log(eps) - y0) / (y1 - y0)
            elif rule == "loglin":
                frac = (eps - env[i - 1]) / (env[i] - env[i - 1])
            else:
                raise ValueError(f"unknown rule {rule!r}")
            return float(math.exp(x0 + frac * (x1 - x0)))
    return math.inf


def _mean(vals: list[float]) -> float:
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else math.inf


def summarize(system: System, cfg: BenchConfig, rows: list[dict], metas: list[dict]) -> dict:
    by = {}
    for r in rows:
        by.setdefault((r["family"], r["setting"], r["shots"], r["phase"]), []).append(r)
    families = list(cfg.families)
    selection: dict = {}
    curves: dict = {}
    for fam in families:
        settings = sorted({m["setting"] for m in metas if m["family"] == fam})
        selection[fam], curves[fam] = {}, {}
        for S in cfg.shots:
            # energy of an empty sample set is +inf (no subspace): never selected
            score = {st: _mean([r["energy"] if r["energy"] is not None else math.inf for r in by.get((fam, st, S, SELECT), [])]) for st in settings}
            best = min(settings, key=lambda st: score[st])
            ev = by.get((fam, best, S, EVAL), [])
            errs = [r["error"] if r["error"] is not None else math.inf for r in ev]
            selection[fam][S] = best
            curves[fam][S] = dict(
                setting=best,
                error_mean=float(np.mean(errs)),
                error_sem=float(np.std(errs, ddof=1) / np.sqrt(len(errs))) if len(errs) > 1 and np.all(np.isfinite(errs)) else math.nan,
                dim_mean=float(np.mean([r["dim"] for r in ev])),
                gs_weight_mean=float(np.mean([r["gs_weight"] for r in ev])),
                accepted_mean=float(np.mean([r["accepted"] for r in ev])),
            )
    s2t = {
        fam: {str(t): shots_to_target(cfg.shots, [curves[fam][S]["error_mean"] for S in cfg.shots], t * 1e-3) for t in cfg.targets_mha}
        for fam in families
    }
    kill = None
    if cfg.kill_candidate in s2t and cfg.kill_baseline in s2t:
        t = str(cfg.primary_target_mha)
        c, b = s2t[cfg.kill_candidate][t], s2t[cfg.kill_baseline][t]
        ratio = (b / c) if math.isfinite(c) else (0.0 if math.isfinite(b) else math.nan)
        if math.isinf(b) and math.isfinite(c):
            ratio = math.inf
        kill = dict(target_mha=cfg.primary_target_mha, candidate=cfg.kill_candidate, baseline=cfg.kill_baseline,
                    candidate_shots=c, baseline_shots=b, ratio=ratio, threshold=cfg.kill_threshold,
                    passed=bool(ratio >= cfg.kill_threshold) if not math.isnan(ratio) else False)
    return dict(
        system=dict(name=system.name, norb=system.norb, nelec=list(system.nelec), dim=system.dim,
                    hf_energy=system.hf_energy, ccsd_energy=system.ccsd_energy, ccsd_converged=system.ccsd_converged,
                    mp2_energy=system.mp2_energy, fci_energy=system.fci_energy, meta=system.meta),
        config=asdict(cfg), selection=selection, curves=curves, shots_to_target=s2t, kill_test=kill,
    )


def resummarize(system: System, cfg: BenchConfig, outdir: str | Path) -> dict:
    """Recompute benchmark.json from runs.csv and samplers.json (no SQD is rerun)."""
    outdir = Path(outdir)
    ints = {"shots", "seed", "dim", "n_alpha", "n_beta", "distinct", "executions", "accepted"}
    rows = []
    with (outdir / "runs.csv").open() as f:
        for r in csv.DictReader(f):
            d = dict(r)
            for k in ints:
                d[k] = int(d[k])
            for k in ("energy", "error"):
                d[k] = None if d[k] in ("", "None") else float(d[k])
            d["gs_weight"] = float(d["gs_weight"])
            rows.append(d)
    metas = json.loads((outdir / "samplers.json").read_text())
    old = json.loads((outdir / "benchmark.json").read_text()) if (outdir / "benchmark.json").exists() else {}
    result = summarize(system, cfg, rows, metas)
    if "spectrum" in old:
        result["spectrum"] = old["spectrum"]
    (outdir / "benchmark.json").write_text(json.dumps(result, indent=1, default=_default))
    return result


def _write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return str(o)
    raise TypeError(type(o))
