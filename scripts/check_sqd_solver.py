"""Check SQD energies against an independent solver on the benchmark's own subspaces.

The benchmark draws are replayed exactly (same settings, budgets, seeds and random streams as
``pitesqd bench``) and every subspace is diagonalised again:

* Hubbard (two-body part diagonal in the sampling basis): ``solve_fermion`` vs the exact block solver
  ``pitesqd.sqd.solve_diag_coulomb``. Used to quantify the effect of the solver change on the first runs.
* Molecules: the energy stored in ``results/<name>/runs.csv`` (from ``solve_fermion``) vs
  ``pitesqd.sqd.solve_selected_ci_lanczos`` (same sigma vector, dense / Lanczos from a dense start).

One CSV row per subspace; the summary says how often, and by how much, the production energy lies above
the lowest eigenvalue of the projected Hamiltonian.

Usage: python scripts/check_sqd_solver.py CONFIG.yaml [--max-shots N] [--families F ...] [--workers N]
       [--runs results_dir/runs.csv] [--out FILE]
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from pyscf.fci import cistring
from qiskit_addon_sqd.fermion import solve_fermion

from pitesqd.benchmark import EVAL, SELECT, _seed, expand_grid, setting_label
from pitesqd.config import load_config
from pitesqd.samplers import Context, build_sampler
from pitesqd.sqd import _diag_v, draw, solve_diag_coulomb, solve_selected_ci_lanczos, subspace_addresses
from pitesqd.systems import load_or_build

_W: dict = {}


def _init(system, stored, spec_bounds) -> None:
    ctx = Context(system)
    if spec_bounds is not None:
        ctx._spec = spec_bounds  # the bounds the benchmark used (SKQD/PITE time steps depend on them)
    _W["ctx"] = ctx
    _W["stored"] = stored


def _one_setting(args):
    family, spec, shots, seeds, symmetrize = args
    ctx, stored = _W["ctx"], _W["stored"]
    system = ctx.system
    V = _diag_v(system)
    label = setting_label(spec)
    out = build_sampler(ctx, spec)
    rows = []
    for phase, n in seeds:
        for S in shots:
            for k in range(n):
                smp = draw(out, S, _seed(system.name, family, label, S, phase, k))
                if len(smp.indices) == 0:
                    continue
                ua, ub = subspace_addresses(system, smp.indices, symmetrize)
                full = len(ua) == cistring.num_strings(system.norb, system.nelec[0]) and len(ub) == cistring.num_strings(system.norb, system.nelec[1])
                t0 = time.time()
                if full:
                    e_ref = system.fci_energy
                elif V is not None:
                    e_ref = solve_diag_coulomb(system, ua, ub, V) + system.ecore
                else:
                    e_ref = solve_selected_ci_lanczos(system, ua, ub) + system.ecore
                t1 = time.time()
                if stored is not None:
                    rec = stored.get((family, label, S, phase, k))
                    if rec is None:
                        continue
                    e_prod, dim_prod, gsw_prod = rec
                    c0 = system.fci_vec.reshape(cistring.num_strings(system.norb, system.nelec[0]), -1)
                    gsw = float(np.sum(np.abs(c0[np.ix_(ua, ub)]) ** 2))
                    if dim_prod != (len(ua) * len(ub), len(ua), len(smp.indices)) or abs(gsw - gsw_prod) > 1e-9:  # replay differs
                        rows.append(dict(family=family, setting=label, shots=S, phase=phase, seed=k, dim=len(ua) * len(ub),
                                         e_ref=e_ref, e_production=e_prod, diff=float("nan"), err_ref_mha=float("nan"),
                                         err_production_mha=float("nan"), t_ref=t1 - t0, t_production=0.0))
                        continue
                else:
                    sa = cistring.addrs2str(system.norb, system.nelec[0], ua)
                    sb = cistring.addrs2str(system.norb, system.nelec[1], ub)
                    e_sf, *_ = solve_fermion((np.asarray(sa), np.asarray(sb)), system.h1, system.eri)
                    e_prod = float(e_sf) + system.ecore
                t2 = time.time()
                rows.append(dict(family=family, setting=label, shots=S, phase=phase, seed=k, dim=len(ua) * len(ub),
                                 e_ref=e_ref, e_production=e_prod, diff=e_prod - e_ref,
                                 err_ref_mha=1e3 * (e_ref - system.fci_energy), err_production_mha=1e3 * (e_prod - system.fci_energy),
                                 t_ref=t1 - t0, t_production=t2 - t1))
    return label, rows


def _load_runs(path: Path) -> dict:
    stored = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["energy"] not in ("", "None"):
                key = (r["family"], r["setting"], int(r["shots"]), r["phase"], int(r["seed"]))
                stored[key] = (float(r["energy"]), (int(r["dim"]), int(r["n_alpha"]), int(r["distinct"])), float(r["gs_weight"]))
    return stored


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--max-shots", type=int, default=None, help="only budgets up to this value")
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    ap.add_argument("--runs", default=None, help="runs.csv with the production energies (default for molecules: results/<name>/runs.csv)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    system = load_or_build(cfg.system, cfg.cache_dir)
    hubbard = _diag_v(system) is not None
    runs = a.runs or (None if hubbard else str(Path(cfg.outdir) / "runs.csv"))
    stored = _load_runs(Path(runs)) if runs else None
    spec_bounds = None
    spec_file = Path(cfg.outdir) / "spectrum.json"
    if spec_file.exists():
        import json

        from pitesqd.linalg import Spectrum

        spec_bounds = Spectrum(*json.loads(spec_file.read_text()))
    shots = [s for s in cfg.bench.shots if a.max_shots is None or s <= a.max_shots]
    seeds = [(SELECT, cfg.bench.select_seeds), (EVAL, cfg.bench.eval_seeds)]
    tasks = [(fam, s, shots, seeds, cfg.bench.symmetrize_spin)
             for fam, specs in cfg.bench.families.items() if a.families is None or fam in a.families
             for spec in specs for s in expand_grid(spec)]
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    ref_name = "exact block solver" if hubbard else "selected-CI Lanczos"
    prod_name = "solve_fermion" if stored is None else f"stored energies ({runs})"
    print(f"{cfg.name}: {len(tasks)} settings, budgets {shots}; reference = {ref_name}; production = {prod_name}", flush=True)
    rows = []
    with ProcessPoolExecutor(max(1, a.workers), mp_context=mp.get_context("spawn"), initializer=_init, initargs=(system, stored, spec_bounds)) as ex:
        futs = [ex.submit(_one_setting, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            label, r = fut.result()
            rows += r
            nm = sum(np.isnan(x["diff"]) for x in r)
            print(f"  [{i}/{len(tasks)}] {label}: {sum(x['diff'] > 1e-6 for x in r)} of {len(r)} above reference"
                  + (f"; {nm} not replayed exactly (dimension or ground-state weight differs)" if nm else ""), flush=True)
    out = Path(a.out or Path(cfg.outdir) / "solver_check.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    nm = sum(np.isnan(r["diff"]) for r in rows)
    if nm:
        print(f"WARNING: {nm} subspaces not reproduced (dim or GS weight differs from runs.csv, e.g. other spectral bounds); excluded")
    rows_ok = [r for r in rows if not np.isnan(r["diff"])]
    d = np.array([r["diff"] for r in rows_ok])
    print(f"{cfg.name}: {len(rows_ok)} subspaces; max(E_reference - E_production) = {(-d).max():.1e} Ha (should be <= 1e-8)")
    bad = d > 1e-6
    print(f"production energy above the reference (> 1 uHa) in {bad.sum()} of {len(d)} subspaces "
          f"({100 * bad.mean():.1f}%), max {1e3 * d.max():.3f} mHa")
    by = {}
    for r, b in zip(rows_ok, bad):
        key = (r["family"], r["shots"])
        n, k = by.get(key, (0, 0))
        by[key] = (n + 1, k + int(b))
    for (fam, S), (n, k) in sorted(by.items()):
        if k:
            print(f"  {fam:12s} shots={S:<7d} {k}/{n}")
    tr, tp = sum(r["t_ref"] for r in rows), sum(r["t_production"] for r in rows_ok)
    print(f"time: reference {tr:.0f} s, production {tp:.0f} s; wrote {out}")


if __name__ == "__main__":
    main()
