"""Compare ``solve_fermion`` with the exact block solver on the benchmark's own SQD subspaces.

For a Hubbard config (two-body part diagonal in the sampling basis) this replays the benchmark draws (same
settings, budgets, seeds and random streams as ``pitesqd bench``) and diagonalises every subspace twice:
with ``qiskit_addon_sqd.fermion.solve_fermion`` and with ``pitesqd.sqd.solve_diag_coulomb``. It writes one
CSV row per subspace and prints how often, and by how much, ``solve_fermion`` lies above the exact lowest
eigenvalue of the projected Hamiltonian.

Usage: python scripts/check_sqd_solver.py CONFIG.yaml [--max-shots 3162] [--families LUCJ PITE] [--workers N]
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pyscf.fci import cistring
from qiskit_addon_sqd.fermion import solve_fermion

from pitesqd.benchmark import EVAL, SELECT, _seed, expand_grid, setting_label
from pitesqd.config import load_config
from pitesqd.samplers import Context, build_sampler
from pitesqd.sqd import _diag_v, draw, solve_diag_coulomb, subspace_addresses
from pitesqd.systems import load_or_build

_W: dict = {}


def _init(system) -> None:
    _W["ctx"] = Context(system)


def _one_setting(args):
    family, spec, shots, seeds, symmetrize = args
    ctx = _W["ctx"]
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
                t0 = time.time()
                e_block = solve_diag_coulomb(system, ua, ub, V) + system.ecore
                t1 = time.time()
                sa = cistring.addrs2str(system.norb, system.nelec[0], ua)
                sb = cistring.addrs2str(system.norb, system.nelec[1], ub)
                e_sf, *_ = solve_fermion((np.asarray(sa), np.asarray(sb)), system.h1, system.eri)
                e_sf = float(e_sf) + system.ecore
                t2 = time.time()
                rows.append(dict(family=family, setting=label, shots=S, phase=phase, seed=k, dim=len(ua) * len(ub),
                                 e_block=e_block, e_solve_fermion=e_sf, diff=e_sf - e_block,
                                 err_block_mha=1e3 * (e_block - system.fci_energy), err_sf_mha=1e3 * (e_sf - system.fci_energy),
                                 t_block=t1 - t0, t_solve_fermion=t2 - t1))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--max-shots", type=int, default=None, help="only budgets up to this value")
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    system = load_or_build(cfg.system, cfg.cache_dir)
    if _diag_v(system) is None:
        raise SystemExit("this check applies to Hamiltonians with a diagonal two-body part (Hubbard, site basis)")
    shots = [s for s in cfg.bench.shots if a.max_shots is None or s <= a.max_shots]
    seeds = [(SELECT, cfg.bench.select_seeds), (EVAL, cfg.bench.eval_seeds)]
    tasks = [(fam, s, shots, seeds, cfg.bench.symmetrize_spin)
             for fam, specs in cfg.bench.families.items() if a.families is None or fam in a.families
             for spec in specs for s in expand_grid(spec)]
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    rows = []
    with ProcessPoolExecutor(max(1, a.workers), mp_context=mp.get_context("spawn"), initializer=_init, initargs=(system,)) as ex:
        for r in ex.map(_one_setting, tasks):
            rows += r
    out = Path(a.out or Path(cfg.outdir) / "solver_check.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    d = np.array([r["diff"] for r in rows])
    print(f"{cfg.name}: {len(rows)} subspaces; max(E_block - E_solve_fermion) = {(-d).max():.1e} Ha (should be <= 1e-8)")
    bad = d > 1e-6
    print(f"solve_fermion above the exact subspace minimum (> 1 uHa) in {bad.sum()} of {len(d)} subspaces "
          f"({100 * bad.mean():.1f}%), max {1e3 * d.max():.3f} mHa")
    by = {}
    for r, b in zip(rows, bad):
        key = (r["family"], r["shots"])
        n, k = by.get(key, (0, 0))
        by[key] = (n + 1, k + int(b))
    for (fam, S), (n, k) in sorted(by.items()):
        if k:
            print(f"  {fam:12s} shots={S:<7d} {k}/{n}")
    tb, ts = sum(r["t_block"] for r in rows), sum(r["t_solve_fermion"] for r in rows)
    print(f"time: block solver {tb:.0f} s, solve_fermion {ts:.0f} s; wrote {out}")


if __name__ == "__main__":
    main()
