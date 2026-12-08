"""Two-qubit gate cost per circuit execution, and shots x gates to reach the target errors.

The benchmark compares samplers at equal circuit executions. Their circuits differ in size, so this script
transpiles each sampler's circuit for the selected settings to an IBM heavy-hex device model (FakeFez, ffsim
pre-init passes) and counts two-qubit gates:

* LUCJ: the actual circuit (HF + LUCJ operator), exact count.
* SKQD: Krylov state k is HF + k Trotter steps of length dt; shots are split equally over k = 0..d-1, so the
  mean cost per execution is G_HF + G_step (d - 1) / 2.
* PITE: base state (HF or LUCJ) + one ancilla-coupled Trotter step per filter application.

SKQD and PITE are LOWER BOUNDS: one first-order Trotter step per time step dt (SKQD) and per PITE filter
application (PITE), and for molecules a double factorization truncated at --df-tol. The benchmark itself used
exact time evolution and exact filters, so the true circuits at the same accuracy are longer. Lower bounds
favour SKQD and PITE in the comparison with LUCJ, so a conclusion against them is conservative.

A second, cost-aware comparison fixes one setting per family, chosen on the selection seeds by the smallest
(shots to target) x (gates per shot), and evaluates it on the evaluation seeds; this answers whether a cheaper
setting (e.g. heavy-hex LUCJ, small Krylov dimension) changes the conclusion.

Usage: python scripts/gate_costs.py CONFIG.yaml [CONFIG2.yaml ...] [--opt-level 1] [--df-tol 1e-3]
Writes results/<name>/gate_costs.json and prints a table.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from pitesqd.benchmark import EVAL, SELECT, shots_to_target
from pitesqd.circuits import DiagCoulombForm, df_hamiltonian, df_trotter_step, hf_prep, lucj_circuit, trotter_steps, two_qubit_count
from pitesqd.config import load_config
from pitesqd.systems import load_or_build

FAMILIES = ["LUCJ", "SKQD", "PITE", "PITE-centre"]


def _count(qc, opt: int) -> int:
    return two_qubit_count(qc, optimization_level=opt)


def costs_for(config: str, opt: int, df_tol: float) -> dict:
    cfg = load_config(config)
    system = load_or_build(cfg.system, cfg.cache_dir)
    outdir = Path(cfg.outdir)
    res = json.loads((outdir / "benchmark.json").read_text())
    metas = {(m["family"], m["setting"]): m for m in json.loads((outdir / "samplers.json").read_text())}
    L = system.norb
    t0 = time.time()
    hubbard = True
    try:
        form = DiagCoulombForm.from_system(system)
    except ValueError:
        hubbard = False
    if hubbard:
        step = trotter_steps(form, 0.1, 1, order=1)
        step_c = trotter_steps(form, 0.1, 1, control=2 * L, nq=2 * L + 1, order=1)
        n_factors = None
    else:
        df = df_hamiltonian(system, tol=df_tol)
        n_factors = len(df.diag_coulomb_mats)
        step = df_trotter_step(system, 0.1, df=df)
        step_c = df_trotter_step(system, 0.1, control=2 * L, nq=2 * L + 1, df=df)
    g_hf = _count(hf_prep(system), opt)
    g_step = _count(step, opt)
    g_step_c = _count(step_c, opt)
    lucj_cache: dict = {}

    def g_lucj(n_reps, pairs, optimize=False) -> int:
        key = (int(n_reps), str(pairs), bool(optimize))
        if key not in lucj_cache:
            lucj_cache[key] = _count(lucj_circuit(system, *key), opt)
        return lucj_cache[key]

    def per_shot(fam: str, spec: dict) -> int:
        if spec["kind"] == "lucj":
            return g_lucj(spec["n_reps"], spec["pairs"], spec.get("optimize", False))
        if spec["kind"] == "skqd":
            return int(round(g_hf + g_step * (int(spec["krylov_dim"]) - 1) / 2))
        if spec["kind"] == "pite":
            base = g_hf if spec.get("base", "hf") == "hf" else g_lucj(spec.get("n_reps", 1), spec.get("pairs", "heavy-hex"))
            return base + int(spec.get("steps", 1)) * g_step_c
        raise ValueError(spec["kind"])

    shots = [int(s) for s in res["config"]["shots"]]
    out = dict(system=res["system"]["name"], qubits=2 * L, opt_level=opt, df_tol=None if hubbard else df_tol, df_factors=n_factors,
               g_hf=g_hf, g_trotter_step=g_step, g_trotter_step_controlled=g_step_c, lucj=dict((f"{k}", v) for k, v in lucj_cache.items()),
               families={})
    for fam in FAMILIES:
        if fam not in res["shots_to_target"]:
            continue
        out["families"][fam] = {}
        for t, s2t in res["shots_to_target"][fam].items():
            S = next((s for s in shots if s >= s2t), shots[-1]) if math.isfinite(s2t) else shots[-1]
            setting = res["selection"][fam][str(S)]
            g = per_shot(fam, metas[(fam, setting)]["spec"])
            out["families"][fam][t] = dict(shots=s2t, setting=setting, gates_per_shot=g,
                                           gate_shots=g * s2t if math.isfinite(s2t) else math.inf)
    # cost-aware selection: one fixed setting per family, chosen on the SELECTION seeds by the smallest
    # (shots to target) x (2q gates per shot), then evaluated on the evaluation seeds
    curves = defaultdict(list)
    with (outdir / "runs.csv").open() as f:
        for r in csv.DictReader(f):
            e = float(r["error"]) if r["error"] not in ("", "None") else math.inf
            curves[(r["family"], r["setting"], r["phase"], int(r["shots"]))].append(e)
    out["cost_aware"] = {}
    for fam in FAMILIES:
        if fam not in res["shots_to_target"]:
            continue
        out["cost_aware"][fam] = {}
        settings = [k[1] for k in metas if k[0] == fam]
        for t in res["shots_to_target"][fam]:
            eps = float(t) * 1e-3
            best = None
            for st in settings:
                g = per_shot(fam, metas[(fam, st)]["spec"])
                sel = [float(np.mean(curves[(fam, st, SELECT, S)])) for S in shots]
                c = g * shots_to_target(shots, sel, eps)
                if best is None or c < best[0]:
                    best = (c, st, g)
            _, st, g = best
            ev = shots_to_target(shots, [float(np.mean(curves[(fam, st, EVAL, S)])) for S in shots], eps)
            out["cost_aware"][fam][t] = dict(setting=st, gates_per_shot=g, shots=ev, gate_shots=g * ev if math.isfinite(ev) else math.inf)
    out["lucj"] = {f"n_reps={k[0]},pairs={k[1]},optimize={k[2]}": v for k, v in lucj_cache.items()}
    out["seconds"] = time.time() - t0
    (outdir / "gate_costs.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def fmt(x: float) -> str:
    return "n.r." if not math.isfinite(x) else f"{x:.3g}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--opt-level", type=int, default=1)
    ap.add_argument("--df-tol", type=float, default=1e-3)
    a = ap.parse_args()
    for c in a.configs:
        r = costs_for(c, a.opt_level, a.df_tol)
        t = str(load_config(c).bench.primary_target_mha)
        print(f"== {r['system']} ({r['qubits']} qubits; opt level {r['opt_level']}; DF factors {r['df_factors']}; "
              f"2q gates: HF {r['g_hf']}, Trotter step {r['g_trotter_step']}, ancilla-coupled step {r['g_trotter_step_controlled']}; "
              f"{r['seconds']:.0f} s)")
        print(f"   {'family':12s} {'shots':>10s} {'2q/shot':>10s} {'shots x 2q':>12s}  setting (target {t} mHa)")
        for fam, d in r["families"].items():
            x = d.get(t)
            if x:
                print(f"   {fam:12s} {fmt(x['shots']):>10s} {x['gates_per_shot']:>10d} {fmt(x['gate_shots']):>12s}  {x['setting']}")
        base = r["families"].get("LUCJ", {}).get(t)
        pite = r["families"].get("PITE", {}).get(t)
        if base and pite and math.isfinite(base["gate_shots"]) and math.isfinite(pite["gate_shots"]):
            print(f"   gate-weighted ratio LUCJ/PITE = {base['gate_shots'] / pite['gate_shots']:.3g} "
                  f"(shot ratio {base['shots'] / pite['shots']:.3g}); PITE cost is a lower bound")
        print("   cost-aware selection (one setting per family, chosen on selection seeds by shots x 2q):")
        for fam, d in r["cost_aware"].items():
            x = d.get(t)
            if x:
                print(f"   {fam:12s} {fmt(x['shots']):>10s} {x['gates_per_shot']:>10d} {fmt(x['gate_shots']):>12s}  {x['setting']}")
        b, p = r["cost_aware"].get("LUCJ", {}).get(t), r["cost_aware"].get("PITE", {}).get(t)
        if b and p and math.isfinite(b["gate_shots"]) and math.isfinite(p["gate_shots"]):
            print(f"   cost-aware gate-weighted ratio LUCJ/PITE = {b['gate_shots'] / p['gate_shots']:.3g}")
    np.seterr(all="ignore")


if __name__ == "__main__":
    main()
