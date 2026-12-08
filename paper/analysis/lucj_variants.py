"""Sensitivity of the kill ratio to the LUCJ variants allowed in selection (reads runs.csv; no SQD)."""
import csv, json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from pitesqd.benchmark import shots_to_target

def curves(outdir):
    by = defaultdict(list)
    with (outdir / "runs.csv").open() as f:
        for r in csv.DictReader(f):
            by[(r["family"], r["setting"], r["phase"], int(r["shots"]))].append(r)
    return by

def s2t_family(by, shots, fam, keep, eps, rng=None, curve_out=None):
    settings = sorted({k[1] for k in by if k[0] == fam and keep(k[1])})
    if not settings:
        return math.nan
    errs = []
    for S in shots:
        def score(st):
            rows = by.get((fam, st, "select", S), [])
            return np.mean([float(r["energy"]) if r["energy"] not in ("", "None") else math.inf for r in rows]) if rows else math.inf
        best = min(settings, key=score)
        ev = np.array([float(r["error"]) if r["error"] not in ("", "None") else math.inf for r in by[(fam, best, "eval", S)]])
        if rng is not None:
            ev = ev[rng.integers(0, len(ev), len(ev))]
        errs.append(float(np.mean(ev)))
    if curve_out is not None:
        curve_out.extend(errs)
    return shots_to_target(shots, errs, eps)

def main(root="results", n_boot=2000):
    out = {}
    for d in sorted(Path(root).iterdir()):
        if not (d / "runs.csv").exists() or not (d / "benchmark.json").exists():
            continue
        res = json.loads((d / "benchmark.json").read_text())
        if not res.get("kill_test") or d.name in ("smoke", "hubbard6_u4"):
            continue
        shots = [int(s) for s in res["config"]["shots"]]
        eps = res["config"]["primary_target_mha"] * 1e-3
        by = curves(d)
        rows = {}
        for name, keep in [("all", lambda s: True), ("optimize=False", lambda s: "optimize=False" in s), ("optimize=True", lambda s: "optimize=True" in s)]:
            cv = []
            lu = s2t_family(by, shots, "LUCJ", keep, eps, curve_out=cv)
            pi = s2t_family(by, shots, "PITE", lambda s: True, eps)
            rng = np.random.default_rng(7)
            boots = []
            for _ in range(n_boot):
                a = s2t_family(by, shots, "LUCJ", keep, eps, rng)
                b = s2t_family(by, shots, "PITE", lambda s: True, eps, rng)
                boots.append(a / b if math.isfinite(a) and math.isfinite(b) else (math.inf if math.isfinite(b) else math.nan))
            boots = np.array(boots)
            fin = boots[np.isfinite(boots)]
            if math.isnan(lu):
                continue
            rows[name] = dict(lucj=lu, pite=pi, ratio=lu / pi if math.isfinite(lu) and math.isfinite(pi) else math.nan,
                              lo=float(np.percentile(fin, 2.5)) if len(fin) else math.nan, hi=float(np.percentile(fin, 97.5)) if len(fin) else math.nan,
                              p_pass=float(np.mean(boots >= 1.5)), lucj_err_max_budget_mha=1e3 * cv[-1] if cv else math.nan,
                              frac_lucj_unreached=float(np.mean(np.isinf(boots))))
        out[d.name] = rows
        print(d.name, {k: f"{v['ratio']:.3g} [{v['lo']:.3g}-{v['hi']:.3g}] P={v['p_pass']:.2f} (LUCJ {v['lucj']:.3g}; err@max {v['lucj_err_max_budget_mha']:.3g} mHa)" for k, v in rows.items()}, flush=True)
    Path(root, "lucj_variants.json").write_text(json.dumps(out, indent=1, default=str))

if __name__ == "__main__":
    main(*sys.argv[1:2], *(int(x) for x in sys.argv[2:3]))
