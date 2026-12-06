#!/usr/bin/env python
"""Bootstrap confidence intervals for shots-to-target and the kill-test ratio.

The selected setting per budget is kept fixed (as chosen on the selection seeds); the
evaluation sample sets are resampled with replacement, the mean-error curve and the
interpolated shots-to-target are recomputed, and percentile intervals are reported.
This quantifies Monte Carlo uncertainty only; it does not change the pre-registered rule.

  python scripts/bootstrap_ci.py results/n2_eq_24q [results/...] --n-boot 2000
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from pitesqd.benchmark import EVAL, shots_to_target


def load(outdir: Path):
    res = json.loads((outdir / "benchmark.json").read_text())
    errs = defaultdict(list)  # (family, setting, shots) -> list of errors over eval seeds
    with (outdir / "runs.csv").open() as f:
        for r in csv.DictReader(f):
            if r["phase"] != EVAL:
                continue
            e = float(r["error"]) if r["error"] not in ("", "None") else math.inf
            errs[(r["family"], r["setting"], int(r["shots"]))].append(e)
    return res, errs


def boot(outdir: Path, n_boot: int, seed: int) -> dict:
    res, errs = load(outdir)
    shots = [int(s) for s in res["config"]["shots"]]
    targets = res["config"]["targets_mha"]
    rng = np.random.default_rng(seed)
    out: dict = {"system": res["system"]["name"], "n_boot": n_boot, "families": {}}
    samples: dict[str, dict[float, np.ndarray]] = {}
    for fam, sel in res["selection"].items():
        mats = [np.array(errs[(fam, sel[str(S)], S)]) for S in shots]
        draws = {t: np.empty(n_boot) for t in targets}
        for b in range(n_boot):
            curve = [float(np.mean(m[rng.integers(0, len(m), len(m))])) for m in mats]
            for t in targets:
                draws[t][b] = shots_to_target(shots, curve, t * 1e-3)
        samples[fam] = draws
        out["families"][fam] = {
            str(t): dict(point=res["shots_to_target"][fam][str(t)],
                         lo=float(np.percentile(draws[t], 2.5)), hi=float(np.percentile(draws[t], 97.5)),
                         frac_unreached=float(np.mean(np.isinf(draws[t]))))
            for t in targets
        }
    k = res.get("kill_test")
    if k and k["candidate"] in samples and k["baseline"] in samples:
        t = k["target_mha"]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = samples[k["baseline"]][t] / samples[k["candidate"]][t]
        fin = ratio[np.isfinite(ratio)]
        out["kill_ratio"] = dict(point=k["ratio"], lo=float(np.percentile(fin, 2.5)) if len(fin) else math.nan,
                                 hi=float(np.percentile(fin, 97.5)) if len(fin) else math.nan,
                                 p_pass=float(np.mean(ratio >= k["threshold"])), threshold=k["threshold"])
    if "SKQD" in samples and "PITE" in samples:
        t = res["config"]["primary_target_mha"]
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = samples["SKQD"][t] / samples["PITE"][t]
        fin = r2[np.isfinite(r2)]
        out["skqd_over_pite"] = dict(lo=float(np.percentile(fin, 2.5)) if len(fin) else math.nan,
                                     hi=float(np.percentile(fin, 97.5)) if len(fin) else math.nan,
                                     p_pite_better=float(np.mean(r2 > 1.0)))
    (outdir / "bootstrap.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def fmt(x) -> str:
    return "n.r." if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.3g}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for d in a.dirs:
        o = boot(Path(d), a.n_boot, a.seed)
        print(f"== {o['system']}")
        k = o.get("kill_ratio")
        if k:
            ci = f"[95% CI {fmt(k['lo'])}-{fmt(k['hi'])}]"
            print(f"   kill ratio LUCJ/PITE: {fmt(k['point'])} {ci}, P(ratio >= {k['threshold']}) = {k['p_pass']:.2f}")
        s = o.get("skqd_over_pite")
        if s:
            print(f"   SKQD/PITE shots: 95% CI {fmt(s['lo'])}-{fmt(s['hi'])}, P(PITE needs fewer shots than SKQD) = {s['p_pite_better']:.2f}")


if __name__ == "__main__":
    main()
