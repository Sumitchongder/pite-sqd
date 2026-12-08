"""Sensitivity of shots-to-target and the kill ratio to the interpolation rule.

Reads the selected-setting error curves from results/<name>/benchmark.json (no SQD is rerun) and recomputes
shots to the primary target for the kill-test families and SKQD under:
  loglog floor 1e-9 Ha (pre-registered rule, floor stated in docs/research_plan.md), floor 1e-12 and 1e-6 Ha,
  linear-in-error interpolation (loglin), and no interpolation (first grid budget reaching the target).

Usage: python scripts/s2t_sensitivity.py [results]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from pitesqd.benchmark import shots_to_target

RULES = [("loglog 1e-9", "loglog", 1e-9), ("loglog 1e-12", "loglog", 1e-12), ("loglog 1e-6", "loglog", 1e-6),
         ("loglin", "loglin", 1e-9), ("grid", "grid", 1e-9)]


def fmt(x: float) -> str:
    return "not reached" if math.isinf(x) else f"{x:.3g}"


def main(root: str = "results") -> None:
    out = {}
    for f in sorted(Path(root).glob("*/benchmark.json")):
        res = json.loads(f.read_text())
        k = res.get("kill_test")
        if not k:
            continue
        shots = [int(s) for s in res["config"]["shots"]]
        t = k["target_mha"]
        curve = {fam: [res["curves"][fam][str(S)]["error_mean"] for S in shots] for fam in res["curves"]}
        print(f"== {res['system']['name']}  (target {t} mHa; kill = {k['baseline']}/{k['candidate']} >= {k['threshold']})")
        print(f"   {'rule':14s} {k['baseline']:>12s} {k['candidate']:>12s} {'SKQD':>12s} {'kill ratio':>11s} {'SKQD/PITE':>10s}")
        out[res["system"]["name"]] = {}
        for name, rule, floor in RULES:
            fams = [fam for fam in (k["baseline"], k["candidate"], "SKQD") if fam in curve]
            v = {fam: shots_to_target(shots, curve[fam], t * 1e-3, floor=floor, rule=rule) for fam in fams}
            b, c = v[k["baseline"]], v[k["candidate"]]
            ratio = b / c if math.isfinite(b) and math.isfinite(c) else math.nan
            sp = v["SKQD"] / c if "SKQD" in v and math.isfinite(v["SKQD"]) and math.isfinite(c) else math.nan
            out[res["system"]["name"]][name] = dict(shots=v, kill_ratio=ratio, skqd_over_pite=sp)
            print(f"   {name:14s} {fmt(b):>12s} {fmt(c):>12s} {fmt(v.get('SKQD', math.nan)):>12s} {ratio:11.3g} {sp:10.3g}")
    Path(root, "s2t_sensitivity.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main(*sys.argv[1:])
