#!/usr/bin/env python
"""Freeze the hardware sampler settings from the noiseless benchmark of the same system.

For each family the setting selected (on the selection seeds) at the budget closest to the
hardware budget is written to JSON; run this before the QPU job and commit the file, so the
hardware settings are fixed before any hardware data exist.

  python scripts/select_hw_params.py results/hubbard6_u4 --hw-budget 1000

The hardware job spends more shots than this budget; the comparison is made on subsampled
curves, and the 12-qubit subspace saturates beyond ~1000 shots, so the largest benchmarked budget
below saturation is used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse(setting: str) -> dict:
    kind, *kv = setting.split(",")
    out = {}
    for item in kv:
        k, v = item.split("=", 1)
        try:
            out[k] = json.loads(v.lower()) if v.lower() in ("true", "false") else (float(v) if "." in v else int(v))
        except ValueError:
            out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir")
    ap.add_argument("--hw-budget", type=int, default=30000)
    a = ap.parse_args()
    res = json.loads((Path(a.result_dir) / "benchmark.json").read_text())
    budgets = [int(s) for s in res["config"]["shots"]]
    S = min(budgets, key=lambda b: abs(b - a.hw_budget))
    sel = {fam: parse(d[str(S)]) for fam, d in res["selection"].items()}
    params = {}
    if "LUCJ" in sel:
        params["lucj"] = {k: sel["LUCJ"][k] for k in ("n_reps", "pairs", "optimize") if k in sel["LUCJ"]}
    if "SKQD" in sel:
        params["skqd"] = {"krylov_dim": sel["SKQD"]["krylov_dim"], "dt_units": sel["SKQD"]["dt_units"], "steps_per_dt": 1}
    if "PITE-trotter" in sel:  # the implementable (Trotterized) circuit, if it was benchmarked
        p = sel["PITE-trotter"]
        params["pite"] = {"x_units": p["x_units"], "centre": p.get("centre", "ccsd"), "steps": p.get("steps", 1),
                          "n_trotter": p.get("n_trotter", 1)}
    elif "PITE" in sel:
        hf = [parse(res["selection"]["PITE"][str(b)]) for b in budgets]
        hf = [p for p in hf if p.get("base") == "hf"]
        p = sel["PITE"] if sel["PITE"].get("base") == "hf" else (hf[-1] if hf else sel["PITE"])
        params["pite"] = {"x_units": p["x_units"], "centre": p.get("centre", "ccsd"), "steps": p.get("steps", 1), "n_trotter": 1}
    params["selected_at_budget"] = S
    out = Path(a.result_dir) / "hw_params.json"
    out.write_text(json.dumps(params, indent=1))
    print(out.read_text())


if __name__ == "__main__":
    main()
