#!/usr/bin/env python
"""Cross-system summary and the overall kill-test decision.

  python scripts/summarize.py results            # writes results/SUMMARY.md

Decision rule (pre-registered in docs/research_plan.md): the project continues to the
sweeps and hardware if PITE passes the per-system kill test (shots(LUCJ)/shots(PITE) >= 1.5
at 1.6 mHa, noiseless, evaluation seeds) on at least one of the 20-32 qubit systems.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

PAPER_SYSTEMS = ["hubbard10_u4", "hubbard10_u8", "n2_eq_24q", "n2_str_24q", "h2o_eq_24q", "h2o_str_24q", "hubbard14_u4", "n2_eq_32q"]


def fmt(x):
    if isinstance(x, str):
        x = float(x)
    return "n.r." if x is None or not math.isfinite(x) else f"{x:.3g}"


def fmt_ratio(x):
    if isinstance(x, str):
        x = float(x)
    if x is not None and math.isinf(x):
        return "inf (LUCJ n.r.)"
    return fmt(x)


def main(root: str = "results") -> None:
    root = Path(root)
    rows, kills = [], []
    fams: list[str] = []
    for name in PAPER_SYSTEMS + sorted(p.name for p in root.iterdir() if p.is_dir() and p.name not in PAPER_SYSTEMS):
        f = root / name / "benchmark.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        t = str(r["config"]["primary_target_mha"])
        s2t = {fam: d.get(t) for fam, d in r["shots_to_target"].items()}
        fams += [x for x in s2t if x not in fams]
        rows.append((name, 2 * r["system"]["norb"], r["system"]["dim"], s2t))
        if r.get("kill_test"):
            kills.append((name, r["kill_test"]))
    L = ["# Summary across systems", "", "Shots (circuit executions, rejected PITE shots included) to reach the primary target", "",
         "| system | qubits | FCI dim | " + " | ".join(fams) + " |", "| --- | --- | --- |" + " --- |" * len(fams)]
    for name, q, dim, s2t in rows:
        L.append(f"| {name} | {q} | {dim} | " + " | ".join(fmt(s2t.get(f)) for f in fams) + " |")
    L += ["", "## Kill test per system", "", "| system | shots LUCJ | shots PITE | ratio | pass |", "| --- | --- | --- | --- | --- |"]
    paper_pass = False
    for name, k in kills:
        verdict = "yes" if k["passed"] else "no"
        L.append(f"| {name} | {fmt(k['baseline_shots'])} | {fmt(k['candidate_shots'])} | {fmt_ratio(k['ratio'])} | {verdict} |")
        paper_pass |= bool(k["passed"]) and name in PAPER_SYSTEMS
    done = [n for n, _ in kills if n in PAPER_SYSTEMS]
    L += ["", f"Paper systems with results: {len(done)} of {len(PAPER_SYSTEMS)}.",
          f"Overall decision: **{'CONTINUE' if paper_pass else ('STOP (write up as a negative result)' if done else 'PENDING')}**"]
    out = root / "SUMMARY.md"
    out.write_text("\n".join(L) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main(*sys.argv[1:])
