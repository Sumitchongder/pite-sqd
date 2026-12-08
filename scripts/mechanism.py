"""Why do concentrated samplers need more shots? Subspace statistics from the benchmark data.

For every system and sampler family (the setting selected at each budget, evaluation seeds) this collects
from runs.csv: mean SQD error, number of distinct sampled strings (the SQD subspace is their product),
subspace dimension, ground-state weight inside the subspace, and accepted / executed shots. It writes
results/<name>/mechanism.csv, a four-panel figure per system and one cross-system table.

With --states it also rebuilds the selected sampler states (noiseless, as in the benchmark) and reports how
spread out their string distribution is: the participation ratio PR = 1 / sum_s q_s^2 and the Shannon
effective number exp(H) of the spin-averaged string marginal q (alpha and beta strings pooled, matching the
union used to build the subspace), the tail weight 1 - max_s q_s (probability that a drawn string is not the
dominant one, usually Hartree-Fock), the expected number of distinct strings after the budget's accepted
shots (independent-draw approximation), acceptance and overlap with the exact ground state.

Usage: python scripts/mechanism.py [results] [--systems a b ...] [--states] [--budget 10000]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from pitesqd import plotstyle
from pitesqd.benchmark import EVAL

FIELDS = ["system", "family", "shots", "setting", "error_mha", "n_strings", "dim", "gs_weight", "missing_weight", "accept_fraction",
          "distinct"]


def collect(outdir: Path) -> list[dict]:
    res = json.loads((outdir / "benchmark.json").read_text())
    shots = [int(s) for s in res["config"]["shots"]]
    by = defaultdict(list)
    with (outdir / "runs.csv").open() as f:
        for r in csv.DictReader(f):
            if r["phase"] == EVAL:
                by[(r["family"], r["setting"], int(r["shots"]))].append(r)
    rows = []
    for fam, sel in res["selection"].items():
        for S in shots:
            ev = by.get((fam, sel[str(S)], S), [])
            if not ev:
                continue
            err = [float(r["error"]) if r["error"] not in ("", "None") else math.inf for r in ev]
            w = [float(r["gs_weight"]) for r in ev]
            rows.append(dict(
                system=res["system"]["name"], family=fam, shots=S, setting=sel[str(S)],
                error_mha=1e3 * float(np.mean(err)),
                n_strings=float(np.mean([int(r["n_alpha"]) for r in ev])),
                dim=float(np.mean([int(r["dim"]) for r in ev])),
                gs_weight=float(np.mean(w)), missing_weight=float(np.mean([1.0 - x for x in w])),
                accept_fraction=float(np.mean([int(r["accepted"]) / max(1, int(r["executions"])) for r in ev])),
                distinct=float(np.mean([int(r["distinct"]) for r in ev])),
            ))
    return rows


def figure(rows: list[dict], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plotstyle.apply(plt)
    fams = [f for f in plotstyle.FAMILIES if any(r["family"] == f for r in rows)]
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.0))
    panels = [("error_mha", "mean SQD error (mHa)", True), ("n_strings", "distinct sampled strings", True),
              ("missing_weight", "ground-state weight outside subspace", True), ("dim", "subspace dimension", True)]
    for a, (key, label, logy) in zip(ax.flat, panels):
        for fam in fams:
            pts = sorted((r["shots"], r[key]) for r in rows if r["family"] == fam and math.isfinite(r[key]) and (r[key] > 0 or not logy))
            if pts:
                a.plot(*zip(*pts), marker=plotstyle.MARKER[fam], color=plotstyle.COLOR[fam], label=fam)
        a.set_xscale("log")
        if logy:
            a.set_yscale("log")
        a.set_xlabel("circuit executions")
        a.set_ylabel(label)
    ax[0, 0].axhline(1.6, color="#888888", linewidth=0.8, linestyle="--")
    ax[0, 0].legend(ncol=2)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)


def state_stats(outdir: Path, config: Path, budget: int) -> list[dict]:
    from pyscf.fci import cistring

    from pitesqd.config import load_config
    from pitesqd.linalg import Spectrum
    from pitesqd.samplers import Context, build_sampler
    from pitesqd.systems import load_or_build

    res = json.loads((outdir / "benchmark.json").read_text())
    cfg = load_config(config)
    system = load_or_build(cfg.system, cfg.cache_dir)
    ctx = Context(system)
    if "spectrum" in res:
        ctx._spec = Spectrum(*res["spectrum"])
    shots = [int(s) for s in res["config"]["shots"]]
    S = min(shots, key=lambda s: abs(math.log(s / budget)))
    metas = {(m["family"], m["setting"]): m for m in json.loads((outdir / "samplers.json").read_text())}
    na = cistring.num_strings(system.norb, system.nelec[0])
    c0 = np.asarray(system.fci_vec).ravel()
    out = []
    for fam, sel in res["selection"].items():
        m = metas[(fam, sel[str(S)])]
        o = build_sampler(ctx, m["spec"])
        w = np.array([c.weight * c.accept for c in o.circuits])
        p = sum(wi * np.abs(c.state) ** 2 / max(np.sum(np.abs(c.state) ** 2), 1e-300) for wi, c in zip(w, o.circuits)) / w.sum()
        P = p.reshape(na, -1)
        q = 0.5 * (P.sum(axis=1) + P.sum(axis=0)) if P.shape[0] == P.shape[1] else P.sum(axis=1)
        q = q / q.sum()
        nz = q[q > 0]
        ov = [abs(np.vdot(c0, c.state)) ** 2 / max(np.sum(np.abs(c.state) ** 2), 1e-300) for c in o.circuits]
        overlap = float(np.dot(w, ov) / w.sum())
        accept = float(w.sum() / sum(c.weight for c in o.circuits))
        n_draws = 2 * S * accept if P.shape[0] == P.shape[1] else S * accept  # strings drawn: one alpha + one beta per shot
        out.append(dict(system=res["system"]["name"], family=fam, shots=S, setting=sel[str(S)], accept=accept, gs_overlap=overlap,
                        tail_strings=float(1.0 - q.max()),
                        expected_strings=float(np.sum(-np.expm1(n_draws * np.log1p(-np.minimum(q, 1 - 1e-16))))),
                        pr_configs=float(1.0 / np.sum(p ** 2)), pr_strings=float(1.0 / np.sum(nz ** 2)),
                        eff_strings=float(np.exp(-np.sum(nz * np.log(nz)))), n_strings_total=int(len(q))))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="results")
    ap.add_argument("--systems", nargs="*", default=None)
    ap.add_argument("--states", action="store_true")
    ap.add_argument("--budget", type=int, default=10000, help="budget whose selected settings --states uses")
    a = ap.parse_args()
    root = Path(a.root)
    dirs = sorted(d for d in root.iterdir() if (d / "benchmark.json").exists() and (d / "runs.csv").exists())
    if a.systems:
        dirs = [d for d in dirs if d.name in a.systems]
    allrows, srows = [], []
    for d in dirs:
        rows = collect(d)
        allrows += rows
        with (d / "mechanism.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        figure(rows, root / "figures_paper" / f"mechanism_{d.name}", d.name)
        if a.states and Path(f"configs/{d.name}.yaml").exists():
            st = state_stats(d, Path(f"configs/{d.name}.yaml"), a.budget)
            srows += st
            for r in st:
                print(f"{r['system']:14s} {r['family']:12s} S={r['shots']:<7d} accept={r['accept']:.3f} overlap={r['gs_overlap']:.3f} "
                      f"PR(strings)={r['pr_strings']:.1f} eff(strings)={r['eff_strings']:.1f} of {r['n_strings_total']} "
                      f"PR(configs)={r['pr_configs']:.1f} tail={r['tail_strings']:.3g} E[strings]={r['expected_strings']:.0f}", flush=True)
        print(f"{d.name}: {len(rows)} rows", flush=True)
    with (root / "mechanism_all.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(allrows)
    if srows:
        with (root / "mechanism_states.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(srows[0]))
            w.writeheader()
            w.writerows(srows)


if __name__ == "__main__":
    main()
