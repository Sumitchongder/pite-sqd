"""Figures and a Markdown report from ``runs.csv`` / ``benchmark.json``."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .benchmark import EVAL, shots_to_target  # noqa: E402

COLORS = {"LUCJ": "#7f7f7f", "SKQD": "#2a6fdb", "PITE": "#d9822b", "PITE-HF": "#d9822b", "PITE-LUCJ": "#b8562b",
          "ITE-ideal": "#2ca02c", "Ground": "#000000"}
CHEM_ACC = 1.6e-3


def _load(outdir: Path):
    res = json.loads((outdir / "benchmark.json").read_text())
    rows = list(csv.DictReader((outdir / "runs.csv").open()))
    for r in rows:
        for k in ("shots", "seed", "dim", "n_alpha", "n_beta", "distinct", "executions", "accepted"):
            r[k] = int(r[k])
        for k in ("energy", "error", "gs_weight"):
            r[k] = float(r[k]) if r[k] not in ("", "None") else math.inf
    metas = json.loads((outdir / "samplers.json").read_text())
    return res, rows, metas


def per_setting_s2t(rows: list[dict], shots: list[int], eps: float) -> dict[str, float]:
    acc = defaultdict(list)
    for r in rows:
        if r["phase"] == EVAL:
            acc[(r["setting"], r["shots"])].append(r["error"])
    settings = sorted({k[0] for k in acc})
    out = {}
    for st in settings:
        errs = [float(np.mean(acc[(st, S)])) if (st, S) in acc else math.inf for S in shots]
        out[st] = shots_to_target(shots, errs, eps)
    return out


def make_figures(outdir: str | Path) -> list[Path]:
    outdir = Path(outdir)
    figdir = outdir / "figures"
    figdir.mkdir(exist_ok=True)
    res, rows, metas = _load(outdir)
    shots = res["config"]["shots"]
    paths = []

    # 1. energy error vs shots (selected setting per budget)
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for fam, curve in res["curves"].items():
        e = np.array([curve[str(S)]["error_mean"] for S in shots])
        se = np.array([curve[str(S)]["error_sem"] for S in shots])
        ok = np.isfinite(e)
        ax.errorbar(np.array(shots)[ok], e[ok] * 1e3, yerr=np.nan_to_num(se[ok]) * 1e3, marker="o", ms=3,
                    capsize=2, lw=1.2, color=COLORS.get(fam), label=fam)
    ax.axhline(CHEM_ACC * 1e3, color="grey", ls=":", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("circuit executions (rejected shots included)")
    ax.set_ylabel(r"$E_\mathrm{SQD}-E_\mathrm{FCI}$ (mHa)")
    ax.set_title(res["system"]["name"], fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    p = figdir / "error_vs_shots.png"
    fig.savefig(p, dpi=200)
    paths.append(p)
    plt.close(fig)

    # 2. ground-state weight captured vs subspace dimension (all eval runs of selected settings)
    sel = {(fam, int(S)): st for fam, d in res["selection"].items() for S, st in d.items()}
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for fam in res["curves"]:
        pts = [(r["dim"], 1 - r["gs_weight"]) for r in rows
               if r["phase"] == EVAL and r["family"] == fam and sel.get((fam, r["shots"])) == r["setting"] and r["dim"] > 0]
        if pts:
            d, w = np.array(pts).T
            ax.scatter(d, np.maximum(w, 1e-12), s=6, alpha=0.5, color=COLORS.get(fam), label=fam)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("subspace dimension")
    ax.set_ylabel("ground-state weight outside subspace")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    p = figdir / "gs_weight_vs_dim.png"
    fig.savefig(p, dpi=200)
    paths.append(p)
    plt.close(fig)

    # 3. PITE acceptance vs shot saving relative to the best LUCJ setting
    eps = res["config"]["primary_target_mha"] * 1e-3
    s2t = per_setting_s2t(rows, shots, eps)
    lucj = [s2t[m["setting"]] for m in metas if m["family"] == "LUCJ"]
    best_lucj = min(lucj) if lucj else math.inf
    pts = [(m["accept"], best_lucj / s2t[m["setting"]], m["family"]) for m in metas
           if m["family"].startswith("PITE") and math.isfinite(s2t[m["setting"]])]
    if pts:
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        for fam in sorted({p_[2] for p_ in pts}):
            a = np.array([(p_[0], p_[1]) for p_ in pts if p_[2] == fam])
            ax.scatter(a[:, 0], a[:, 1], s=12, color=COLORS.get(fam), label=fam)
        ax.axhline(1.0, color="grey", lw=0.8)
        ax.set_xlabel("PITE success probability")
        ax.set_ylabel(f"shots(LUCJ) / shots(setting) at {eps * 1e3:.1f} mHa")
        ax.set_yscale("log")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        p = figdir / "pite_accept_vs_gain.png"
        fig.savefig(p, dpi=200)
        paths.append(p)
        plt.close(fig)
    return paths


def _fmt(x: float) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "not reached"
    return f"{x:.3g}"


def write_report(outdir: str | Path) -> str:
    outdir = Path(outdir)
    res, rows, metas = _load(outdir)
    s = res["system"]
    shots = res["config"]["shots"]
    L = [f"# SQD sampler benchmark: {s['name']}", "",
         f"{2 * s['norb']} qubits, nelec={tuple(s['nelec'])}, FCI dimension {s['dim']}.",
         f"E_HF={s['hf_energy']:.6f}, E_CCSD={s['ccsd_energy']}, E_FCI={s['fci_energy']:.6f} Ha.", "",
         "## Shots to reach target error (evaluation seeds, selected settings)", "",
         "| family | " + " | ".join(f"{t} mHa" for t in res["config"]["targets_mha"]) + " |",
         "| --- |" + " --- |" * len(res["config"]["targets_mha"])]
    for fam, d in res["shots_to_target"].items():
        L.append(f"| {fam} | " + " | ".join(_fmt(d[str(t)]) for t in res["config"]["targets_mha"]) + " |")
    L += ["", "## Mean error (mHa) vs circuit executions", "",
          "| family | " + " | ".join(str(S) for S in shots) + " |", "| --- |" + " --- |" * len(shots)]
    for fam, c in res["curves"].items():
        L.append(f"| {fam} | " + " | ".join(_fmt(c[str(S)]["error_mean"] * 1e3) for S in shots) + " |")
    L += ["", "## Selected settings", ""]
    for fam, d in res["selection"].items():
        L.append(f"- **{fam}**: " + "; ".join(f"S={S}: `{st}`" for S, st in d.items()))
    k = res.get("kill_test")
    if k:
        L += ["", "## Kill test (pre-registered)", "",
              f"shots({k['baseline']}) / shots({k['candidate']}) at {k['target_mha']} mHa = {_fmt(k['ratio'])} "
              f"(threshold {k['threshold']}): **{'PASS' if k['passed'] else 'FAIL'}**"]
    L += ["", "## Sampler properties", "", "| family | setting | accept | GS overlap | <H> |", "| --- | --- | --- | --- | --- |"]
    for m in metas:
        L.append(f"| {m['family']} | `{m['setting']}` | {m['accept']:.4f} | {m['gs_overlap']:.4f} | {m['energy']:.6f} |")
    text = "\n".join(L) + "\n"
    (outdir / "REPORT.md").write_text(text)
    return text
