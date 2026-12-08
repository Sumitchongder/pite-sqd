"""Figures, LaTeX tables and a numbers file for the manuscript, generated only from the benchmark outputs.

Usage (from the repository root, with the results tree of the HPC runs):
    python paper/analysis/make_assets.py RESULTS_DIR [LOG_DIR]
Writes paper/figures/*.pdf, paper/tables/*.tex and paper/numbers.json. No SQD is rerun.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from pitesqd import plotstyle

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
LOGS = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT.parent / "logs"
PAPER = Path(__file__).resolve().parents[1]
FIG, TAB = PAPER / "figures", PAPER / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plotstyle.apply(plt)

MAIN = ["hubbard10_u4", "hubbard10_u8", "n2_eq_24q", "n2_str_24q", "h2o_eq_24q", "h2o_str_24q", "hubbard14_u4", "n2_eq_32q"]
SCAN = [("n2_eq_24q", 1.10), ("n2_r130_24q", 1.30), ("n2_r150_24q", 1.50), ("n2_r170_24q", 1.70), ("n2_str_24q", 2.00), ("n2_r240_24q", 2.40)]
LABEL = {"hubbard10_u4": r"Hubbard $L{=}10$, $U{=}4$", "hubbard10_u8": r"Hubbard $L{=}10$, $U{=}8$", "hubbard14_u4": r"Hubbard $L{=}14$, $U{=}4$",
         "n2_eq_24q": r"N$_2$ 1.10 \AA", "n2_str_24q": r"N$_2$ 2.00 \AA", "h2o_eq_24q": r"H$_2$O eq.", "h2o_str_24q": r"H$_2$O str.",
         "n2_eq_32q": r"N$_2$ 1.10 \AA\ (16o)", "n2_r130_24q": r"N$_2$ 1.30 \AA", "n2_r150_24q": r"N$_2$ 1.50 \AA",
         "n2_r170_24q": r"N$_2$ 1.70 \AA", "n2_r240_24q": r"N$_2$ 2.40 \AA"}
PLAIN = {k: v.replace(r"\AA", "Å").replace("$", "").replace("{=}", "=").replace("_2", "₂").replace("\\ ", " ") for k, v in LABEL.items()}
QUBITS = {"hubbard10_u4": 20, "hubbard10_u8": 20, "hubbard14_u4": 28, "n2_eq_32q": 32}
NUM: dict = {}


def load(name):
    d = ROOT / name
    return json.loads((d / "benchmark.json").read_text()), json.loads((d / "bootstrap.json").read_text()) if (d / "bootstrap.json").exists() else None


def e(x, digits=2):
    """LaTeX number: 1.6e4 -> 1.6\\times10^{4}; inf -> n.r."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    if math.isinf(x):
        return "n.r."
    if x == 0:
        return "0"
    p = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** p
    m = round(m, digits - 1)
    if m >= 10:
        m, p = m / 10, p + 1
    if -1 <= p <= 2:
        return f"{x:.{max(0, digits - 1 - p)}f}" if p < digits - 1 else f"{x:.0f}"
    return f"{m:.{digits - 1}f}\\times10^{{{p}}}"


def fnum(x):
    """Plain decimal with thin-space thousands separator for tables."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    if x == 0:
        return "0"
    if abs(x) < 1e-3:
        return "$<10^{-3}$"
    if abs(x) >= 1000:
        return f"{x:,.0f}".replace(",", "{,}")
    return f"{x:.3g}"


def r3(x):
    return "--" if x is None or (isinstance(x, float) and (math.isnan(x))) else ("n.r." if math.isinf(x) else f"{x:.3g}")


# ---------------------------------------------------------------------------
# Table 1: systems
# ---------------------------------------------------------------------------
rows = []
for n in MAIN + [s for s, _ in SCAN if s not in MAIN]:
    b, _ = load(n)
    s = b["system"]
    f = s["fci_energy"]
    cc = (s["ccsd_energy"] - f) * 1e3 if s["ccsd_energy"] is not None else None
    q = 2 * s["norb"]
    rows.append(dict(name=n, qubits=q, dim=s["dim"], hf=1e3 * (s["hf_energy"] - f), mp2=1e3 * (s["mp2_energy"] - f) if s["mp2_energy"] is not None else None,
                     ccsd=cc, conv=s["ccsd_converged"]))
NUM["systems"] = rows
with (TAB / "systems.tex").open("w") as fh:
    fh.write("\\begin{tabular}{lrrrrc}\n\\toprule\nSystem & Qubits & FCI dim. & $E_\\mathrm{HF}-E_0$ & $E_\\mathrm{CCSD}-E_0$ & CCSD conv. \\\\\n"
             " & & & (mHa) & (mHa) & \\\\\n\\midrule\n")
    for r in rows:
        cc = "--" if r["ccsd"] is None else f"{r['ccsd']:.1f}"
        dim = f"{r['dim']:,}".replace(",", "{,}")
        conv = "yes" if r["conv"] else "no$^a$"
        fh.write(f"{LABEL[r['name']]} & {r['qubits']} & {dim} & {r['hf']:.1f} & {cc} & {conv} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------------------
# Table 2: main equal-shot results
# ---------------------------------------------------------------------------
main_rows = []
for n in MAIN:
    b, bt = load(n)
    s2t = b["shots_to_target"]
    t = "1.6"
    k = bt.get("kill_ratio", {}) if bt else {}
    sp = bt.get("skqd_over_pite", {}) if bt else {}
    row = dict(name=n, **{fam: s2t.get(fam, {}).get(t, math.nan) for fam in ("LUCJ", "SKQD", "PITE", "ITE-ideal", "Ground")},
               ratio=b["kill_test"]["ratio"], lo=k.get("lo"), hi=k.get("hi"), p_pass=k.get("p_pass"), sp_lo=sp.get("lo"), sp_hi=sp.get("hi"),
               passed=b["kill_test"]["passed"])
    main_rows.append(row)
NUM["main"] = main_rows


def ratio_cell(r):
    if math.isnan(r["ratio"]):
        return "not decidable"
    if r["ratio"] == 0 and math.isinf(r["PITE"]):
        return "PITE n.r."
    return f"{r['ratio']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]"


with (TAB / "main.tex").open("w") as fh:
    fh.write("\\begin{tabular}{lrrrrrcc}\n\\toprule\n & \\multicolumn{5}{c}{Executions to 1.6 mHa} & LUCJ/PITE & SKQD/PITE \\\\\n"
             "\\cmidrule(lr){2-6}\nSystem & LUCJ & SKQD & PITE & ITE-ideal & Ground & [95\\% CI] & 95\\% CI \\\\\n\\midrule\n")
    for r in main_rows:
        spc = "--" if r["sp_lo"] is None or (isinstance(r["sp_lo"], float) and math.isnan(r["sp_lo"])) or math.isinf(r["PITE"]) else f"[{r['sp_lo']:.2f}, {r['sp_hi']:.2f}]"
        fh.write(f"{LABEL[r['name']]} & ${e(r['LUCJ'])}$ & ${e(r['SKQD'])}$ & ${e(r['PITE'])}$ & ${e(r['ITE-ideal'])}$ & ${e(r['Ground'])}$ & "
                 f"{ratio_cell(r)} & {spc} \\\\\n".replace("$n.r.$", "n.r.").replace("$--$", "--"))
    fh.write("\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------------------
# N2 scan: table + correlations
# ---------------------------------------------------------------------------
lv = json.loads((ROOT / "lucj_variants.json").read_text()) if (ROOT / "lucj_variants.json").exists() else {}
scan_rows = []
for n, R in SCAN:
    b, bt = load(n)
    s = b["system"]
    shots = [int(x) for x in b["config"]["shots"]]
    metas = {(m["family"], m["setting"]): m for m in json.loads((ROOT / n / "samplers.json").read_text())}
    s2t = b["shots_to_target"]
    S = next((x for x in shots if x >= s2t["LUCJ"]["1.6"]), shots[-1])
    lucj_sel = b["selection"]["LUCJ"][str(S)]
    v = lv.get(n, {}).get("optimize=False", {})
    scan_rows.append(dict(name=n, R=R, LUCJ=s2t["LUCJ"]["1.6"], SKQD=s2t["SKQD"]["1.6"], PITE=s2t["PITE"]["1.6"], Ground=s2t["Ground"]["1.6"],
                          ratio=b["kill_test"]["ratio"], lo=bt["kill_ratio"]["lo"], hi=bt["kill_ratio"]["hi"], p_pass=bt["kill_ratio"]["p_pass"],
                          sp_lo=bt["skqd_over_pite"]["lo"], sp_hi=bt["skqd_over_pite"]["hi"],
                          ccsd_err=abs(s["ccsd_energy"] - s["fci_energy"]) * 1e3 if s["ccsd_energy"] is not None else None,
                          ccsd_conv=s["ccsd_converged"], lucj_overlap=metas[("LUCJ", lucj_sel)]["gs_overlap"], lucj_setting=lucj_sel,
                          lucj_plain_err_1e6=v.get("lucj_err_max_budget_mha")))
NUM["scan"] = scan_rows
Rs = [r["R"] for r in scan_rows]
rat = [r["ratio"] for r in scan_rows]
cc_ok = [(r["ccsd_err"], r["ratio"]) for r in scan_rows if r["ccsd_err"] is not None]
NUM["scan_stats"] = dict(
    rho_R_ratio=float(spearmanr(Rs, rat).statistic),
    rho_ccsd_ratio=float(spearmanr(*zip(*cc_ok)).statistic), n_ccsd=len(cc_ok),
    rho_overlap_ratio=float(spearmanr([r["lucj_overlap"] for r in scan_rows], rat).statistic),
    pite_monotone=bool(all(a <= b for a, b in zip([r["PITE"] for r in scan_rows][1:], [r["PITE"] for r in scan_rows][2:]))),
)
with (TAB / "scan.tex").open("w") as fh:
    fh.write("\\begin{tabular}{crrrrcc}\n\\toprule\n$R$ (\\AA) & LUCJ & SKQD & PITE & $|E_\\mathrm{CCSD}-E_0|$ & LUCJ/PITE [95\\% CI] & SKQD/PITE 95\\% CI \\\\\n"
             "\\midrule\n")
    for r in scan_rows:
        cc = "--$^a$" if r["ccsd_err"] is None else f"{r['ccsd_err']:.1f}"
        fh.write(f"{r['R']:.2f} & ${e(r['LUCJ'])}$ & ${e(r['SKQD'])}$ & ${e(r['PITE'])}$ & {cc} & {r['ratio']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}] & "
                 f"[{r['sp_lo']:.2f}, {r['sp_hi']:.2f}] \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

# LUCJ variant table (molecules)
with (TAB / "lucj_variants.tex").open("w") as fh:
    fh.write("\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{LUCJ/PITE at 1.6 mHa} & \\multicolumn{2}{c}{LUCJ error at the largest budget (mHa)} \\\\\n"
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nSystem & all variants & uncompressed only & all variants & uncompressed only \\\\\n\\midrule\n")
    for n in ["n2_eq_24q", "n2_r130_24q", "n2_r150_24q", "n2_r170_24q", "n2_str_24q", "n2_r240_24q", "h2o_eq_24q", "h2o_str_24q", "hubbard10_u4", "hubbard10_u8"]:
        a, p = lv[n]["all"], lv[n].get("optimize=False", {})
        pr = "PITE only$^b$" if math.isinf(float(p.get("lucj", math.nan))) else f"{float(p['ratio']):.2f} [{float(p['lo']):.2f}, {float(p['hi']):.2f}]"
        fh.write(f"{LABEL[n]} & {float(a['ratio']):.2f} [{float(a['lo']):.2f}, {float(a['hi']):.2f}] & {pr} & "
                 f"{fnum(float(a['lucj_err_max_budget_mha']))} & {fnum(float(p['lucj_err_max_budget_mha']))} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
NUM["lucj_variants"] = lv

# ---------------------------------------------------------------------------
# Figure 1: error vs executions
# ---------------------------------------------------------------------------
FAMS = ["LUCJ", "SKQD", "PITE", "ITE-ideal", "Ground"]
fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), sharey=False)
for ax, n in zip(axes.flat, ["n2_eq_24q", "n2_str_24q", "h2o_eq_24q", "hubbard10_u4"]):
    b, _ = load(n)
    shots = [int(x) for x in b["config"]["shots"]]
    for fam in FAMS:
        if fam not in b["curves"]:
            continue
        y = np.array([b["curves"][fam][str(S)]["error_mean"] * 1e3 for S in shots])
        se = np.array([b["curves"][fam][str(S)]["error_sem"] * 1e3 for S in shots])
        ok = y > 1e-3  # exact (full-space) points are not drawn on the log axis
        se = np.nan_to_num(se)
        lo = np.minimum(se, 0.9 * y)
        ax.errorbar(np.array(shots)[ok], y[ok], yerr=[lo[ok], se[ok]], color=plotstyle.COLOR[fam], marker=plotstyle.MARKER[fam],
                    label=fam, capsize=0, elinewidth=0.8)
    ax.axhline(1.6, color="#777777", linestyle="--", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(PLAIN[n])
    ax.set_xlabel("circuit executions")
    ax.set_ylabel("SQD error (mHa)")
axes[0, 0].legend(ncol=2, loc="lower left")
fig.tight_layout()
fig.savefig(FIG / "error_vs_shots.pdf")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 2: N2 scan
# ---------------------------------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.8))
for fam in ["LUCJ", "SKQD", "PITE", "Ground"]:
    a1.plot(Rs, [r[fam] for r in scan_rows], color=plotstyle.COLOR[fam], marker=plotstyle.MARKER[fam], label=fam)
a1.set_yscale("log")
a1.set_xlabel("N–N distance (Å)")
a1.set_ylabel("executions to 1.6 mHa")
a1.legend(ncol=2)
a2.errorbar(Rs, rat, yerr=[np.array(rat) - [r["lo"] for r in scan_rows], np.array([r["hi"] for r in scan_rows]) - rat], color=plotstyle.COLOR["PITE"],
            marker="s", capsize=2, label="LUCJ / PITE")
a2.errorbar(Rs, [r["SKQD"] / r["PITE"] for r in scan_rows], color=plotstyle.COLOR["SKQD"], marker="^", label="SKQD / PITE")
a2.axhline(1.5, color="#777777", linestyle="--", linewidth=0.8)
a2.axhline(1.0, color="#bbbbbb", linestyle=":", linewidth=0.8)
a2.set_yscale("log")
a2.set_xlabel("N–N distance (Å)")
a2.set_ylabel("shot ratio at 1.6 mHa")
a2.legend()
fig.tight_layout()
fig.savefig(FIG / "n2_scan.pdf")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 3: mechanism
# ---------------------------------------------------------------------------
mech = defaultdict(dict)
with (ROOT / "mechanism_all.csv").open() as fh:
    for r in csv.DictReader(fh):
        mech[r["system"]][(r["family"], int(r["shots"]))] = r
states = {}
pat = re.compile(r"^(\S+)\s+(\S+)\s+S=(\d+)\s+accept=([\d.]+) overlap=([\d.]+) PR\(strings\)=([\d.]+) eff\(strings\)=([\d.]+) of (\d+) "
                 r"PR\(configs\)=([\d.]+) tail=([\d.e-]+) E\[strings\]=(\d+)")
for logf in sorted(LOGS.glob("analysis_*.log")) + sorted(LOGS.glob("final2_*.log")):
    for line in logf.read_text().splitlines():
        m = pat.match(line.strip())
        if m:
            states[(m.group(1), m.group(2))] = dict(accept=float(m.group(4)), overlap=float(m.group(5)), tail=float(m.group(10)), expected=float(m.group(11)),
                                                     n_total=int(m.group(8)))
NUM["states"] = {f"{k[0]}|{k[1]}": v for k, v in states.items()}
fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.0))
n = "n2_str_24q"
b, _ = load(n)
shots = [int(x) for x in b["config"]["shots"]]
for fam in FAMS:
    pts = [(S, float(mech[n][(fam, S)]["n_strings"])) for S in shots if (fam, S) in mech[n]]
    ax[0, 0].plot(*zip(*pts), color=plotstyle.COLOR[fam], marker=plotstyle.MARKER[fam], label=fam)
    pts = [(S, float(mech[n][(fam, S)]["missing_weight"])) for S in shots if (fam, S) in mech[n] and float(mech[n][(fam, S)]["missing_weight"]) > 0]
    ax[0, 1].plot(*zip(*pts), color=plotstyle.COLOR[fam], marker=plotstyle.MARKER[fam], label=fam)
ax[0, 0].set(xscale="log", yscale="log", xlabel="circuit executions", ylabel="distinct sampled strings", title="(a) " + PLAIN[n])
ax[0, 0].axhline(792, color="#bbbbbb", linestyle=":", linewidth=0.8)
ax[0, 1].set(xscale="log", yscale="log", xlabel="circuit executions", ylabel="ground-state weight outside subspace", title="(b) " + PLAIN[n])
ax[0, 0].legend(ncol=2, loc="lower right")
xs, ys = [], []
for (sysn, fam), st in states.items():
    r = mech.get(sysn, {}).get((fam, 10000))
    if r is None or fam not in plotstyle.COLOR:
        continue
    xs.append(st["expected"])
    ys.append(float(r["n_strings"]))
    ax[1, 0].scatter(st["expected"], float(r["n_strings"]), s=12, color=plotstyle.COLOR[fam], marker=plotstyle.MARKER[fam])
lim = [10, 1000]
ax[1, 0].plot(lim, lim, color="#999999", linewidth=0.8)
ax[1, 0].set(xscale="log", yscale="log", xlabel="expected distinct strings (from the state)", ylabel="measured distinct strings",
             title="(c) all systems, $10^4$ executions")
NUM["mechanism_fit"] = dict(n=len(xs), median_rel_dev=float(np.median(np.abs(np.array(ys) / np.array(xs) - 1))) if xs else None,
                            rho=float(spearmanr(xs, ys).statistic) if xs else None)
# (d) LUCJ variants: overlap vs SQD error at 1e5 across the N2 scan
for sysn, _R in SCAN:
    metas = {(m["family"], m["setting"]): m for m in json.loads((ROOT / sysn / "samplers.json").read_text())}
    err = defaultdict(list)
    with (ROOT / sysn / "runs.csv").open() as fh:
        for r in csv.DictReader(fh):
            if r["family"] == "LUCJ" and r["phase"] == "eval" and int(r["shots"]) == 100000:
                err[r["setting"]].append(float(r["error"]))
    for st, v in err.items():
        opt = "optimize=True" in st
        ax[1, 1].scatter(max(metas[("LUCJ", st)]["gs_overlap"], 1e-5), 1e3 * np.mean(v), s=14, marker="o" if opt else "s",
                         facecolors=plotstyle.COLOR["LUCJ"] if opt else "none", edgecolors=plotstyle.COLOR["LUCJ"])
ax[1, 1].scatter([], [], marker="o", color=plotstyle.COLOR["LUCJ"], label="compressed fit")
ax[1, 1].scatter([], [], marker="s", facecolors="none", edgecolors=plotstyle.COLOR["LUCJ"], label="uncompressed")
ax[1, 1].axhline(1.6, color="#777777", linestyle="--", linewidth=0.8)
ax[1, 1].set(xscale="log", yscale="log", xlabel="LUCJ ground-state overlap", ylabel="SQD error at $10^5$ executions (mHa)", title="(d) LUCJ variants, N₂ scan")
ax[1, 1].legend()
fig.tight_layout()
fig.savefig(FIG / "mechanism.pdf")
plt.close(fig)

# ---------------------------------------------------------------------------
# Gate costs: table + figure (cost-aware selection)
# ---------------------------------------------------------------------------
gc_rows = []
for n in ["hubbard10_u4", "hubbard10_u8", "n2_eq_24q", "n2_r130_24q", "n2_r150_24q", "n2_r170_24q", "n2_str_24q", "n2_r240_24q", "h2o_eq_24q", "h2o_str_24q",
          "hubbard14_u4"]:
    g = json.loads((ROOT / n / "gate_costs.json").read_text())
    ca, sh = g["cost_aware"], g["families"]
    row = dict(name=n, factors=g["df_factors"], step=g["g_trotter_step"], step_c=g["g_trotter_step_controlled"])
    for fam in ("LUCJ", "SKQD", "PITE"):
        row[f"{fam}_g"] = ca[fam]["1.6"]["gates_per_shot"]
        row[f"{fam}_gs"] = float(ca[fam]["1.6"]["gate_shots"])
        row[f"{fam}_g_shotsel"] = sh[fam]["1.6"]["gates_per_shot"]
        row[f"{fam}_gs_shotsel"] = float(sh[fam]["1.6"]["gate_shots"])
    row["lucj_over_pite"] = row["LUCJ_gs"] / row["PITE_gs"] if math.isfinite(row["PITE_gs"]) else math.nan
    row["skqd_over_pite"] = row["SKQD_gs"] / row["PITE_gs"] if math.isfinite(row["PITE_gs"]) else math.nan
    row["lucj_over_pite_shotsel"] = row["LUCJ_gs_shotsel"] / row["PITE_gs_shotsel"] if math.isfinite(row["PITE_gs_shotsel"]) else math.nan
    gc_rows.append(row)
NUM["gates"] = gc_rows
with (TAB / "gates.tex").open("w") as fh:
    fh.write("\\begin{tabular}{lrrrrrcc}\n\\toprule\n & \\multicolumn{3}{c}{Two-qubit gates per execution} & \\multicolumn{2}{c}{Trotter step} & "
             "\\multicolumn{2}{c}{Gate-weighted ratio} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n"
             "System & LUCJ & SKQD$^\\dagger$ & PITE$^\\dagger$ & plain & ancilla & LUCJ/PITE & SKQD/PITE \\\\\n\\midrule\n")
    for r in gc_rows:
        fh.write(f"{LABEL[r['name']]} & {fnum(r['LUCJ_g'])} & {fnum(r['SKQD_g'])} & {fnum(r['PITE_g'])} & {fnum(r['step'])} & {fnum(r['step_c'])} & "
                 f"{r3(r['lucj_over_pite'])} & {r3(r['skqd_over_pite'])} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
fig, ax = plt.subplots(figsize=(3.4, 2.8))
x = np.arange(len(gc_rows))
for j, fam in enumerate(["LUCJ", "SKQD", "PITE"]):
    y = [r[f"{fam}_gs"] for r in gc_rows]
    ax.scatter(x + (j - 1) * 0.18, y, color=plotstyle.COLOR[fam], marker=plotstyle.MARKER[fam], s=16, label=fam, zorder=3)
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels([PLAIN[r["name"]].replace("Hubbard ", "Hub. ").replace(" Å", "") for r in gc_rows], rotation=60, ha="right", fontsize=6)
ax.set_ylabel("executions × two-qubit gates to 1.6 mHa")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
fig.tight_layout()
fig.savefig(FIG / "gate_cost.pdf")
plt.close(fig)

# ---------------------------------------------------------------------------
# Hardware
# ---------------------------------------------------------------------------
hw = {}
for d in sorted((ROOT / "qpu").iterdir()):
    s = json.loads((d / "summary.json").read_text())
    hw[d.name] = dict(backend=s.get("meta", {}).get("backend"), job=s.get("meta", {}).get("job_id"), usage=s.get("meta", {}).get("usage"),
                      samplers={k: dict(curve=v["strict_curve"], valid=v["valid_fraction"], accept=v["accept_fraction"],
                                        vga=v.get("valid_given_accept"), vgr=v.get("valid_given_reject"), executions=v["executions"])
                                for k, v in s["samplers"].items()},
                      resources=[r for r in s.get("resources", [])])
NUM["hardware"] = hw
qpus = [k for k in hw if k.endswith("_qpu")]
ideal = [k for k in hw if k.endswith("_ideal")][0]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for ax, k in zip(axes, qpus):
    for fam in ["LUCJ", "SKQD", "PITE"]:
        c = hw[k]["samplers"][fam]["curve"]
        pts = [(int(S), 1e3 * v) for S, v in c.items() if v > 0]
        ax.plot(*zip(*pts), color=plotstyle.COLOR[fam], marker=plotstyle.MARKER[fam], label=f"{fam}, device")
        ci = hw[ideal]["samplers"][fam]["curve"]
        pts = [(int(S), 1e3 * v) for S, v in ci.items() if v > 0]
        ax.plot(*zip(*pts), color=plotstyle.COLOR[fam], marker=plotstyle.MARKER[fam], linestyle="--", markerfacecolor="none", alpha=0.8,
                label=f"{fam}, noiseless")
    ax.set(xscale="log", yscale="log", xlabel="executions (subsampled)", title=hw[k]["backend"])
axes[0].set_ylabel("strict-SQD error (mHa)")
axes[1].legend(fontsize=6, ncol=2)
fig.tight_layout()
fig.savefig(FIG / "hardware.pdf")
plt.close(fig)
with (TAB / "hardware.tex").open("w") as fh:
    fh.write("\\begin{tabular}{llccccc}\n\\toprule\nDevice & Sampler & valid $N$ & accepted & \\multicolumn{3}{c}{strict-SQD error (mHa) at} \\\\\n"
             "\\cmidrule(lr){5-7} & & & & 100 & 300 & 1000 \\\\\n\\midrule\n")
    for k in qpus + [ideal]:
        for fam in ["LUCJ", "SKQD", "PITE"]:
            s = hw[k]["samplers"][fam]
            c = s["curve"]
            dev = "noiseless" if k == ideal else hw[k]["backend"].replace("_", "\\_")
            fh.write(f"{dev if fam == 'LUCJ' else ''} & {fam} & {s['valid']:.3f} & {s['accept']:.3f} & "
                     + " & ".join(fnum(1e3 * c[S]) if c.get(S, 0) > 0 else "0" for S in ("100", "300", "1000")) + " \\\\\n")
        fh.write("\\midrule\n" if k != ideal else "")
    fh.write("\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------------------
# Solver check and sensitivity (appendix)
# ---------------------------------------------------------------------------
solver = {}
for f in list((ROOT.parent / "results_solver1").glob("*/solver_check.csv")) + list(ROOT.glob("*/solver_check.csv")):
    with f.open() as fh:
        rr = list(csv.DictReader(fh))
    d = np.array([float(r["diff"]) for r in rr if r["diff"] not in ("", "nan")])
    bad = d > 1e-6
    by = defaultdict(int)
    for r, bb in zip([r for r in rr if r["diff"] not in ("", "nan")], bad):
        if bb:
            by[int(r["shots"])] += 1
    solver[f.parent.name] = dict(n=int(len(d)), wrong=int(bad.sum()), max_mha=float(1e3 * d.max()) if len(d) else 0.0, by_shots=dict(sorted(by.items())))
NUM["solver_check"] = solver
sens = json.loads((ROOT / "s2t_sensitivity.json").read_text())
NUM["sensitivity"] = sens
with (TAB / "sensitivity.tex").open("w") as fh:
    rules = ["loglog 1e-9", "loglog 1e-12", "loglog 1e-6", "loglin", "grid"]
    fh.write("\\begin{tabular}{l" + "c" * len(rules) + "}\n\\toprule\nSystem & " + " & ".join(
        ["log--log, $10^{-9}$", "log--log, $10^{-12}$", "log--log, $10^{-6}$", "linear error", "grid only"]) + " \\\\\n\\midrule\n")
    for n in ["hubbard10_u4", "hubbard10_u8", "n2_eq_24q", "n2_r130_24q", "n2_r150_24q", "n2_r170_24q", "n2_str_24q", "n2_r240_24q", "h2o_eq_24q", "h2o_str_24q"]:
        fh.write(LABEL[n] + " & " + " & ".join(r3(float(sens[n][x]["kill_ratio"])) for x in rules) + " \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
with (TAB / "solver.tex").open("w") as fh:
    fh.write("\\begin{tabular}{lrrr}\n\\toprule\nSystem (first runs) & subspaces & too high & max. excess (mHa) \\\\\n\\midrule\n")
    for k in ["hubbard10_u4", "hubbard10_u8", "n2_eq_24q", "n2_str_24q", "h2o_eq_24q", "h2o_str_24q"]:
        v = solver[k]
        fh.write(f"{LABEL[k]} & {fnum(v['n'])} & {v['wrong']} & {fnum(v['max_mha'])} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

# 32-qubit and 28-qubit extra numbers
b32, bt32 = load("n2_eq_32q")
NUM["n2_32q"] = dict(s2t=b32["shots_to_target"], ci=bt32["families"], err_1e5={f: 1e3 * c["100000"]["error_mean"] for f, c in b32["curves"].items()})
b28, _ = load("hubbard14_u4")
NUM["hubbard14"] = dict(s2t=b28["shots_to_target"], err_1e5={f: 1e3 * c["100000"]["error_mean"] for f, c in b28["curves"].items()})
(PAPER / "numbers.json").write_text(json.dumps(NUM, indent=1, default=str))
print("wrote", sorted(p.name for p in FIG.glob("*.pdf")), sorted(p.name for p in TAB.glob("*.tex")))
print(json.dumps(NUM["scan_stats"]), json.dumps(NUM["mechanism_fit"]))

# subspace fraction of the FCI space at the first grid budget whose mean error is <= 1.6 mHa
cov = {}
for n in MAIN + [s for s, _ in SCAN if s not in MAIN]:
    b, _ = load(n)
    dim = b["system"]["dim"]
    shots = [int(x) for x in b["config"]["shots"]]
    cov[n] = {}
    for fam in ("LUCJ", "SKQD", "PITE", "Ground"):
        hit = [S for S in shots if (fam, S) in mech[n] and float(mech[n][(fam, S)]["error_mha"]) <= 1.6]
        if hit:
            r = mech[n][(fam, hit[0])]
            cov[n][fam] = dict(shots=hit[0], fraction=float(r["dim"]) / dim, n_strings=float(r["n_strings"]))
NUM["coverage_at_target"] = cov
(PAPER / "numbers.json").write_text(json.dumps(NUM, indent=1, default=str))
for n, v in cov.items():
    print(n, {f: f"{x['fraction']:.2f}@{x['shots']}" for f, x in v.items()})
