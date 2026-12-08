"""Command-line interface: ``pitesqd {system,bench,summary,report,all} CONFIG``."""

from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
import sys
import time
from importlib.metadata import version

from .benchmark import resummarize, run_benchmark
from .config import load_config
from .report import make_figures, write_report
from .systems import load_or_build


def provenance() -> dict:
    def git(*a):
        try:
            return subprocess.check_output(["git", *a], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None

    pkgs = {}
    for p in ("pitesqd", "ffsim", "pyscf", "qiskit", "qiskit-addon-sqd", "numpy", "scipy"):
        try:
            pkgs[p] = version(p)
        except Exception:
            pkgs[p] = None
    return dict(git_commit=git("rev-parse", "HEAD"), git_dirty=bool(git("status", "--porcelain")),
                python=sys.version.split()[0], platform=platform.platform(), packages=pkgs,
                time=time.strftime("%Y-%m-%dT%H:%M:%S%z"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pitesqd")
    ap.add_argument("command", choices=["system", "bench", "summary", "report", "all"])
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. bench.eval_seeds=3")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(a.config, a.set)
    out = cfg.outdir
    out.mkdir(parents=True, exist_ok=True)
    if a.command in ("system", "bench", "summary", "all"):
        system = load_or_build(cfg.system, cfg.cache_dir)
        print(f"{system.name}: {system.nqubits} qubits, dim {system.dim}, E_HF={system.hf_energy:.6f}, "
              f"E_CCSD={system.ccsd_energy}, E_FCI={system.fci_energy:.6f}")
    if a.command in ("bench", "all"):
        (out / "provenance.json").write_text(json.dumps(provenance(), indent=1))
        res = run_benchmark(system, cfg.bench, out, workers=a.workers)
        if res.get("kill_test"):
            print("kill test:", json.dumps(res["kill_test"]))
    if a.command == "summary":  # recompute benchmark.json from runs.csv with the current analysis code
        res = resummarize(system, cfg.bench, out)
        if res.get("kill_test"):
            print("kill test:", json.dumps(res["kill_test"]))
    if a.command in ("report", "bench", "summary", "all"):
        make_figures(out)
        print(write_report(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
