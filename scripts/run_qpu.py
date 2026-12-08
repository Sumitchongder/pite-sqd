#!/usr/bin/env python
"""Run the hardware (or noisy-simulator) experiment in one job.

Examples
--------
  python scripts/run_qpu.py --mode ideal                      # noiseless Aer, same circuits
  python scripts/run_qpu.py --mode simulate                   # Aer + FakeFez noise model
  python scripts/run_qpu.py --mode qpu --backend ibm_fez --shots 10000 --max-seconds 300
  python scripts/run_qpu.py --mode qpu --resume results/qpu/<dir>   # fetch a submitted job
  python scripts/run_qpu.py --reanalyse results/qpu/<dir>            # re-analyse stored counts only
  python scripts/run_qpu.py --params results/hubbard6_u4/hw_params.json ...   # pre-registered sampler settings
"""

from __future__ import annotations

import argparse
import json
import logging

from pitesqd.hardware import HWConfig, run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ideal", "simulate", "qpu"], default="simulate")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--system-config", default=None)
    ap.add_argument("--shots", type=int, default=None)
    ap.add_argument("--max-seconds", type=int, default=None)
    ap.add_argument("--randomizations", type=int, default=None)
    ap.add_argument("--params", default=None, help="JSON with lucj/skqd/pite settings (from select_hw_params.py)")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--reanalyse", default=None, help="analyse stored counts in results/qpu/<dir> again (no QPU, no IBM login)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.reanalyse:
        from pitesqd.hardware import reanalyse

        out = reanalyse(a.reanalyse)
        print((out / "REPORT_QPU.md").read_text())
        return
    cfg = HWConfig(mode=a.mode, backend=a.backend)
    if a.params:
        p = json.load(open(a.params))
        for k in ("lucj", "skqd", "pite"):
            if k in p:
                getattr(cfg, k).update(p[k])
    if a.system_config:
        cfg.system_config = a.system_config
    if a.shots:
        cfg.shots = a.shots
    if a.max_seconds:
        cfg.max_execution_time = a.max_seconds
    if a.randomizations:
        cfg.twirl_randomizations = a.randomizations
    out = run(cfg, resume=a.resume)
    print(f"results in {out}")
    print((out / "REPORT_QPU.md").read_text())


if __name__ == "__main__":
    main()
