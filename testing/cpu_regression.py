#!/usr/bin/env python3
"""Regression + benchmark harness for the CPU backend.

    python testing/cpu_regression.py golden   # (re)write reference fields from the current code
    python testing/cpu_regression.py check    # compare against golden, then benchmark

Golden data must only be written from a trusted baseline (unoptimised main).
"""

import argparse
import importlib.util
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = Path(__file__).with_name("cpu_golden.npz")
FIELDS = ("temp", "u", "v", "rho")

# Short runs only: LBM convection is chaotic over long times, so tight
# comparisons are only meaningful before trajectories can diverge.
CASES = {
    "walled": dict(NX=32, NY=32, NSIM=2, Ra=1e5, wallprop="WALLED"),
    "periodic_body": dict(NX=32, NY=24, NSIM=2, Ra=1e4, wallprop="PERIODIC", ff_body=1e-6),
    "accel": dict(NX=24, NY=24, NSIM=2, Ra=1e5, accelerationcontrol=True),
    "float": dict(NX=32, NY=32, NSIM=1, Ra=1e5, usedtype="float"),
}
NSTEPS = 2000
RTOL = {"double": 1e-9, "float": 2e-3}  # float-vs-double differs by ~4e-4 here

BENCH = [(64, 1), (256, 1), (64, 8)]  # (N, NSIM)
BENCH_STEPS = {64: 4000, 256: 400}


def load_lbm():
    spec = importlib.util.spec_from_file_location(
        "lbm_wrapper", str(ROOT / "controlRB" / "LBMd2q9ctypes.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.lbmd2q9


def run_case(lbmd2q9, name, kw):
    lbm = lbmd2q9(mode="cpu", verbose=False, name="reg%s%d" % (name, os.getpid()), **kw)
    try:
        if kw.get("accelerationcontrol"):
            lbm.allsteps(nsteps=NSTEPS, eps=0.1, omega=0.05)
        else:
            lbm.allsteps(nsteps=NSTEPS)
        return {f: np.array(getattr(lbm, f)) for f in FIELDS}
    finally:
        lbm.close()


def bench(lbmd2q9):
    print("\n%-12s %10s" % ("N x NSIM", "MLUPS"))
    for n, nsim in BENCH:
        steps = BENCH_STEPS[n]
        lbm = lbmd2q9(mode="cpu", NX=n, NY=n, NSIM=nsim, Ra=1e5, verbose=False,
                      name="bench%d%d%d" % (n, nsim, os.getpid()))
        try:
            lbm.allsteps(nsteps=steps // 10)  # warm up
            best = min(lbm.allsteps(nsteps=steps) for _ in range(3))
        finally:
            lbm.close()
        print("%-12s %10.2f" % ("%dx%d x%d" % (n, n, nsim), n * n * nsim * steps / best / 1e6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["golden", "check"])
    ap.add_argument("--no-bench", action="store_true")
    mode = ap.parse_args()
    lbmd2q9 = load_lbm()

    results = {n: run_case(lbmd2q9, n, kw) for n, kw in CASES.items()}
    if mode.mode == "golden":
        np.savez_compressed(GOLDEN, **{"%s/%s" % (n, f): a for n, r in results.items() for f, a in r.items()})
        print("wrote", GOLDEN)
        return 0

    golden = np.load(GOLDEN)
    ok = True
    for n, r in results.items():
        rtol = RTOL[CASES[n].get("usedtype", "double")]
        for f, a in r.items():
            ref = golden["%s/%s" % (n, f)]
            err = np.max(np.abs(a - ref)) / np.max(np.abs(ref))  # scale-normalised: u,v cross zero
            good = bool(np.all(np.isfinite(a))) and err <= rtol
            ok &= good
            print("%-14s %-5s max err/scale %.2e %s" % (n, f, err, "ok" if good else "FAIL"))
    if not mode.no_bench:
        bench(lbmd2q9)
    print("\nREGRESSION", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
