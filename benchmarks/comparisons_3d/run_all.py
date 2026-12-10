"""Entry point.

    python benchmarks/comparisons_3d/run_all.py --out results_3d.json
    python benchmarks/comparisons_3d/run_all.py --only max_axis0,"sum(axis=1)" --sizes 16x256x256 --threads 2

Every backend is checked against NumPy on small non-cubic arrays before timing, and the
check result is stored next to the times so wrong results are never reported as speed-ups.
"""
from __future__ import annotations
import argparse
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from comparisons_3d.backend import get_all_backends_3d
from comparisons_3d.registry import discover_ops_3d
from comparisons_3d.runner import (run_benchmarks_3d, check_correctness_3d, format_time,
                                   MATRIX_3D_SIZES)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_3d.json", help="JSON results file")
    ap.add_argument("--html", default=None, help="optional HTML report path")
    ap.add_argument("--sizes", default=None, help="comma list of BxRxC, e.g. 16x256x256,32x512x512")
    ap.add_argument("--only", default=None, help="comma list of op tags or labels, e.g. max_axis0,matmul")
    ap.add_argument("--threads", type=int, default=None, help="limit rmath/Rayon threads")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.threads:
        os.environ["RMATH_THREADS"] = str(args.threads)
        os.environ["RAYON_NUM_THREADS"] = str(args.threads)
    sizes = MATRIX_3D_SIZES
    if args.sizes:
        sizes = [tuple(int(v) for v in s.split("x")) for s in args.sizes.split(",")]

    print("=" * 70)
    print("rmath 3D Benchmark Suite")
    print("=" * 70)
    print("Sizes:", ", ".join("x".join(map(str, s)) for s in sizes))

    backends = get_all_backends_3d()
    ops = discover_ops_3d(backends)
    if args.only:
        keep = set(args.only.split(","))
        ops = [o for o in ops if o.tag in keep or o.label in keep]
        if not ops:
            sys.exit("--only matched no operations")

    print("\nChecking correctness against NumPy (small non-cubic arrays)...")
    correctness = check_correctness_3d(backends, ops)
    bad = [(t, b) for t, d in correctness.items() for b, v in d.items() if v == "FAIL"]
    for t, b in bad:
        print(f"  FAIL  {t:16s} {b}")
    print(f"  {sum(v == 'PASS' for d in correctness.values() for v in d.values())} pass, {len(bad)} fail")

    print(f"\nRunning benchmarks ({len(ops)} ops x {len(sizes)} sizes)...")
    t0 = time.perf_counter()
    results = run_benchmarks_3d(backends, ops, sizes=sizes)
    elapsed = time.perf_counter() - t0
    print(f"\nCompleted in {elapsed:.1f}s")

    import numpy as np
    cpu = os.cpu_count() or 1
    machine = {"python": platform.python_version(), "platform": platform.platform(),
               "cpus": cpu, "numpy": np.__version__, "seconds": round(elapsed, 1),
               "rmath_threads": args.threads or cpu}
    try:
        import torch
        machine["torch"] = torch.__version__
    except Exception:
        pass
    try:
        import rmath
        machine["rmath"] = getattr(rmath, "__version__", "?")
    except Exception:
        pass
    doc = {"machine": machine,
           "ops": {o.tag: {"label": o.label, "category": o.category} for o in ops},
           "times_s": results, "correctness": correctness}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    print(f"JSON results: {args.out}")

    if args.html:
        from comparisons_3d.html_report import generate_html_3d
        generate_html_3d(results, args.html)
        print(f"HTML report: {args.html}")
    if bad:
        print("\nWARNING: some results are wrong and are marked FAIL in the JSON; do not publish their timings.")


if __name__ == "__main__":
    main()
