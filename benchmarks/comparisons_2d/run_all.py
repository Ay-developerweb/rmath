"""Entry point.

    python benchmarks/comparisons_2d/run_all.py --out results_2d.json
    python benchmarks/comparisons_2d/run_all.py --only matmul,inv --sizes 1000,2000 --threads 2

Writes a JSON file (machine info, times in seconds per op/size/backend, correctness)
that make_report_2d.py turns into docs/benchmarks-2d.md. --html also writes the HTML report.
"""
from __future__ import annotations
import argparse
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from comparisons_2d.backend import get_all_backends_2d
from comparisons_2d.registry import discover_ops_2d
from comparisons_2d.runner import run_benchmarks_2d, check_correctness_2d, format_time, MATRIX_SIZES
from comparisons_2d.html_report import generate_html_2d


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_2d.json", help="JSON results file")
    ap.add_argument("--html", default=None, help="optional HTML report path")
    ap.add_argument("--sizes", default=None, help="comma list of N for NxN, e.g. 1000,2000")
    ap.add_argument("--only", default=None, help="comma list of op tags, e.g. matmul,inv")
    ap.add_argument("--threads", type=int, default=None, help="limit rmath/Rayon threads")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.threads:
        os.environ["RMATH_THREADS"] = str(args.threads)
        os.environ["RAYON_NUM_THREADS"] = str(args.threads)
    sizes = MATRIX_SIZES
    if args.sizes:
        sizes = [(int(x), int(x)) for x in args.sizes.split(",")]
    print("=" * 70)
    print("rmath 2D Benchmark Suite")
    print("=" * 70)
    print(f"Sizes: {', '.join(f'{r}x{c}' for r,c in sizes)}")
    print()

    print("Initializing backends...")
    backends = get_all_backends_2d()
    for b in backends:
        print(f"  {b.name}")

    # Thread counts — print for fairness audit
    import os
    cpu = os.cpu_count() or 1
    print(f"\nThreads (CPU={cpu}):")
    try:
        import torch
        print(f"  PyTorch: {torch.get_num_threads()}")
    except Exception:
        print("  PyTorch: N/A")
    try:
        import threadpoolctl
        for lib in threadpoolctl.threadpool_info():
            ua = lib.get("user_api", "?")
            nt = lib.get("num_threads", "?")
            fp = os.path.basename(lib.get("filepath", ""))
            print(f"  NumPy/{ua} ({fp}): {nt}")
    except Exception:
        print("  NumPy BLAS: N/A (threadpoolctl not installed)")
    print(f"  rmath (rayon default): {cpu}")

    print("\nProbing operations...")
    ops = discover_ops_2d(backends)
    if args.only:
        keep = set(args.only.split(","))
        ops = [o for o in ops if o.tag in keep]
    print(f"  Found {len(ops)} operations")
    for op in ops:
        impls = list(op.impls.keys())
        print(f"    {op.label:24s} [{op.category:15s}] -> {impls}")

    print(f"\nRunning benchmarks ({len(ops)} ops x {len(sizes)} sizes)...")
    t0 = time.perf_counter()
    results = run_benchmarks_2d(backends, ops, sizes=sizes)
    elapsed = time.perf_counter() - t0
    print(f"\nCompleted in {elapsed:.1f}s")

    # Correctness check
    print("\nChecking correctness (vs NumPy, allclose)...")
    correctness = check_correctness_2d(backends, ops, size=100)
    np_pass = sum(1 for op_c in correctness.values() for v in op_c.values() if v == 'PASS')
    np_fail = sum(1 for op_c in correctness.values() for v in op_c.values() if v == 'FAIL')
    print(f"  PASS={np_pass}  FAIL={np_fail}")

    # Generate text summary
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY (largest matrix: {}x{})".format(*sizes[-1]))
    print("=" * 70)
    print("Ratio = competitor time / rmath time.  >1 means rmath faster.")
    print("Times marked ~ are sub-3us (measurement noise, not reliable).")

    largest = f"{sizes[-1][0]}x{sizes[-1][1]}"

    def _fmt(t):
        if t is None:
            return "N/A", False
        s = format_time(t)
        return (("~" + s) if t < 3e-6 else s), (t < 3e-6)

    def _ratio(comp, mine):
        if comp and mine:
            return f"{comp/mine:.1f}x"
        return "N/A"

    header = (
        f"{'Operation':16s} {'NumPy':>10s} {'PyTorch':>10s} {'Arr':>10s} {'Ten':>10s}  "
        f"{'NumPy/Arr':>10s} {'NumPy/Ten':>10s} {'Torch/Arr':>10s} {'Torch/Ten':>10s}  Correct"
    )
    print(header)
    print("-" * len(header))

    for op_tag, size_data in results.items():
        largest_data = size_data.get(largest, {})
        np_t = largest_data.get("NumPy")
        torch_t = largest_data.get("PyTorch")
        arr_t = largest_data.get("rmath.Array")
        ten_t = largest_data.get("rmath.Tensor")

        np_s, _ = _fmt(np_t)
        torch_s, _ = _fmt(torch_t)
        arr_s, _ = _fmt(arr_t)
        ten_s, _ = _fmt(ten_t)

        r_np_arr = _ratio(np_t, arr_t)
        r_np_ten = _ratio(np_t, ten_t)
        r_t_arr = _ratio(torch_t, arr_t)
        r_t_ten = _ratio(torch_t, ten_t)

        op_corr = correctness.get(op_tag, {})
        def _sym(name):
            v = op_corr.get(name, 'SKIP')
            return 'P' if v == 'PASS' else ('F' if v == 'FAIL' else '-')
        corr_str = f"{_sym('NumPy')} {_sym('PyTorch')} {_sym('rmath.Array')} {_sym('rmath.Tensor')}"

        print(
            f"{op_tag:16s} {np_s:>10s} {torch_s:>10s} {arr_s:>10s} {ten_s:>10s}  "
            f"{r_np_arr:>10s} {r_np_ten:>10s} {r_t_arr:>10s} {r_t_ten:>10s}  {corr_str}"
        )

    # JSON for the docs generator
    import numpy as np
    machine = {"python": platform.python_version(), "platform": platform.platform(),
               "cpus": cpu, "numpy": np.__version__, "seconds": round(elapsed, 1)}
    try:
        import torch
        machine["torch"] = torch.__version__
        machine["torch_threads"] = torch.get_num_threads()
    except Exception:
        pass
    try:
        import rmath
        machine["rmath"] = getattr(rmath, "__version__", "?")
    except Exception:
        pass
    machine["rmath_threads"] = args.threads or cpu
    doc = {"machine": machine,
           "ops": {o.tag: {"label": o.label, "category": o.category} for o in ops},
           "times_s": results,
           "correctness": correctness}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    print(f"\nJSON results: {args.out}")

    if args.html:
        generate_html_2d(results, args.html)
        print(f"HTML report: {args.html}")


if __name__ == "__main__":
    main()
