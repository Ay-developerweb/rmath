"""Entry point: python -m comparisons_3d.run_all"""
from __future__ import annotations
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from comparisons_3d.backend import get_all_backends_3d
from comparisons_3d.registry import discover_ops_3d
from comparisons_3d.runner import run_benchmarks_3d, format_time, MATRIX_3D_SIZES
from comparisons_3d.html_report import generate_html_3d


def main():
    print("=" * 70)
    print("rmath 3D Benchmark Suite")
    print("=" * 70)
    print(f"Sizes: {', '.join(f'{b}x{r}x{c}' for b,r,c in MATRIX_3D_SIZES)}")
    print()

    print("Initializing backends...")
    backends = get_all_backends_3d()
    for b in backends:
        print(f"  {b.name}")

    print("\nProbing operations...")
    ops = discover_ops_3d(backends)
    print(f"  Found {len(ops)} operations")
    for op in ops:
        impls = list(op.impls.keys())
        print(f"    {op.label:24s} [{op.category:15s}] -> {impls}")

    print(f"\nRunning benchmarks ({len(ops)} ops x {len(MATRIX_3D_SIZES)} sizes)...")
    t0 = time.perf_counter()
    results = run_benchmarks_3d(backends, ops)
    elapsed = time.perf_counter() - t0
    print(f"\nCompleted in {elapsed:.1f}s")

    # Text summary
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY (largest: {}x{}x{})".format(*MATRIX_3D_SIZES[-1]))
    print("=" * 70)

    largest = f"{MATRIX_3D_SIZES[-1][0]}x{MATRIX_3D_SIZES[-1][1]}x{MATRIX_3D_SIZES[-1][2]}"
    backend_names = [b.name for b in backends]
    header = f"{'Operation':24s} {'NumPy':>10s} {'PyTorch':>10s} {'rmath.Arr':>10s} {'rmath.Ten':>10s} {'Arr/NumPy':>10s} {'Arr/Torch':>10s}"
    print(header)
    print("-" * len(header))

    for op_tag, size_data in results.items():
        largest_data = size_data.get(largest, {})
        vals = {}
        for bn in backend_names:
            vals[bn] = largest_data.get(bn)

        np_s = format_time(vals["NumPy"]) if vals["NumPy"] else "N/A"
        torch_s = format_time(vals["PyTorch"]) if vals["PyTorch"] else "N/A"
        arr_s = format_time(vals["rmath.Array"]) if vals["rmath.Array"] else "N/A"
        ten_s = format_time(vals["rmath.Tensor"]) if vals["rmath.Tensor"] else "N/A"

        sp_np = f"{vals['NumPy']/vals['rmath.Array']:.1f}x" if vals["rmath.Array"] and vals["NumPy"] else "N/A"
        sp_torch = f"{vals['PyTorch']/vals['rmath.Array']:.1f}x" if vals["rmath.Array"] and vals["PyTorch"] else "N/A"

        print(f"{op_tag:24s} {np_s:>10s} {torch_s:>10s} {arr_s:>10s} {ten_s:>10s} {sp_np:>10s} {sp_torch:>10s}")

    # HTML report
    downloads = os.path.expanduser("~/Downloads")
    os.makedirs(downloads, exist_ok=True)
    html_path = os.path.join(downloads, "rmath_3d_benchmark_report.html")
    generate_html_3d(results, html_path)
    print(f"\nHTML report: {html_path}")


if __name__ == "__main__":
    main()
