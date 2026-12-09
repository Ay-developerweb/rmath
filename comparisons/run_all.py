#!/usr/bin/env python3
"""
comparisons/run_all.py
=======================
Entry point.  Run: python -m comparisons.run_all

Generates HTML report in the user's Downloads folder.
Multi-size scaling: 10K, 100K, 1M, 10M elements per operation.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from comparisons.backend import get_all_backends
from comparisons.registry import discover_ops
from comparisons.runner import run_benchmark, SIZE_TIERS
from comparisons.html_report import generate_html


def main():
    print("=== rmath Scaling Comparison Framework ===")
    print(f"Size tiers: {', '.join(f'{sl} ({n:,})' for sl, n in SIZE_TIERS)}")
    print()

    backends = get_all_backends()
    print(f"Backends: {', '.join(b.name for b in backends)}")

    ops = discover_ops(backends)
    cats = {}
    for op in ops:
        cats.setdefault(op.category, []).append(op)
    print(f"Operations: {len(ops)} ({', '.join(f'{c}:{len(v)}' for c, v in sorted(cats.items()))})")
    print()

    print("Running benchmarks (this may take several minutes)...")
    t0 = time.perf_counter()
    groups = run_benchmark(backends=backends)
    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:.1f}s")
    print()

    # Quick terminal summary: best speedup at largest size for each op
    last_sl = SIZE_TIERS[-1][0]
    for g in groups:
        active = [r for r in g.results if r.size_label == last_sl and not r.skipped and r.error is None and r.time_us > 0]
        if len(active) < 2:
            continue
        np_r = next((r for r in active if r.backend == "NumPy"), None)
        if not np_r:
            continue
        parts = []
        for r in active:
            if r.backend != "NumPy" and r.time_us > 0:
                sp = np_r.time_us / r.time_us
                parts.append(f"{r.backend}={sp:.1f}x")
        if parts:
            print(f"  {g.spec.label:20s}  @10M: {'  '.join(parts)}")

    # Generate HTML
    downloads = os.path.join(os.path.expanduser("~"), "Downloads")
    os.makedirs(downloads, exist_ok=True)
    out_path = os.path.join(downloads, "rmath_scaling_report.html")
    generate_html(groups, out_path)
    print(f"\nHTML report: {out_path}")

    proj_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "comparisons", "report.html")
    generate_html(groups, proj_path)
    print(f"Project copy: {proj_path}")


if __name__ == "__main__":
    main()
