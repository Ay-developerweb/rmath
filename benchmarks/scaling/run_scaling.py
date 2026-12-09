#!/usr/bin/env python3
"""
Vector / Array scaling benchmark (rmath.Vector, rmath.Array, NumPy, Python list).

45 element-wise and reduction operations at 10K, 100K, 1M and 10M elements.
Writes a JSON file (machine info + every timing) that the docs page is built from.

    python benchmarks/scaling/run_scaling.py --out results_scaling.json
    python benchmarks/scaling/run_scaling.py --sizes 10K,100K --only exp,sum --out /tmp/t.json
    python benchmarks/scaling/run_scaling.py --threads 2 --out results_scaling_2t.json

Each case times one call (the result stays an rmath / NumPy object, no export), median of
a few repeats. NumPy's element-wise functions are single-threaded; rmath uses every logical
CPU unless --threads is given, so the core count is recorded with the results.
"""

import argparse
import json
import os
import platform
import sys
import time


def _parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="results_scaling.json", help="JSON output path")
    p.add_argument("--sizes", default="", help="comma list from 10K,100K,1M,10M (default: all)")
    p.add_argument("--only", default="", help="comma list of operation tags, e.g. exp,sum,pow_3")
    p.add_argument("--threads", type=int, default=0, help="limit rmath threads (default: all CPUs)")
    p.add_argument("--html", default="", help="also write the HTML report to this path")
    return p.parse_args()


def main():
    args = _parse()
    # Thread limits must be set before rmath is imported.
    if args.threads > 0:
        os.environ["RMATH_THREADS"] = str(args.threads)
        os.environ["RAYON_NUM_THREADS"] = str(args.threads)

    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(here))

    import numpy as np
    from scaling.backend import get_all_backends
    from scaling.registry import discover_ops
    from scaling import runner

    backends = get_all_backends()
    tiers = runner.SIZE_TIERS
    if args.sizes:
        want = {s.strip().upper() for s in args.sizes.split(",") if s.strip()}
        tiers = [t for t in tiers if t[0].upper() in want]
        if not tiers:
            sys.exit(f"no matching sizes in {args.sizes!r}")

    ops = discover_ops(backends)
    if args.only:
        want = {s.strip() for s in args.only.split(",") if s.strip()}
        runner_discover = runner.discover_ops
        runner.discover_ops = lambda b: [o for o in runner_discover(b) if o.tag in want]
        if not any(o.tag in want for o in ops):
            sys.exit(f"no matching operations in {args.only!r}")
        ops = [o for o in ops if o.tag in want]

    print("=== rmath scaling benchmark ===")
    print("Sizes:    " + ", ".join(f"{s} ({n:,})" for s, n in tiers))
    print("Backends: " + ", ".join(b.name for b in backends))
    print(f"Operations: {len(ops)}")
    t0 = time.perf_counter()
    groups = runner.run_benchmark(backends=backends, size_tiers=tiers)
    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:.1f}s")

    try:
        import rmath
        rmath_version = getattr(rmath, "__version__", "?")
    except ImportError:
        rmath_version = None
    machine = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpus": os.cpu_count(),
        "rmath_threads": args.threads or os.cpu_count(),
        "numpy": np.__version__,
        "rmath": rmath_version,
        "backends": [b.name for b in backends],
        "sizes": [s for s, _ in tiers],
        "seconds": round(elapsed, 1),
    }
    rows = []
    for g in groups:
        for r in g.results:
            rows.append({
                "op": g.spec.tag, "label": g.spec.label, "category": g.spec.category,
                "backend": r.backend, "size": r.size_label, "n": r.n_elements,
                "time_us": r.time_us, "correct": r.correct, "max_diff": r.max_diff,
                "skipped": r.skipped, "error": r.error,
            })
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"machine": machine, "results": rows}, f, indent=1)
    print(f"wrote {args.out} ({len(rows)} timings)")

    if args.html:
        from scaling.html_report import generate_html
        generate_html(groups, args.html)
        print(f"HTML report: {args.html}")


if __name__ == "__main__":
    main()
