"""Multi-size 3D benchmark runner with fault tolerance."""
from __future__ import annotations
import time
import sys
from typing import List
from comparisons_3d.backend import Backend3D, WARMUP, REPEATS
from comparisons_3d.registry import OpSpec3D


def _bench_3d(fn, *args, warmup=WARMUP, repeats=REPEATS):
    for _ in range(warmup):
        fn(*args)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(*args)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    times.sort()
    return times[len(times) // 2]


# (batch, rows, cols) — elements in parentheses
MATRIX_3D_SIZES = [
    (8, 100, 100),      # 80K elements
    (16, 256, 256),     # 1M elements
    (32, 512, 512),     # 8.4M elements
    (64, 1024, 1024),   # 67M elements
]


def format_time(secs: float) -> str:
    if secs < 1e-3:
        return f"{secs*1e6:.1f}us"
    elif secs < 1.0:
        return f"{secs*1e3:.1f}ms"
    else:
        return f"{secs:.2f}s"


def run_benchmarks_3d(
    backends: List[Backend3D],
    ops: List[OpSpec3D],
    sizes=MATRIX_3D_SIZES,
) -> dict:
    results = {}
    total = len(ops) * len(sizes)
    done = 0

    for op in ops:
        results[op.tag] = {}
        for (b_sz, r_sz, c_sz) in sizes:
            size_key = f"{b_sz}x{r_sz}x{c_sz}"
            results[op.tag][size_key] = {}

            for b in backends:
                if b.name not in op.impls:
                    results[op.tag][size_key][b.name] = None
                    continue

                method_name = op.impls[b.name]
                fn = getattr(b, method_name)

                try:
                    a = b.rand(b_sz, r_sz, c_sz)

                    if method_name in ('add', 'mul', 'matmul'):
                        b_mat = b.rand(b_sz, r_sz, c_sz)
                        t = _bench_3d(fn, a, b_mat)
                    elif method_name == 'reshape':
                        t = _bench_3d(fn, a, [b_sz * r_sz, c_sz])
                    else:
                        t = _bench_3d(fn, a)

                    results[op.tag][size_key][b.name] = t

                except Exception:
                    results[op.tag][size_key][b.name] = None

            done += 1
            pct = done * 100 // total
            vals = []
            for b in backends:
                v = results[op.tag][size_key].get(b.name)
                vals.append(f"{b.name}={format_time(v) if v is not None else 'N/A'}")
            status = "  ".join(vals)
            print(f"  [{done:2d}/{total}] {op.label:24s} [{size_key:>14s}]  {status}  ({pct}%)")
            sys.stdout.flush()

    return results
