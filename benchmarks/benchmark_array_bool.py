"""
benchmark_array_bool.py
=======================
ArrayBool (bit-packed, 1 bit/elem) vs numpy bool (1 byte/elem).

Measures the operations where a bit-packed mask should win on both speed
(word-parallel, O(N/64)) and memory (8x smaller):

  1. compare        arr > scalar / arr > arr   -> mask
  2. mask logic     m1 & m2, m1 | m2, ~m       -> mask
  3. bool index     arr[m]                     -> compacted 1-D
  4. where          arr.where_bool(m, fill)    -> arr

Scales across flat element counts (k) and a x b 2-D dims.

Run:
    maturin develop --release
    python benchmarks/benchmark_array_bool.py
"""

from __future__ import annotations

import time
import sys
from typing import Callable

try:
    import numpy as np
except ImportError:
    sys.exit("[ERROR] numpy required for this benchmark")

try:
    from rmath.array import Array, ArrayBool
except ImportError as exc:
    sys.exit(f"[ERROR] import rmath: {exc}\nDid you run `maturin develop --release`?")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

WARMUP = 5
RUNS = 50
# Auto-batch so each timed sample >= ~1ms. On a turbo laptop, timing a single
# sub-microsecond call measures clock jitter, not the op (7x swings observed).
MIN_SAMPLE_NS = 1_000_000


def median_ns(fn: Callable, n_iter: int = 1) -> float:
    # Probe once to pick a batch size that makes each sample >= MIN_SAMPLE_NS.
    t0 = time.perf_counter_ns()
    fn()
    probe = max(time.perf_counter_ns() - t0, 1)
    if n_iter <= 1:
        n_iter = max(1, MIN_SAMPLE_NS // probe)
    for _ in range(WARMUP):
        for _ in range(n_iter):
            fn()
    times = []
    for _ in range(RUNS):
        t0 = time.perf_counter_ns()
        for _ in range(n_iter):
            fn()
        times.append((time.perf_counter_ns() - t0) / n_iter)
    times.sort()
    return times[len(times) // 2]


def fmt(ns: float) -> str:
    if ns <= 0:
        return "   N/A  "
    if ns >= 1_000_000:
        return f"{ns/1e6:7.2f}ms"
    if ns >= 1_000:
        return f"{ns/1e3:7.2f}µs"
    return f"{ns:7.1f}ns"


def row(label: str, rm_ns: float, np_ns: float) -> str:
    speedup = np_ns / rm_ns if rm_ns > 0 and np_ns > 0 else 0.0
    tag = "WIN " if speedup >= 1.0 else "lose"
    return f"  [{tag}] {label:38s} rm={fmt(rm_ns)}  np={fmt(np_ns)}  x{speedup:6.2f}"


# ── Correctness spot-check (so we don't just benchmark a wrong impl) ─────────
def verify() -> None:
    a = Array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    np_a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    m = a > 3.0
    assert isinstance(m, ArrayBool)
    assert list(m) == list((np_a > 3.0).ravel()), "compare mismatch"
    # mask logic
    m2 = a >= 3.0
    assert list((m & m2).to_flat_list() if hasattr(m & m2, "to_flat_list") else (m & m2)) \
        == list(((np_a > 3.0) & (np_a >= 3.0)).ravel()), "and mismatch"
    # bool index
    assert a[m].to_flat_list() == np_a[np_a > 3.0].ravel().tolist(), "index mismatch"
    # where
    assert a.where_bool(m, -1.0).to_flat_list() == np.where(np_a > 3.0, np_a, -1.0).ravel().tolist(), "where mismatch"
    # memory footprint claim: ArrayBool stores 1 bit/elem
    n = a.size if hasattr(a, "size") else 6
    print(f"  verify OK  (ArrayBool {n} bools = {(m.shape)}, numpy bool = {np_a[0].dtype})")


def main() -> None:
    print("=" * 78)
    print("ArrayBool (bit-packed) vs numpy bool")
    print("=" * 78)
    verify()

    # ── 1. Flat scaling: N elements ──────────────────────────────────────────
    print("\n── 1. Flat 1-D scaling (compare / logic / index / where) ──────────────")
    for k in [1_000, 10_000, 100_000, 1_000_000]:
        np_a = np.random.RandomState(0).randn(k)
        rm_a = Array(np_a.tolist())
        thr = 0.0
        m_np = np_a > thr

        # compare
        rm_cmp = median_ns(lambda: rm_a > thr)
        np_cmp = median_ns(lambda: np_a > thr)

        # build masks once for logic/index/where (isolate the op, not the compare)
        rm_m = rm_a > thr
        rm_m2 = rm_a >= thr
        np_m = m_np
        np_m2 = np_a >= thr

        rm_and = median_ns(lambda: rm_m & rm_m2)
        np_and = median_ns(lambda: np_m & np_m2)

        rm_or = median_ns(lambda: rm_m | rm_m2)
        np_or = median_ns(lambda: np_m | np_m2)

        rm_not = median_ns(lambda: ~rm_m)
        np_not = median_ns(lambda: ~np_m)

        rm_idx = median_ns(lambda: rm_a[rm_m])
        np_idx = median_ns(lambda: np_a[np_m])

        rm_where = median_ns(lambda: rm_a.where_bool(rm_m, -1.0))
        np_where = median_ns(lambda: np.where(np_m, np_a, -1.0))

        print(f"\n  N = {k:,}")
        print(row("compare  (a > 0)", rm_cmp, np_cmp))
        print(row("logic    (m1 & m2)", rm_and, np_and))
        print(row("logic    (m1 | m2)", rm_or, np_or))
        print(row("logic    (~m)", rm_not, np_not))
        print(row("bool idx (a[m])", rm_idx, np_idx))
        print(row("where    (a.where)", rm_where, np_where))

        # memory footprint
        rm_bytes = (k + 63) // 64 * 8
        np_bytes = k  # numpy bool = 1 byte/elem
        print(f"         mask memory: ArrayBool={rm_bytes:,}B  numpy={np_bytes:,}B  "
              f"({np_bytes / rm_bytes:.1f}x smaller)")

    # ── 2. a x b 2-D dims ────────────────────────────────────────────────────
    print("\n\n── 2. a x b 2-D dims (compare / logic / index / where) ───────────────")
    for (a, b) in [(100, 100), (500, 200), (1000, 1000), (2000, 500)]:
        n = a * b
        np_a = np.random.RandomState(1).randn(a, b)
        rm_a = Array(np_a.tolist())
        thr = 0.0

        rm_cmp = median_ns(lambda: rm_a > thr)
        np_cmp = median_ns(lambda: np_a > thr)

        rm_m = rm_a > thr
        rm_m2 = rm_a >= thr
        np_m = np_a > thr
        np_m2 = np_a >= thr

        rm_and = median_ns(lambda: rm_m & rm_m2)
        np_and = median_ns(lambda: np_m & np_m2)

        rm_idx = median_ns(lambda: rm_a[rm_m])
        np_idx = median_ns(lambda: np_a[np_m])

        rm_where = median_ns(lambda: rm_a.where_bool(rm_m, -1.0))
        np_where = median_ns(lambda: np.where(np_m, np_a, -1.0))

        print(f"\n  {a} x {b}  (N = {n:,})")
        print(row("compare  (a > 0)", rm_cmp, np_cmp))
        print(row("logic    (m1 & m2)", rm_and, np_and))
        print(row("bool idx (a[m])", rm_idx, np_idx))
        print(row("where    (a.where)", rm_where, np_where))

        rm_bytes = (n + 63) // 64 * 8
        np_bytes = n
        print(f"         mask memory: ArrayBool={rm_bytes:,}B  numpy={np_bytes:,}B  "
              f"({np_bytes / rm_bytes:.1f}x smaller)")

    # ── 3. Summary: count wins across every cell ─────────────────────────────
    print("\n\n── 3. Full win-count sweep (all sizes x dims x ops) ───────────────────")
    total = 0
    wins = 0
    sizes = [1_000, 10_000, 100_000, 1_000_000]
    dims = [(100, 100), (500, 200), (1000, 1000), (2000, 500)]

    def tally(label: str, rm_ns: float, np_ns: float) -> None:
        nonlocal total, wins
        total += 1
        if rm_ns <= np_ns:
            wins += 1
        else:
            print(f"  [lose] {label}: rm={fmt(rm_ns)} np={fmt(np_ns)}")

    for k in sizes:
        np_a = np.random.RandomState(2).randn(k)
        rm_a = Array(np_a.tolist())
        rm_m = rm_a > 0.0
        rm_m2 = rm_a >= 0.0
        np_m = np_a > 0.0
        np_m2 = np_a >= 0.0
        tally(f"flat{k} compare", median_ns(lambda: rm_a > 0.0), median_ns(lambda: np_a > 0.0))
        tally(f"flat{k} and", median_ns(lambda: rm_m & rm_m2), median_ns(lambda: np_m & np_m2))
        tally(f"flat{k} or", median_ns(lambda: rm_m | rm_m2), median_ns(lambda: np_m | np_m2))
        tally(f"flat{k} not", median_ns(lambda: ~rm_m), median_ns(lambda: ~np_m))
        tally(f"flat{k} idx", median_ns(lambda: rm_a[rm_m]), median_ns(lambda: np_a[np_m]))
        tally(f"flat{k} where", median_ns(lambda: rm_a.where_bool(rm_m, -1.0)), median_ns(lambda: np.where(np_m, np_a, -1.0)))

    for (a, b) in dims:
        n = a * b
        np_a = np.random.RandomState(3).randn(a, b)
        rm_a = Array(np_a.tolist())
        rm_m = rm_a > 0.0
        rm_m2 = rm_a >= 0.0
        np_m = np_a > 0.0
        np_m2 = np_a >= 0.0
        tally(f"{a}x{b} compare", median_ns(lambda: rm_a > 0.0), median_ns(lambda: np_a > 0.0))
        tally(f"{a}x{b} and", median_ns(lambda: rm_m & rm_m2), median_ns(lambda: np_m & np_m2))
        tally(f"{a}x{b} idx", median_ns(lambda: rm_a[rm_m]), median_ns(lambda: np_a[np_m]))
        tally(f"{a}x{b} where", median_ns(lambda: rm_a.where_bool(rm_m, -1.0)), median_ns(lambda: np.where(np_m, np_a, -1.0)))

    print(f"\n  WIN COUNT: {wins}/{total} cells faster than numpy bool")
    print("=" * 78)


if __name__ == "__main__":
    main()
