"""RNG benchmark + correctness harness.

Covers the generator surface added to rmath: `rand`, `randn`, `integers`,
`permutation`, `choice` — at the module level and on `Generator`.

Why this file exists
--------------------
The gates prove *correctness* but never measured *speed*, and nothing in
`benchmarks/` exercised the rmath RNG (the other files use numpy's `rng`).
This script does both:

* Scaling   — throughput vs n, and vs numpy as a same-machine reference.
* Threading — does a seeded draw actually use the cores? (RAYON_NUM_THREADS)
* Semantics — the invariants the implementation promises:
    - `Generator(seed).randn(k)` is reproducible for the same seed.
    - A big draw's prefix equals a small draw from the same base (windowing).
    - `choice(replace=False)` returns distinct, in-range indices in O(size).
    - `permutation(n)` is a true permutation of 0..n.

Run:  python benchmarks/benchmark_rng.py            (table only)
      python benchmarks/benchmark_rng.py --check    (assert invariants too)
"""

import argparse
import os
import time

import numpy as np

import rmath.array as ra
from rmath.array import Generator


def _timeit(fn, reps=5, warmup=2):
    """Best-of-reps wall time in seconds (best, not mean: less OS noise)."""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return min(samples)


def _mpsec(n, secs):
    """Millions of elements per second."""
    return n / secs / 1e6 if secs > 0 else float("inf")


def bench_scaling():
    """Throughput vs n, with numpy as reference. Seeded Generator path."""
    print("\n== rand / randn scaling (seeded Generator) ==")
    print(f"{'n':>12} {'rand M/s':>10} {'randn M/s':>10} "
          f"{'np.rand M/s':>12} {'np.randn M/s':>13}")
    sizes = [10**3, 10**4, 10**5, 10**6, 10**7]
    for n in sizes:
        g = Generator(12345)
        t_rand = _timeit(lambda: g.rand(n))
        t_randn = _timeit(lambda: g.randn(n))
        rng = np.random.default_rng(12345)
        t_np_rand = _timeit(lambda: rng.random(n))
        t_np_randn = _timeit(lambda: rng.standard_normal(n))
        print(f"{n:>12,} {_mpsec(n, t_rand):>10.1f} {_mpsec(n, t_randn):>10.1f} "
              f"{_mpsec(n, t_np_rand):>12.1f} {_mpsec(n, t_np_randn):>13.1f}")


def bench_threads():
    """Does a big seeded draw use more than one core?"""
    n = 10_000_000
    print(f"\n== threading (randn n={n:,}; set RAYON_NUM_THREADS) ==")
    g = Generator(1)
    t = _timeit(lambda: g.randn(n), reps=3)
    print(f"  threads={os.environ.get('RAYON_NUM_THREADS', 'all'):>3}  "
          f"randn {t * 1e3:8.1f} ms  {_mpsec(n, t):7.1f} M/s")


def bench_index_ops():
    """permutation / choice / integers — the O(n) vs O(size) behaviours."""
    print("\n== index ops ==")
    print(f"{'op':<28}{'n':>12}{'size':>10}{'ms':>10}{'M/s':>10}")
    for n in (10**6, 10**7):
        t = _timeit(lambda: ra.permutation(n, 3), reps=3)
        print(f"{'permutation':<28}{n:>12,}{'-':>10} "
              f"{t * 1e3:>10.1f} {_mpsec(n, t):>10.1f}")
    for n, size in ((10**7, 10), (10**7, 10**5), (10**6, 10)):
        t = _timeit(lambda: Generator(5).choice(n, size, False), reps=3)
        print(f"{'choice(replace=False)':<28}{n:>12,}{size:>10,} "
              f"{t * 1e3:>10.4f} {_mpsec(size, t):>10.1f}")
    for n in (10**6, 10**7):
        t = _timeit(lambda: ra.integers(0, 1_000_000, n, 3), reps=3)
        print(f"{'integers':<28}{n:>12,}{'-':>10} "
              f"{t * 1e3:>10.1f} {_mpsec(n, t):>10.1f}")


def check_invariants():
    """Assert the semantic promises. Returns list of failures (empty = pass)."""
    failures = []

    # Reproducibility: same seed -> same stream.
    a = Generator(42).randn(100_000).to_flat_list()
    b = Generator(42).randn(100_000).to_flat_list()
    if a != b:
        failures.append("same seed produced different randn values")

    # Windowing: a big draw's prefix equals a small draw from the same base.
    big = Generator(7).randn(300_000).to_flat_list()
    small = Generator(7).randn(10_000).to_flat_list()
    if big[:10_000] != small:
        failures.append("big-draw prefix != small draw (windowing broken)")

    # choice(replace=False): distinct and in range.
    for n, size in ((1000, 1000), (10**6, 50_000), (10, 10)):
        got = list(Generator(3).choice(n, size, False).to_list())
        if len(set(got)) != size:
            failures.append(f"choice(n={n},size={size}) not distinct")
        if any(x < 0 or x >= n for x in got):
            failures.append(f"choice(n={n},size={size}) out of range")

    # permutation: a true permutation of 0..n.
    for n in (0, 1, 2, 7, 1000, 100_000):
        p = list(ra.permutation(n, 5).to_list())
        if sorted(p) != list(range(n)):
            failures.append(f"permutation({n}) is not a permutation")

    # Statistical sanity (loose: these catch gross breakage, not subtle bias).
    r = np.array(Generator(3).rand(200_000).to_flat_list())
    if not (0.498 < r.mean() < 0.502):
        failures.append(f"rand mean {r.mean():.5f} off from 0.5")
    if r.min() < 0.0 or r.max() >= 1.0:
        failures.append("rand outside [0,1)")
    g = np.array(Generator(3).randn(200_000).to_flat_list())
    if not (0.99 < g.std() < 1.01):
        failures.append(f"randn std {g.std():.5f} off from 1.0")

    return failures


def main():
    ap = argparse.ArgumentParser(description="rmath RNG benchmark")
    ap.add_argument("--check", action="store_true",
                    help="also assert the semantic invariants")
    args = ap.parse_args()

    print(f"rmath RNG benchmark  (numpy {np.__version__}, "
          f"{os.environ.get('RAYON_NUM_THREADS', 'all')} threads)")
    bench_scaling()
    bench_index_ops()
    bench_threads()

    if args.check:
        print("\n== invariant checks ==")
        failures = check_invariants()
        if failures:
            for f in failures:
                print(f"  FAIL: {f}")
            raise SystemExit(1)
        print("  all invariants hold")


if __name__ == "__main__":
    main()
