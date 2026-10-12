"""Compare the (now ArrayBool) named methods vs numpy.

gt/lt/ge/le/eq_scalar/ne_scalar/isnan/isfinite/isinf all return ArrayBool now,
same as the dunders. where_scalar takes an ArrayBool mask and routes to the
where_bool blend. This measures each named method vs numpy on the same op.
"""
import time
import numpy as np
from rmath.array import Array, ArrayBool

WARMUP = 5
RUNS = 50
MIN_SAMPLE_NS = 1_000_000


def median_ns(fn):
    for _ in range(WARMUP):
        fn()
    # probe to pick batch size >= ~1ms
    t0 = time.perf_counter_ns()
    fn()
    probe = max(time.perf_counter_ns() - t0, 1)
    batch = max(1, MIN_SAMPLE_NS // probe)
    for _ in range(WARMUP):
        for _ in range(batch):
            fn()
    times = []
    for _ in range(RUNS):
        t0 = time.perf_counter_ns()
        for _ in range(batch):
            fn()
        times.append((time.perf_counter_ns() - t0) / batch)
    times.sort()
    return times[len(times) // 2]


def fmt(ns):
    if ns >= 1_000_000:
        return f"{ns/1e6:8.2f}ms"
    if ns >= 1_000:
        return f"{ns/1e3:8.2f}us"
    return f"{ns:8.1f}ns"


def row(label, rm_legacy, rm_ab, np_ns):
    best = min(rm_legacy, rm_ab)
    ratio = np_ns / best if best > 0 else 0
    print(f"  {label:<26} legacy={fmt(rm_legacy)}  AB={fmt(rm_ab)}  np={fmt(np_ns)}  AB-vs-np x{ratio:.2f}")


def main():
    print("=" * 100)
    print("Legacy Vec<bool> methods  vs  ArrayBool dunders  vs  numpy   (median, batched)")
    print("=" * 100)
    for k in [1_000, 10_000, 100_000, 1_000_000]:
        np_a = np.random.RandomState(0).randn(k)
        rm_a = Array(np_a.tolist())
        print(f"\n  N = {k:,}")

        def row2(label, rm_fn, np_fn):
            rm = median_ns(rm_fn)
            npx = median_ns(np_fn)
            best = min(rm, npx)
            ratio = npx / best if best > 0 else 0
            print(f"  {label:<26} rm={fmt(rm)}  np={fmt(npx)}  rm-vs-np x{ratio:.2f}")

        row2("gt(0)", lambda: rm_a.gt(0.0), lambda: np_a > 0.0)
        row2("lt(0)", lambda: rm_a.lt(0.0), lambda: np_a < 0.0)
        row2("ge(0)", lambda: rm_a.ge(0.0), lambda: np_a >= 0.0)
        row2("eq_scalar(0)", lambda: rm_a.eq_scalar(0.0), lambda: np_a == 0.0)
        row2("isnan()", lambda: rm_a.isnan(), lambda: np.isnan(np_a))
        row2("isfinite()", lambda: rm_a.isfinite(), lambda: np.isfinite(np_a))
        row2("isinf()", lambda: rm_a.isinf(), lambda: np.isinf(np_a))

        # where_scalar now takes an ArrayBool mask and routes to the where_bool blend
        mask_ab = rm_a > 0.0
        mask_np = np_a > 0.0
        row2("where_scalar(mask_ab)",
             lambda: rm_a.where_scalar(mask_ab, -1.0),
             lambda: np.where(mask_np, np_a, -1.0))

    print("\n" + "=" * 100)
    print("Return-type / memory check (N=1,000,000)")
    print("=" * 100)
    k = 1_000_000
    np_a = np.random.RandomState(0).randn(k)
    rm_a = Array(np_a.tolist())
    m = rm_a.gt(0.0)
    print(f"  rm.gt(0.0)  -> {type(m).__name__:12} len={len(m)}  dtype={m.dtype}")
    print(f"  rm > 0.0    -> {type(rm_a > 0.0).__name__:12} len={len(rm_a > 0.0)}  dtype={(rm_a > 0.0).dtype}")
    print(f"  numpy       -> {type(np_a > 0.0).__name__}")
    print(f"  mask bytes: ArrayBool={(k+63)//64*8}B  numpy={k}B  (8x smaller)")


if __name__ == "__main__":
    main()
