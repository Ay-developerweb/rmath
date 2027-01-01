"""benchmark_batch2_ops.py — statistics for the batch-2 parity ops vs numpy.

Covers what batch 2 added/rewrote:
  * elementwise comparisons  (new dunders, list[bool] materialization)
  * in-place operators       (slf-pattern rewrite, new arms)
  * vector / reflected power (vector exps, self-class arms, __rpow__)

Run:
    python benchmarks/benchmark_batch2_ops.py

Requires: rmath compiled (`maturin develop --release`).
"""

from __future__ import annotations

import gc
import statistics
import sys
import time

import numpy as np

try:
    from rmath.vector import Vector, Vector32, VectorInt, VectorInt32
except ImportError as exc:
    sys.exit(f"[ERROR] Could not import rmath.vector: {exc}\n"
             "Did you run `maturin develop --release`?")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

N = 100_000
WARMUP = 3
RUNS = 5


def median_ms(fn, target_s: float = 0.12) -> float:
    for _ in range(WARMUP):
        fn()
    t0 = time.perf_counter()
    fn()
    est = max(time.perf_counter() - t0, 1e-9)
    n = min(max(int(target_s / est), 1), 10_000)
    times = []
    for _ in range(RUNS):
        t0 = time.perf_counter_ns()
        for _ in range(n):
            fn()
        times.append((time.perf_counter_ns() - t0) / n / 1e6)
    times.sort()
    return times[len(times) // 2]


# ── data ──────────────────────────────────────────────────────────────────
rng = np.random.default_rng(42)
f64 = rng.normal(size=N)
f64b = rng.normal(size=N)
i64 = rng.integers(-500, 500, N)   # bases (may be negative)
i64p = rng.integers(1, 8, N)       # positive exps (exact int pow path)
i64n = -rng.integers(1, 5, N)      # negative exps (float pow path)
f32, f32b = f64.astype(np.float32), f64b.astype(np.float32)
i32, i32p = i64.astype(np.int32), i64p.astype(np.int32)

na, nab = f64, f64b
na32, na32b = f32, f32b
nai, naip, nain = i64, i64p, i64n
nai32, nai32p = i32, i32p

v, vb = Vector(f64.tolist()), Vector(f64b.tolist())
v32, v32b = Vector32(f32.tolist()), Vector32(f32b.tolist())
vi, vip = VectorInt(i64.tolist()), VectorInt(i64p.tolist())
vin = VectorInt(i64n.tolist())
vi32, vi32p = VectorInt32(i32.tolist()), VectorInt32(i32p.tolist())
lst = f64.tolist()
nal = np.asarray(lst)

# numpy refuses int += float (verified on this install) -> no counterpart row
np_inplace_int_float = "raises"


def rows_small():
    n = 1_000
    s_f = f64[:n].copy()
    s_fb = f64b[:n].copy()
    s_i = i64[:n].copy()
    sv, svb = Vector(s_f.tolist()), Vector(s_fb.tolist())
    svi = VectorInt(s_i.tolist())
    sn, snb = s_f, s_fb
    return [
        ("N=1e3  cmp v > scalar", lambda: sv > 0.5, lambda: sn > 0.5, lambda: (sn > 0.5).tolist()),
        ("N=1e3  cmp v > v",      lambda: sv > svb,  lambda: sn > snb,  lambda: (sn > snb).tolist()),
        ("N=1e3  inpl v += 1.0",  lambda: sv.__iadd__(1.0), lambda: sn.__iadd__(1.0), None),
        ("N=1e3  pow  v ** vb",   lambda: sv ** svb, lambda: np.power(sn, snb), None),
        ("N=1e3  cmp vi > vi",    lambda: svi > svi,
         lambda: s_i > s_i, lambda: (s_i > s_i).tolist()),
    ]


def main() -> None:
    print(f"batch-2 ops vs numpy   N={N:,}   median of {RUNS} runs "
          f"(warmup {WARMUP})   python {sys.version.split()[0]}  numpy {np.__version__}")
    print("ratio = rmath / numpy-as-is   (>1 => rmath slower; numpy col for")
    print("comparisons is an ndarray, rmath's is a VectorBool; the np.tolist")
    print("column shows what materialising a list costs on the numpy side)\n")

    comp = [
        ("cmp  v > scalar",      lambda: v > 0.5,    lambda: na > 0.5,   lambda: (na > 0.5).tolist()),
        ("cmp  v > v",           lambda: v > vb,     lambda: na > nab,   lambda: (na > nab).tolist()),
        ("cmp  v == v",          lambda: v == vb,    lambda: na == nab,  lambda: (na == nab).tolist()),
        ("cmp  v > list",        lambda: v > lst,    lambda: na > lst,   lambda: (na > lst).tolist()),
        ("cmp  v32 > v32b",      lambda: v32 > v32b, lambda: na32 > na32b, lambda: (na32 > na32b).tolist()),
        ("cmp  vi > vi",         lambda: vi > vip,   lambda: nai > naip, lambda: (nai > naip).tolist()),
        ("cmp  vi32 > vi32b",    lambda: vi32 > vi32p,
         lambda: nai32 > nai32p, lambda: (nai32 > nai32p).tolist()),
        ("cmp  vi > v  (mixed)", lambda: vi > v,     lambda: nai > na,   lambda: (nai > na).tolist()),
    ]

    # Scratch copies and neutral operands: repeating an in-place op thousands of
    # times must not turn the shared inputs (used by later rows) into inf/nan.
    w, nw = Vector(f64.tolist()), f64.copy()
    w32, nw32 = Vector32(f32.tolist()), f32.copy()
    wi, nwi = VectorInt(i64.tolist()), i64.copy()
    wi32, nwi32 = VectorInt32(i32.tolist()), i32.copy()
    z, nz = Vector([0.0] * N), np.zeros(N)
    o, no = Vector([1.0] * N), np.ones(N)
    z32, nz32 = Vector32([0.0] * N), np.zeros(N, dtype=np.float32)
    zi, nzi = VectorInt([0] * N), np.zeros(N, dtype=i64.dtype)
    zi32, nzi32 = VectorInt32([0] * N), np.zeros(N, dtype=np.int32)
    zl = [0.0] * N

    inplace = [
        ("inpl v += 1.0",   lambda: w.__iadd__(1.0),  lambda: nw.__iadd__(1.0), None),
        ("inpl v += v",     lambda: w.__iadd__(z),    lambda: nw.__iadd__(nz), None),
        ("inpl v += list",  lambda: w.__iadd__(zl),   lambda: nw.__iadd__(zl), None),
        ("inpl v /= v",     lambda: w.__itruediv__(o), lambda: nw.__itruediv__(no), None),
        ("inpl v32 += v32", lambda: w32.__iadd__(z32), lambda: nw32.__iadd__(nz32), None),
        ("inpl vi += vi",   lambda: wi.__iadd__(zi),  lambda: nwi.__iadd__(nzi), None),
        ("inpl vi += 1",    lambda: wi.__iadd__(1),    lambda: nwi.__iadd__(1), None),
        ("inpl vi32 += vi32", lambda: wi32.__iadd__(zi32), lambda: nwi32.__iadd__(nzi32), None),
    ]

    power = [
        ("pow  v ** vb",      lambda: v ** vb,  lambda: np.power(na, nab), None),
        ("pow  v ** 2.0",     lambda: v ** 2.0, lambda: na ** 2.0, None),
        ("pow  v ** vi(p)",   lambda: v ** vip, lambda: np.power(na, naip), None),
        ("pow  v ** vi(neg)", lambda: v ** vin,
         lambda: np.power(na, nain), None),
        ("pow  v32 ** v32b",  lambda: v32 ** v32b, lambda: np.power(na32, na32b), None),
        ("pow  vi ** vi(p)",  lambda: vi ** vip, lambda: np.power(nai, naip), None),
        ("pow  v ** list",    lambda: v ** lst, lambda: np.power(na, lst), None),
        ("rpow 2.0 ** v",     lambda: 2.0 ** v, lambda: np.power(2.0, na), None),
        ("rpow 2 ** vi(p)",   lambda: 2 ** vip, lambda: np.power(2, naip), None),
        ("rpow 3 ** vi32(p)", lambda: 3 ** vi32p, lambda: np.power(3, nai32p), None),
    ]

    sections = [("COMPARISONS (return VectorBool mask)", comp),
                ("IN-PLACE (mutate, no output alloc)", inplace),
                ("POWER (return vector)", power)]

    gc.disable()
    try:
        ratios: dict[str, list[float]] = {}
        for title, rows in sections:
            print(f"--- {title} " + "-" * max(0, 66 - len(title)))
            print(f"{'op':<24}{'rmath ms':>10}{'numpy ms':>10}"
                  f"{'np.tolist':>11}{'rmath/np':>10}")
            sec_ratios = []
            for label, rf, nf, tf in rows:
                t_r = median_ms(rf)
                try:
                    t_n = median_ms(nf)
                    ratio = t_r / t_n
                    sec_ratios.append(ratio)
                    n_str = f"{t_n:>10.4f}"
                    r_str = f"{ratio:>9.2f}x"
                except Exception as exc:
                    n_str = f"{'n/a':>10}"
                    r_str = f"({type(exc).__name__})"
                t_t = f"{median_ms(tf):>11.4f}" if tf else f"{'-':>11}"
                ratios[title] = sec_ratios
                print(f"{label:<24}{t_r:>10.4f}{n_str}{t_t}{r_str}")
            print()

        print("--- SMALL N (per-call overhead) " + "-" * 37)
        print(f"{'op':<24}{'rmath ms':>10}{'numpy ms':>10}"
              f"{'np.tolist':>11}{'rmath/np':>10}")
        for label, rf, nf, tf in rows_small():
            t_r = median_ms(rf, target_s=0.06)
            t_n = median_ms(nf, target_s=0.06)
            t_t = f"{median_ms(tf, target_s=0.06):>11.4f}" if tf else f"{'-':>11}"
            print(f"{label:<24}{t_r:>10.4f}{t_n:>10.4f}{t_t}{t_r / t_n:>9.2f}x")
        print()
    finally:
        gc.enable()

    print("--- SUMMARY (geometric mean rmath/numpy-as-is) ---")
    for title, rs in ratios.items():
        if rs:
            print(f"  {title:<40} {statistics.geometric_mean(rs):>8.2f}x")
    print(f"\n  note: numpy raises UFuncTypeError on int += float; rmath")
    print(f"  truncates in-place (Python-style leniency) — no numpy row for")
    print(f"  'vi += 1.5'.")


if __name__ == "__main__":
    main()
