"""
comparisons_vector_int32/run_baseline_i32.py
============================================
UNTRACKED baseline: does VectorInt32 scale like Vector against NumPy?

Five-way comparison, one row per operation:
    i32   = rmath.VectorInt32
    i64   = rmath.VectorInt       (dtype-scaling reference)
    np32  = numpy.ndarray int32
    np64  = numpy.ndarray int64
    list  = Python list + strongest idiomatic builtin/stdlib impl
            (sum/min/max/sorted/itertools/statistics/map+math)

Sections follow the float baseline (comparisons_vector/run_baseline.py):
    S0 construction & IO
    S1 reductions          (mean/variance/std/median/norm are float-only -> GAPs)
    S2 algebra (elementwise / scalar / bitwise / in-place)
    S3 transcendental      (int classes promote to float64)
    S4 sorting & selection
    S5 predicates, search & filter
    S6 small-n floor (n=1000)   <- wrapper overhead at list scale

Prints a full table + per-domain summary + ranked FIX list + API gaps +
a cross-dtype appendix against the float64 baseline.  Writes
baseline_i32_results.json next to this file for run-over-run tracking.

Run:
    .\\venv\\Scripts\\python.exe comparisons_vector_int32\\run_baseline_i32.py
Exit code 0 = all correctness checks passed.
"""

from __future__ import annotations

import bisect
import itertools
import json
import math
import operator
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from typing import Callable, Optional

try:
    import numpy as np
except ImportError as exc:
    sys.exit(f"[ERROR] numpy required for baseline: {exc}")

try:
    from rmath.vector import VectorInt, VectorInt32
except ImportError as exc:
    sys.exit(f"[ERROR] Could not import rmath: {exc}\nDid you run `maturin develop --release`?")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

np.seterr(divide="ignore", invalid="ignore", over="ignore")

WARMUP = 5
RUNS = 10
N = 100_000
N_SMALL = 1_000
SEED = 42

HERE = os.path.dirname(os.path.abspath(__file__))
JSON_OUT = os.path.join(HERE, "baseline_i32_results.json")
FLOAT_REF = os.path.join(os.path.dirname(HERE), "comparisons_vector", "baseline_results.json")

failures = 0


def fmt_t(ns: float) -> str:
    if ns is None:
        return "   GAP  "
    if ns >= 1e6:
        return f"{ns / 1e6:7.2f}ms"
    if ns >= 1e3:
        return f"{ns / 1e3:7.2f}µs"
    return f"{ns:7.1f}ns"


def med(fn: Callable) -> float:
    for _ in range(WARMUP):
        fn()
    ts = []
    for _ in range(RUNS):
        t0 = time.perf_counter_ns()
        fn()
        ts.append(time.perf_counter_ns() - t0)
    ts.sort()
    return ts[len(ts) // 2]


def mk(obj, name, *a, **k) -> Optional[Callable]:
    f = getattr(obj, name, None)
    if f is None:
        return None
    return lambda: f(*a, **k)


def npify(x):
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, bool):
        return np.asarray([x])
    if isinstance(x, (int, np.integer)):
        return np.asarray([x], dtype=np.int64)
    if isinstance(x, (float, np.floating)):
        return np.asarray([x], dtype=np.float64)
    if isinstance(x, tuple):
        x = x[0]
    if isinstance(x, list):
        return np.asarray(x)
    if hasattr(x, "tolist"):
        return np.asarray(x.tolist())
    try:
        return np.asarray(x)
    except Exception:
        return np.asarray(x.to_numpy())


def close(g, r, tol=1e-9, rtol=1e-9) -> bool:
    gg, rr = npify(g), npify(r)
    if gg.shape != rr.shape:
        if gg.size == rr.size:
            gg = gg.reshape(rr.shape)
        else:
            return False
    return bool(np.allclose(gg, rr, rtol=rtol, atol=tol, equal_nan=True))


def check(name: str, got, ref, tol=1e-9, rtol=1e-9) -> bool:
    global failures
    ok = close(got, ref, tol, rtol)
    if not ok:
        failures += 1
        print(f"  [FAIL] {name}")
    return ok


# ── datasets (overflow-safe for int32) ──────────────────────────────────────
rng = np.random.default_rng(SEED)
A = rng.integers(-100, 101, N, dtype=np.int32)
A2 = rng.integers(-100, 101, N, dtype=np.int32)
A2[A2 == 0] = 1
A_POS = np.abs(A) + 1
SH = rng.integers(0, 8, N, dtype=np.int32)
P = A.tolist()
P2 = A2.tolist()
P_POS = A_POS.tolist()
P_SH = SH.tolist()
A64 = A.astype(np.int64)
A2_64 = A2.astype(np.int64)
A_POS64 = A_POS.astype(np.int64)
SH64 = SH.astype(np.int64)

V32 = VectorInt32(P)
V64 = VectorInt(P)
V32_2 = VectorInt32(P2)
V64_2 = VectorInt(P2)
V32_POS = VectorInt32(P_POS)
V64_POS = VectorInt(P_POS)
V32_SH = VectorInt32(P_SH)
V64_SH = VectorInt(P_SH)

P_S = P[:N_SMALL]
P2_S = P2[:N_SMALL]
P_S_POS = P_POS[:N_SMALL]
A_S = A[:N_SMALL]
A2_S = A2[:N_SMALL]
A_S_POS = A_POS[:N_SMALL]
A_S64 = A64[:N_SMALL]
V32_S = VectorInt32(P_S)
V64_S = VectorInt(P_S)
V32_S_POS = VectorInt32(P_S_POS)
V64_S_POS = VectorInt(P_S_POS)

PROBE = rng.integers(-100, 101, 1000, dtype=np.int32)
PROBE64 = PROBE.astype(np.int64)
P_PROBE = PROBE.tolist()
A_SORTED = np.sort(A)
A_SORTED64 = np.sort(A64)
P_SORTED = sorted(P)

A_PROD = rng.integers(-1, 2, N, dtype=np.int32)
P_PROD = A_PROD.tolist()
A_PROD64 = A_PROD.astype(np.int64)
V32_PROD = VectorInt32(P_PROD)
V64_PROD = VectorInt(P_PROD)

ROWS = []  # dicts: sec,label,i32,i64,np32,np64,list,best


def row(sec: str, label: str, f32, f64, n32, n64, lf):
    rec = {"sec": sec, "label": label}
    for key, fn in (("i32", f32), ("i64", f64), ("np32", n32), ("np64", n64), ("list", lf)):
        rec[key] = None if fn is None else float(med(fn))
    ts = {k: rec[k] for k in ("i32", "i64", "np32", "np64", "list") if rec[k] is not None}
    rec["best"] = min(ts, key=ts.get) if ts else None
    if rec["i32"] is not None:
        for k in ("i64", "np32", "np64", "list"):
            rec[f"i32_over_{k}"] = round(rec["i32"] / rec[k], 3) if rec.get(k) else None
        if rec.get("np32"):
            rec["i32_speedup_np32"] = round(rec["np32"] / rec["i32"], 3)
    if rec["i64"] is not None and rec.get("np64"):
        rec["i64_over_np64"] = round(rec["i64"] / rec["np64"], 3)
    best_t = ts[rec["best"]] if rec["best"] else None
    rec["i32_over_best"] = round(rec["i32"] / best_t, 3) if (best_t and rec["i32"]) else None
    ROWS.append(rec)
    print(f"  {label:30s} i32={fmt_t(rec['i32'])} i64={fmt_t(rec['i64'])} "
          f"np32={fmt_t(rec['np32'])} np64={fmt_t(rec['np64'])} list={fmt_t(rec['list'])} "
          f"best={rec['best']}")


def lst_iadd():
    q = P.copy()
    for i, y in enumerate(P2):
        q[i] += y
    return q


def v32_iadd():
    w = V32.copy()
    w += V32_2
    return w


def v64_iadd():
    w = V64.copy()
    w += V64_2
    return w


def np32_iadd():
    b = A.copy()
    b += A2
    return b


def np64_iadd():
    b = A64.copy()
    b += A2_64
    return b


# ═══ S0 — construction & IO ═════════════════════════════════════════════════
print("\n── S0. Construction & IO (n=100k) ──")
row("S0 IO", "construct from list",
    lambda: VectorInt32(P), lambda: VectorInt(P),
    lambda: np.array(P, dtype=np.int32), lambda: np.array(P, dtype=np.int64),
    lambda: list(P))
row("S0 IO", "tolist",
    mk(V32, "tolist"), mk(V64, "tolist"), mk(A, "tolist"), mk(A64, "tolist"),
    lambda: list(P))
row("S0 IO", "from numpy",
    lambda: VectorInt32.from_numpy(A), lambda: VectorInt.from_numpy(A64),
    lambda: np.array(A, dtype=np.int32), lambda: np.array(A64, dtype=np.int64),
    lambda: A.tolist())
row("S0 IO", "to_numpy",
    mk(V32, "to_numpy"), mk(V64, "to_numpy"),
    lambda: A.copy(), lambda: A64.copy(), lambda: A.tolist())

# ═══ S1 — reductions ═══════════════════════════════════════════════════════
print("\n── S1. Reductions (n=100k) ──")
sec = "S1 reductions"
row(sec, "sum",   mk(V32, "sum"), mk(V64, "sum"), mk(A, "sum"), mk(A64, "sum"),
    lambda: sum(P))
row(sec, "prod",  mk(V32_PROD, "prod"), mk(V64_PROD, "prod"),
    lambda: A_PROD.prod(), lambda: A_PROD64.prod(), lambda: math.prod(P_PROD))
row(sec, "min",   mk(V32, "min"), mk(V64, "min"), mk(A, "min"), mk(A64, "min"),
    lambda: min(P))
row(sec, "max",   mk(V32, "max"), mk(V64, "max"), mk(A, "max"), mk(A64, "max"),
    lambda: max(P))
row(sec, "argmin", mk(V32, "argmin"), mk(V64, "argmin"),
    lambda: int(A.argmin()), lambda: int(A64.argmin()), lambda: P.index(min(P)))
row(sec, "argmax", mk(V32, "argmax"), mk(V64, "argmax"),
    lambda: int(A.argmax()), lambda: int(A64.argmax()), lambda: P.index(max(P)))
row(sec, "mean", None, None, lambda: A.mean(), lambda: A64.mean(),
    lambda: sum(P) / N)
row(sec, "variance ddof1", None, None, lambda: np.var(A, ddof=1),
    lambda: np.var(A64, ddof=1), lambda: statistics.variance(P))
row(sec, "std ddof1", None, None, lambda: np.std(A, ddof=1),
    lambda: np.std(A64, ddof=1), lambda: statistics.stdev(P))
row(sec, "median", None, None, lambda: np.median(A), lambda: np.median(A64),
    lambda: statistics.median(P))
row(sec, "norm L2", None, None, lambda: np.linalg.norm(A),
    lambda: np.linalg.norm(A64), lambda: math.sqrt(sum(x * x for x in P)))
row(sec, "norm L1", None, None, lambda: np.abs(A).sum(),
    lambda: np.abs(A64).sum(), lambda: sum(abs(x) for x in P))
row(sec, "dot", mk(V32, "dot", V32_2), mk(V64, "dot", V64_2),
    lambda: np.dot(A, A2), lambda: np.dot(A64, A2_64),
    lambda: sum(map(operator.mul, P, P2)))

# ═══ S2 — algebra ═══════════════════════════════════════════════════════════
print("\n── S2. Algebra (n=100k) ──")
sec = "S2 algebra"
row(sec, "vec + vec", lambda: V32 + V32_2, lambda: V64 + V64_2,
    lambda: A + A2, lambda: A64 + A2_64,
    lambda: list(map(operator.add, P, P2)))
row(sec, "vec - vec", lambda: V32 - V32_2, lambda: V64 - V64_2,
    lambda: A - A2, lambda: A64 - A2_64,
    lambda: list(map(operator.sub, P, P2)))
row(sec, "vec * vec", lambda: V32 * V32_2, lambda: V64 * V64_2,
    lambda: A * A2, lambda: A64 * A2_64,
    lambda: list(map(operator.mul, P, P2)))
row(sec, "vec / vec", lambda: V32 / V32_2, lambda: V64 / V64_2,
    lambda: A / A2, lambda: A64 / A2_64,
    lambda: list(map(operator.truediv, P, P2)))
row(sec, "vec // vec", lambda: V32 // V32_2, lambda: V64 // V64_2,
    lambda: np.floor_divide(A, A2), lambda: np.floor_divide(A64, A2_64),
    lambda: list(map(operator.floordiv, P, P2)))
row(sec, "vec % vec", lambda: V32 % V32_2, lambda: V64 % V64_2,
    lambda: np.mod(A, A2), lambda: np.mod(A64, A2_64),
    lambda: list(map(operator.mod, P, P2)))
row(sec, "vec & vec", lambda: V32 & V32_2, lambda: V64 & V64_2,
    lambda: np.bitwise_and(A, A2), lambda: np.bitwise_and(A64, A2_64),
    lambda: list(map(operator.and_, P, P2)))
row(sec, "vec | vec", lambda: V32 | V32_2, lambda: V64 | V64_2,
    lambda: np.bitwise_or(A, A2), lambda: np.bitwise_or(A64, A2_64),
    lambda: list(map(operator.or_, P, P2)))
row(sec, "vec ^ vec", lambda: V32 ^ V32_2, lambda: V64 ^ V64_2,
    lambda: np.bitwise_xor(A, A2), lambda: np.bitwise_xor(A64, A2_64),
    lambda: list(map(operator.xor, P, P2)))
row(sec, "vec << sh", lambda: V32 << V32_SH, lambda: V64 << V64_SH,
    lambda: np.left_shift(A, SH), lambda: np.left_shift(A64, SH64),
    lambda: list(map(operator.lshift, P, P_SH)))
row(sec, "vec >> sh", lambda: V32 >> V32_SH, lambda: V64 >> V64_SH,
    lambda: np.right_shift(A, SH), lambda: np.right_shift(A64, SH64),
    lambda: list(map(operator.rshift, P, P_SH)))
row(sec, "vec + scalar", lambda: V32 + 2, lambda: V64 + 2,
    lambda: A + 2, lambda: A64 + 2, lambda: [x + 2 for x in P])
row(sec, "vec * scalar", lambda: V32 * 3, lambda: V64 * 3,
    lambda: A * 3, lambda: A64 * 3, lambda: [x * 3 for x in P])
row(sec, "vec ** 2", lambda: V32 ** 2, lambda: V64 ** 2,
    lambda: A ** 2, lambda: A64 ** 2, lambda: [x ** 2 for x in P])
row(sec, "abs", lambda: abs(V32), lambda: abs(V64),
    lambda: np.abs(A), lambda: np.abs(A64), lambda: list(map(abs, P)))
row(sec, "neg", lambda: -V32, lambda: -V64,
    lambda: -A, lambda: -A64, lambda: [-x for x in P])
row(sec, "in-place += (copy+add)", v32_iadd, v64_iadd, np32_iadd, np64_iadd, lst_iadd)

# ═══ S3 — transcendental ════════════════════════════════════════════════════
print("\n── S3. Transcendental (n=100k) — int classes promote to float64 ──")
sec = "S3 transcendental"
row(sec, "sqrt", mk(V32_POS, "sqrt"), mk(V64_POS, "sqrt"),
    lambda: np.sqrt(A_POS), lambda: np.sqrt(A_POS64),
    lambda: list(map(math.sqrt, P_POS)))
row(sec, "exp", mk(V32, "exp"), mk(V64, "exp"),
    lambda: np.exp(A), lambda: np.exp(A64), lambda: list(map(math.exp, P)))
row(sec, "log", mk(V32_POS, "log"), mk(V64_POS, "log"),
    lambda: np.log(A_POS), lambda: np.log(A_POS64),
    lambda: list(map(math.log, P_POS)))
row(sec, "sin", mk(V32, "sin"), mk(V64, "sin"),
    lambda: np.sin(A), lambda: np.sin(A64), lambda: list(map(math.sin, P)))
row(sec, "cos", mk(V32, "cos"), mk(V64, "cos"),
    lambda: np.cos(A), lambda: np.cos(A64), lambda: list(map(math.cos, P)))
row(sec, "sigmoid", mk(V32, "sigmoid"), mk(V64, "sigmoid"),
    lambda: 1.0 / (1.0 + np.exp(-A)), lambda: 1.0 / (1.0 + np.exp(-A64)),
    lambda: [1.0 / (1.0 + math.exp(-x)) for x in P])

# ═══ S4 — sorting & selection ═══════════════════════════════════════════════
print("\n── S4. Sorting & selection (n=100k) ──")
sec = "S4 sorting"
row(sec, "sort asc", mk(V32, "sort"), mk(V64, "sort"),
    lambda: np.sort(A), lambda: np.sort(A64), lambda: sorted(P))
row(sec, "sort desc", mk(V32, "sort_desc"), mk(V64, "sort_desc"),
    lambda: np.sort(A)[::-1], lambda: np.sort(A64)[::-1],
    lambda: sorted(P, reverse=True))
row(sec, "argsort", mk(V32, "argsort"), mk(V64, "argsort"),
    lambda: np.argsort(A), lambda: np.argsort(A64),
    lambda: sorted(range(N), key=P.__getitem__))
row(sec, "topk(10)", mk(V32, "topk", 10), mk(V64, "topk", 10),
    lambda: np.partition(A, -10)[-10:], lambda: np.partition(A64, -10)[-10:],
    lambda: sorted(P)[-10:])
row(sec, "unique", mk(V32, "unique"), mk(V64, "unique"),
    lambda: np.unique(A), lambda: np.unique(A64), lambda: sorted(set(P)))
row(sec, "cumsum", mk(V32, "cumsum"), mk(V64, "cumsum"),
    lambda: np.cumsum(A), lambda: np.cumsum(A64),
    lambda: list(itertools.accumulate(P)))
S32 = V32.sort()
S64 = V64.sort()
row(sec, "searchsorted",
    mk(S32, "searchsorted", VectorInt32(P_PROBE)),
    mk(S64, "searchsorted", VectorInt(P_PROBE)),
    lambda: np.searchsorted(A_SORTED, PROBE),
    lambda: np.searchsorted(A_SORTED64, PROBE64),
    lambda: [bisect.bisect_left(P_SORTED, x) for x in P_PROBE])

# ═══ S5 — predicates, search & filter ═══════════════════════════════════════
print("\n── S5. Predicates / filter ──")
sec = "S5 predicates"
row(sec, "isnan", mk(V32, "isnan"), mk(V64, "isnan"),
    lambda: np.isnan(A), lambda: np.isnan(A64),
    lambda: [math.isnan(x) for x in P])
row(sec, "count > 0", lambda: sum(V32.gt_mask(0)), lambda: sum(V64.gt_mask(0)),
    lambda: int((A > 0).sum()), lambda: int((A64 > 0).sum()),
    lambda: sum(1 for x in P if x > 0))
row(sec, "filter > 0", mk(V32, "filter_gt", 0), mk(V64, "filter_gt", 0),
    lambda: A[A > 0], lambda: A64[A64 > 0],
    lambda: [x for x in P if x > 0])
row(sec, "any nonzero", mk(V32, "any"), mk(V64, "any"),
    lambda: np.any(A), lambda: np.any(A64), lambda: any(P))
row(sec, "all nonzero", mk(V32, "all"), mk(V64, "all"),
    lambda: np.all(A), lambda: np.all(A64), lambda: all(P))
row(sec, "contains 5", lambda: 5 in V32, lambda: 5 in V64,
    lambda: bool(np.any(A == 5)), lambda: bool(np.any(A64 == 5)),
    lambda: 5 in P)

# ═══ S6 — small-n floor ═════════════════════════════════════════════════════
print("\n── S6. Small-n floor (n=1000) ──")
sec = "S6 small-n"
row(sec, "sum n=1k", mk(V32_S, "sum"), mk(V64_S, "sum"),
    lambda: A_S.sum(), lambda: A_S64.sum(), lambda: sum(P_S))
row(sec, "min n=1k", mk(V32_S, "min"), mk(V64_S, "min"),
    lambda: A_S.min(), lambda: A_S64.min(), lambda: min(P_S))
row(sec, "vec+vec n=1k", lambda: V32_S + V32_S, lambda: V64_S + V64_S,
    lambda: A_S + A_S, lambda: A_S64 + A_S64,
    lambda: list(map(operator.add, P_S, P_S)))
row(sec, "sqrt n=1k", mk(V32_S_POS, "sqrt"), mk(V64_S_POS, "sqrt"),
    lambda: np.sqrt(A_S_POS), lambda: np.sqrt(A_S_POS.astype(np.int64)),
    lambda: list(map(math.sqrt, P_S_POS)))
row(sec, "sort n=1k", mk(V32_S, "sort"), mk(V64_S, "sort"),
    lambda: np.sort(A_S), lambda: np.sort(A_S64), lambda: sorted(P_S))

# ═══ correctness ════════════════════════════════════════════════════════════
print("\n── Correctness (n=9) ──")
p = [3, -1, 2, 0, 4, -2, 1, 5, 7]
p2 = [1, 2, 3, 4, 5, 6, 7, 8, 9]
n2 = [-x for x in p2]
pp = [abs(x) + 1 for x in p]
ps = [1, 2, 3, 0, 4, 5, 6, 7, 2]
pprod = [3, -1, 2, 1, -2, 1, 1, -1, 2]

v32, v64 = VectorInt32(p), VectorInt(p)
v32_2, v64_2 = VectorInt32(p2), VectorInt(p2)
v32_n = VectorInt32(n2)
v32_p, v64_p = VectorInt32(pp), VectorInt(pp)
v32_s, v64_s = VectorInt32(ps), VectorInt(ps)

a32 = np.array(p, np.int32)
a64 = np.array(p, np.int64)
a32_2 = np.array(p2, np.int32)
a64_2 = np.array(p2, np.int64)
a32_n = np.array(n2, np.int32)
a64_n = np.array(n2, np.int64)
ap32 = np.array(pp, np.int32)
as32 = np.array(ps, np.int32)

E = dict(tol=0, rtol=0)

check("sum", v32.sum(), a32.sum(), **E)
check("i64 sum", v64.sum(), a64.sum(), **E)
check("prod", VectorInt32(pprod).prod(), np.array(pprod, np.int32).prod(), **E)
check("min", v32.min(), a32.min(), **E)
check("max", v32.max(), a32.max(), **E)
check("argmin", v32.argmin(), int(a32.argmin()), **E)
check("argmax", v32.argmax(), int(a32.argmax()), **E)
check("dot", v32.dot(v32_2), np.dot(a32, a32_2), **E)
check("i64 dot", v64.dot(v64_2), np.dot(a64, a64_2), **E)

check("vec+vec", v32 + v32_2, np.add(a32, a32_2), **E)
check("vec-vec", v32 - v32_2, np.subtract(a32, a32_2), **E)
check("vec*vec", v32 * v32_2, np.multiply(a32, a32_2), **E)
check("vec/vec", v32 / v32_2, np.divide(a32, a32_2))
check("vec//vec", v32 // v32_2, np.floor_divide(a32, a32_2), **E)
check("vec//neg-divisor", v32 // v32_n, np.floor_divide(a32, a32_n), **E)
check("vec%vec", v32 % v32_2, np.mod(a32, a32_2), **E)
check("vec%neg-divisor", v32 % v32_n, np.mod(a32, a32_n), **E)
check("i64//neg", v64 // VectorInt(n2), np.floor_divide(a64, a64_n), **E)
check("i64%neg", v64 % VectorInt(n2), np.mod(a64, a64_n), **E)
check("5//vec", 5 // v32, np.floor_divide(5, a32), **E)
check("5%vec", 5 % v32, np.mod(5, a32), **E)
check("-7//vec", -7 // v32, np.floor_divide(-7, a32), **E)
check("5//vec64", 5 // v64, np.floor_divide(5, a64), **E)
check("5//vec zero-guard", 5 // VectorInt32([0, 2]), [0, 2], **E)
check("5%vec zero-guard", 5 % VectorInt32([0, 2]), [0, 1], **E)
check("vec//zero-guard", v32_2 // VectorInt32([0] * 9), np.floor_divide(a32_2, 0), **E)
check("vec%zero-guard", v32_2 % VectorInt32([0] * 9), np.mod(a32_2, 0), **E)

check("vec&vec", v32 & v32_2, np.bitwise_and(a32, a32_2), **E)
check("vec|vec", v32 | v32_2, np.bitwise_or(a32, a32_2), **E)
check("vec^vec", v32 ^ v32_2, np.bitwise_xor(a32, a32_2), **E)
check("vec<<sh", v32 << v32_s, np.left_shift(a32, as32), **E)
check("vec>>sh", v32 >> v32_s, np.right_shift(a32, as32), **E)
check("vec+scalar", v32 + 2, a32 + 2, **E)
check("vec*scalar", v32 * 3, a32 * 3, **E)
check("pow", v32 ** 2, a32 ** 2, **E)
check("abs", abs(v32), np.abs(a32), **E)
check("neg", -v32, -a32, **E)
check("mixed i32+i64", v32 + v64, np.add(a32, a64), **E)
check("mixed i64//i32", v64 // v32, np.floor_divide(a64, a32), **E)
check("mixed i32% i64", v32 % v64, np.mod(a32, a64), **E)

check("sqrt", v32_p.sqrt(), np.sqrt(ap32))
check("exp", v32.exp(), np.exp(a32))
check("log(pos)", v32_p.log(), np.log(ap32))
check("sin", v32.sin(), np.sin(a32))
check("cos", v32.cos(), np.cos(a32))
check("sigmoid", v32.sigmoid(), 1.0 / (1.0 + np.exp(-a32)))

check("sort", v32.sort(), np.sort(a32), **E)
check("sort_desc", v32.sort_desc(), np.sort(a32)[::-1], **E)
check("argsort", v32.argsort(), np.argsort(a32), **E)
check("unique", v32.unique(), np.unique(a32), **E)
check("cumsum", v32.cumsum(), np.cumsum(a32), **E)
check("topk vals", v32.topk(3), sorted(p)[-3:][::-1], **E)
check("i64 sort", v64.sort(), np.sort(a64), **E)
check("i64 cumsum", v64.cumsum(), np.cumsum(a64), **E)
check("searchsorted", VectorInt32(p).sort().searchsorted(VectorInt32([-2, 0, 4, 6, 9])),
    np.searchsorted(np.sort(a32), np.array([-2, 0, 4, 6, 9], np.int32)), **E)

check("isnan", v32.isnan(), np.isnan(a32), **E)
check("gt_mask count", sum(v32.gt_mask(0)), int((a32 > 0).sum()), **E)
check("filter_gt", v32.filter_gt(0), a32[a32 > 0], **E)
check("any", v32.any(), bool(np.any(a32)), **E)
check("all", v32.all(), bool(np.all(a32)), **E)
check("contains", 5 in v32, 5 in p, **E)
check("tolist", v32.tolist(), p, **E)
check("to_numpy", v32.to_numpy(), a32, **E)

print(f"  correctness: {'ALL PASS' if failures == 0 else f'{failures} FAILED'}")

# ═══ summary ════════════════════════════════════════════════════════════════
STRUCTURAL = {
    "isnan": "int vectors return list[bool] (always False); np returns compact bool ndarray.",
    "argsort": "VectorInt32 returns list[int] across FFI; np returns int64 ndarray (no boxing).",
    "searchsorted": "returns list[int] across FFI; np returns int64 ndarray.",
    "tolist": "Rust must materialize 100k PyInt objects; list(P) shares existing pointers.",
    "any nonzero": "sub-us pyo3 wrapper floor; Python list short-circuits at P[0].",
}

print("\n" + "=" * 100)
print("BASELINE SUMMARY — VectorInt32 vs VectorInt vs NumPy int32/int64 vs list")
print("=" * 100)

secs = sorted({r["sec"] for r in ROWS})
total = i32_best = 0
for s in secs:
    rs = [r for r in ROWS if r["sec"] == s]
    w = sum(1 for r in rs if r["best"] == "i32")
    total += len(rs)
    i32_best += w
    print(f"  {s:20s} i32 fastest {w}/{len(rs)}")

for k in ("np32", "np64", "list", "i64"):
    rows_k = [r for r in ROWS if r.get(f"i32_over_{k}") is not None]
    wins = sum(1 for r in rows_k if r[f"i32_over_{k}"] < 1.0)
    print(f"  vs {k:5s}: i32 faster in {wins}/{len(rows_k)} rows")

speedups = [r["i32_speedup_np32"] for r in ROWS if r.get("i32_speedup_np32")]
if speedups:
    print(f"  speedup vs np32: avg {sum(speedups) / len(speedups):.1f}x  "
          f"max {max(speedups):.1f}x  min {min(speedups):.1f}x  "
          f"({sum(1 for s in speedups if s >= 1.0)}/{len(speedups)} rows >= 1x)")

gaps = [r for r in ROWS if r["i32"] is None]
if gaps:
    print("\n  API GAPS (no VectorInt32/VectorInt method — float-only):")
    for r in gaps:
        print(f"    {r['sec']:15s} {r['label']}")

fix = sorted([r for r in ROWS if r["i32"] is not None and r["best"] != "i32"],
             key=lambda r: -(r.get("i32_over_best") or 0))
if fix:
    print(f"\n  FIX LIST — i32 not fastest ({len(fix)} rows, worst first):")
    for r in fix:
        tag = "  [STRUCTURAL]" if r["label"] in STRUCTURAL else ""
        print(f"    {r['i32_over_best']:5.2f}x  {r['sec']:20s} {r['label']:30s} "
              f"best={r['best']}{tag}")

struct_rows = [r for r in ROWS if r["label"] in STRUCTURAL]
if struct_rows:
    print("\n  STRUCTURAL NOTES (output class differs from np/list — not apples-to-apples):")
    for r in struct_rows:
        print(f"    {r['label']:14s} {STRUCTURAL[r['label']]}")

print(f"\n  i32 fastest overall: {i32_best}/{total}")

# ═══ cross-dtype appendix ═══════════════════════════════════════════════════
print("\n── Cross-dtype speedup (vs float64 baseline, same machine) ──")
old_rows = {}
try:
    with open(FLOAT_REF, encoding="utf-8") as f:
        old_rows = {r["label"]: r for r in json.load(f)["rows"]}
except Exception as exc:
    print(f"  (no float64 reference available: {exc})")

matched = []
if old_rows:
    print(f"  {'label':30s} {'f64':>9s} {'i32':>9s} {'i64':>9s} {'i32/f64':>8s}")
    for r in ROWS:
        o = old_rows.get(r["label"])
        if not o or not o.get("vec_over_np") or not r.get("i32_over_np32"):
            continue
        f64s = 1.0 / o["vec_over_np"]
        i32s = 1.0 / r["i32_over_np32"]
        i64s = (1.0 / r["i64_over_np64"]) if r.get("i64_over_np64") else None
        matched.append((f64s, i32s, i64s))
        i64_txt = f"{i64s:8.1f}x" if i64s else "     n/a"
        print(f"  {r['label']:30s} {f64s:8.1f}x {i32s:8.1f}x {i64_txt} "
              f"{i32s / f64s:7.2f}x")
    if matched:
        f_avg = sum(m[0] for m in matched) / len(matched)
        i32_avg = sum(m[1] for m in matched) / len(matched)
        i64_vals = [m[2] for m in matched if m[2]]
        i64_avg = sum(i64_vals) / len(i64_vals) if i64_vals else None
        i64_txt = f"{i64_avg:8.1f}x" if i64_avg else "     n/a"
        print(f"  {'AVERAGE':30s} {f_avg:8.1f}x {i32_avg:8.1f}x {i64_txt} "
              f"{i32_avg / f_avg:7.2f}x")
        print(f"  ({len(matched)} matched rows; i32/f64 = how the int32 speedup "
              f"scales vs the float64 speedup)")

payload = {
    "meta": {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n": N, "n_small": N_SMALL, "warmup": WARMUP, "runs": RUNS, "seed": SEED,
        "i32_fastest": i32_best, "total": total, "correctness_failures": failures,
        "avg_speedup_vs_np32": round(sum(speedups) / len(speedups), 3) if speedups else None,
        "matched_float_rows": len(matched),
    },
    "rows": ROWS,
}
with open(JSON_OUT, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=1)
print(f"  wrote {JSON_OUT}")

sys.exit(0 if failures == 0 else 1)
