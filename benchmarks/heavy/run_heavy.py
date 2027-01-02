"""Heavy-workload benchmark: rmath Array / Vector vs NumPy, SciPy and pure Python.

Design rules (so the numbers can be trusted):
  * every case checks that rmath and the reference agree numerically; the relative
    error is recorded next to the timing and a case that disagrees is flagged;
  * inputs are built (and converted into rmath types) OUTSIDE the timed region;
    the cost of converting between NumPy and rmath is measured separately;
  * both libraries use their default thread pools unless --threads is given, in which
    case Rayon, OpenBLAS, OMP and MKL are all pinned to that count;
  * median of several repetitions after a warm-up, garbage collector disabled;
  * rmath wins, ties and losses are all kept in the output.

Usage:
    python run_heavy.py --out results.json            # full run
    python run_heavy.py --scale 0.02 --out smoke.json # quick smoke test
    python run_heavy.py --threads 1 --out single.json # pin every library to 1 thread
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import statistics
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results.json")
ap.add_argument("--scale", type=float, default=1.0, help="multiply every problem size")
ap.add_argument("--threads", type=int, default=0, help="pin all libraries to N threads (0 = defaults)")
ap.add_argument("--only", default="", help="comma separated suite names")
ap.add_argument("--budget", type=float, default=1.2, help="target seconds of timing per library per case")
args = ap.parse_args()

if args.threads:
    for var in ("RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(args.threads)

import numpy as np  # noqa: E402  (must come after the thread variables are set)
import scipy  # noqa: E402
import scipy.linalg  # noqa: E402
import scipy.stats  # noqa: E402

import rmath as rm  # noqa: E402
import rmath.array as ra  # noqa: E402

RNG = np.random.default_rng(20260612)
RESULTS: list[dict] = []
SCALE = args.scale


def sz(n: int) -> int:
    return max(16, int(n * SCALE))


# --------------------------------------------------------------------------- timing
def bench(fn, budget=None, min_reps=3, max_reps=15):
    """Median / min seconds of fn(), plus the output of the first call."""
    budget = args.budget if budget is None else budget
    gc.collect()
    out = fn()  # warm-up, also the value we check for correctness
    gc.disable()
    try:
        t0 = time.perf_counter()
        fn()
        first = time.perf_counter() - t0
        reps = int(max(min_reps, min(max_reps, budget / max(first, 1e-9))))
        ts = [first]
        for _ in range(reps - 1):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
    finally:
        gc.enable()
    ts.sort()
    return {
        "median": statistics.median(ts),
        "min": ts[0],
        "p25": ts[len(ts) // 4],
        "p75": ts[(3 * len(ts)) // 4],
        "reps": len(ts),
    }, out


def to_np(x):
    """Bring any rmath result back to a NumPy array / float for comparison."""
    if isinstance(x, (int, float, np.floating, np.integer)):
        return np.asarray(float(x))
    if isinstance(x, (tuple, list)) and x and not isinstance(x[0], (int, float)):
        return [to_np(i) for i in x]
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "to_numpy"):
        return np.asarray(x.to_numpy())
    return np.asarray(list(x), dtype=float)


def relerr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        a, b = a.ravel(), b.ravel()
        if a.shape != b.shape:
            return float("inf")
    denom = max(float(np.max(np.abs(b))) if b.size else 0.0, 1e-300)
    return float(np.max(np.abs(a - b)) / denom) if a.size else 0.0


def case(suite, name, rm_fn, ref_fn, *, size, ref_name="numpy", cmp=None, tol=1e-7, note=""):
    """Time rm_fn vs ref_fn; cmp(rm_out, ref_out) -> relative error (default: elementwise)."""
    try:
        t_rm, o_rm = bench(rm_fn)
        t_ref, o_ref = bench(ref_fn)
        try:
            err = cmp(o_rm, o_ref) if cmp else relerr(to_np(o_rm), to_np(o_ref))
        except Exception as exc:  # comparison itself failed
            err, note = float("nan"), f"{note} compare failed: {exc}".strip()
        speed = t_ref["median"] / t_rm["median"]
        ok = (err == err) and err <= tol
        RESULTS.append({
            "suite": suite, "case": name, "size": size, "reference": ref_name,
            "rmath_ms": t_rm["median"] * 1e3, "ref_ms": t_ref["median"] * 1e3,
            "rmath_p25_ms": t_rm["p25"] * 1e3, "rmath_p75_ms": t_rm["p75"] * 1e3,
            "ref_p25_ms": t_ref["p25"] * 1e3, "ref_p75_ms": t_ref["p75"] * 1e3,
            "speedup": speed, "rel_err": err, "agrees": bool(ok), "reps": [t_rm["reps"], t_ref["reps"]],
            "note": note,
        })
        flag = "" if ok else "  <-- MISMATCH"
        print(f"  {suite:10} {name:34} rmath {t_rm['median']*1e3:10.2f} ms  {ref_name:7} {t_ref['median']*1e3:10.2f} ms  x{speed:7.2f}  err {err:.1e}{flag}", flush=True)
    except Exception as exc:  # a failing case must not hide the others
        print(f"  {suite:10} {name:34} ERROR {type(exc).__name__}: {exc}", flush=True)
        RESULTS.append({"suite": suite, "case": name, "size": size, "reference": ref_name, "error": f"{type(exc).__name__}: {exc}"})


def want(suite):
    return not args.only or suite in args.only.split(",")


# --------------------------------------------------------------------------- suites
def suite_elementwise():
    n = sz(10_000_000)
    x = RNG.standard_normal(n)
    xp = np.abs(x) + 0.1  # strictly positive for log / sqrt
    A, P = rm.Array.from_numpy(x), rm.Array.from_numpy(xp)
    s = f"{n:,} f64"
    case("elementwise", "sin", lambda: A.sin(), lambda: np.sin(x), size=s)
    case("elementwise", "exp", lambda: A.exp(), lambda: np.exp(x), size=s)
    case("elementwise", "log", lambda: P.log(), lambda: np.log(xp), size=s)
    case("elementwise", "tanh", lambda: A.tanh(), lambda: np.tanh(x), size=s)
    case("elementwise", "sqrt", lambda: P.sqrt(), lambda: np.sqrt(xp), size=s)
    case("elementwise", "abs", lambda: A.abs(), lambda: np.abs(x), size=s)
    case("elementwise", "sigmoid", lambda: A.sigmoid(), lambda: 1.0 / (1.0 + np.exp(-x)), size=s)
    case("elementwise", "gelu (tanh form)", lambda: A.gelu(),
         lambda: 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3))), size=s, tol=1e-6,
         note="rmath uses the tanh approximation of GELU; the reference is the same formula in NumPy")
    case("elementwise", "A * 2 + 1  (eager)", lambda: A.mul(2.0).add(1.0), lambda: x * 2.0 + 1.0, size=s)
    # fused chains: rmath's lazy engine makes one pass; NumPy writes a temporary per operator
    case("fused", "(x*2+1)*3  (lazy)", lambda: A.lazy().mul(2.0).add(1.0).mul(3.0).execute(),
         lambda: (x * 2.0 + 1.0) * 3.0, size=s)
    case("fused", "exp(sin(x*2))  (lazy)", lambda: A.lazy().mul(2.0).sin().exp().execute(),
         lambda: np.exp(np.sin(x * 2.0)), size=s)
    case("fused", "sigmoid(x*2+1)  (lazy)", lambda: A.lazy().mul(2.0).add(1.0).sigmoid().execute(),
         lambda: 1.0 / (1.0 + np.exp(-(x * 2.0 + 1.0))), size=s)


def suite_reductions():
    n = sz(10_000_000)
    x = RNG.standard_normal(n)
    A = rm.Array.from_numpy(x)
    s = f"{n:,} f64"
    case("reductions", "sum", lambda: A.sum(), lambda: x.sum(), size=s)
    case("reductions", "mean", lambda: A.mean(), lambda: x.mean(), size=s)
    case("reductions", "std", lambda: A.std(), lambda: x.std(ddof=1), size=s,
         note="rmath std is the sample std (ddof=1)")
    case("reductions", "var", lambda: A.var(), lambda: x.var(ddof=1), size=s)
    case("reductions", "min", lambda: A.min(), lambda: x.min(), size=s)
    case("reductions", "max", lambda: A.max(), lambda: x.max(), size=s)
    case("reductions", "argmax", lambda: A.argmax(), lambda: x.argmax(), size=s)
    case("reductions", "cumsum", lambda: A.cumsum(), lambda: np.cumsum(x), size=s, tol=1e-6)
    r, c = max(8, int(4000 * math.sqrt(SCALE))), max(8, int(2500 * math.sqrt(SCALE)))
    m = RNG.standard_normal((r, c))
    M = rm.Array.from_numpy(m)
    s2 = f"{r}x{c} f64"
    case("reductions", "sum(axis=0)", lambda: M.sum(axis=0), lambda: m.sum(axis=0), size=s2)
    case("reductions", "sum(axis=1)", lambda: M.sum(axis=1), lambda: m.sum(axis=1), size=s2)
    case("reductions", "std(axis=0)", lambda: M.std(axis=0), lambda: m.std(axis=0, ddof=1), size=s2)

    def np_softmax():
        e = np.exp(m - m.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    case("reductions", "softmax (rows)", lambda: M.softmax(), np_softmax, size=s2)


def suite_sorting():
    n = sz(5_000_000)
    x = RNG.standard_normal(n)
    A = rm.Array.from_numpy(x)
    s = f"{n:,} f64"
    case("sorting", "sort", lambda: A.sort(), lambda: np.sort(x), size=s)
    case("sorting", "median", lambda: A.median(), lambda: np.median(x), size=s)
    case("sorting", "percentile(95)", lambda: A.percentile(95.0), lambda: np.percentile(x, 95.0), size=s)
    k = 100
    case("sorting", "topk(100)", lambda: A.topk(k),
         lambda: np.sort(np.partition(x, -k)[-k:])[::-1], size=s,
         cmp=lambda a, b: relerr(np.sort(to_np(a[0]).ravel())[::-1], b),
         note="NumPy: partition, then sort the k largest (values only; rmath also returns indices)")
    ints = RNG.integers(0, 1000, size=n).astype(np.float64)
    AI = rm.Array.from_numpy(ints)
    case("sorting", "unique (1000 distinct)", lambda: AI.unique(), lambda: np.unique(ints), size=s)


def suite_masks():
    n = sz(10_000_000)
    x = RNG.standard_normal(n)
    A = rm.Array.from_numpy(x)
    V = rm.Vector.from_numpy(x)
    s = f"{n:,} f64"
    case("masks", "x > 0.5  (mask)", lambda: A.gt(0.5), lambda: x > 0.5, size=s,
         cmp=lambda a, b: float(abs(int(np.count_nonzero(to_np(a))) - int(b.sum()))) / n)
    mk = A.gt(0.5)
    mnp = x > 0.5
    case("masks", "where(mask, x, 0)", lambda: A.where_bool(mk, 0.0), lambda: np.where(mnp, x, 0.0), size=s)
    case("masks", "x[x > 0.5]  (filter)", lambda: V.filter_gt(0.5), lambda: x[x > 0.5], size=s)
    case("masks", "nonzero(x > 0.5)", lambda: mk.nonzero(), lambda: np.nonzero(mnp)[0], size=s,
         cmp=lambda a, b: 0.0 if int(np.size(to_np(a))) == int(b.size) else 1.0)


def suite_random():
    n = sz(10_000_000)
    gen = np.random.default_rng(1)
    s = f"{n:,} f64"
    stat = lambda a: [a.mean(), a.std()]  # noqa: E731
    case("random", "randn", lambda: ra.randn(n), lambda: gen.standard_normal(n), size=s,
         cmp=lambda a, b: max(abs(float(to_np(a).mean())), abs(float(to_np(a).std()) - 1.0)) , tol=0.01,
         note="different generators: checks that the sample is ~N(0,1), not bitwise equality")
    case("random", "uniform [0,1)", lambda: ra.rand(n), lambda: gen.random(n), size=s,
         cmp=lambda a, b: abs(float(to_np(a).mean()) - 0.5), tol=0.01,
         note="different generators: checks the sample mean is ~0.5")
    case("random", "permutation", lambda: ra.permutation(n // 2), lambda: gen.permutation(n // 2), size=f"{n // 2:,}",
         cmp=lambda a, b: 0.0 if len(np.unique(to_np(a))) == n // 2 else 1.0,
         note="checks the result is a true permutation")


def suite_matmul_linalg():
    n = max(32, int(1024 * SCALE ** (1 / 3)))
    a = RNG.standard_normal((n, n))
    b = RNG.standard_normal((n, n))
    A, B = rm.Array.from_numpy(a), rm.Array.from_numpy(b)
    s = f"{n}x{n} f64"
    case("matmul", f"matmul {n}", lambda: A.matmul(B), lambda: a @ b, size=s, tol=1e-9,
         note="NumPy calls multi-threaded OpenBLAS")
    n2 = max(32, int(2048 * SCALE ** (1 / 3)))
    a2 = RNG.standard_normal((n2, n2))
    b2 = RNG.standard_normal((n2, n2))
    A2, B2 = rm.Array.from_numpy(a2), rm.Array.from_numpy(b2)
    case("matmul", f"matmul {n2}", lambda: A2.matmul(B2), lambda: a2 @ b2, size=f"{n2}x{n2} f64", tol=1e-9,
         note="NumPy calls multi-threaded OpenBLAS")

    m = max(32, int(1000 * SCALE ** (1 / 3)))
    g = RNG.standard_normal((m, m))
    well = g + m * np.eye(m)  # diagonally dominant: well conditioned
    spd = g @ g.T + m * np.eye(m)
    rhs = RNG.standard_normal((m, 8))
    W, S, R = rm.Array.from_numpy(well), rm.Array.from_numpy(spd), rm.Array.from_numpy(rhs)
    s = f"{m}x{m} f64"
    case("linalg", "solve (8 rhs)", lambda: rm.linalg.solve(W, R), lambda: np.linalg.solve(well, rhs), size=s, tol=1e-8)
    case("linalg", "inv", lambda: rm.linalg.inv(W), lambda: np.linalg.inv(well), size=s, tol=1e-8)
    case("linalg", "cholesky", lambda: rm.linalg.cholesky(S), lambda: np.linalg.cholesky(spd), size=s, tol=1e-8)
    case("linalg", "slogdet", lambda: rm.linalg.slogdet(W), lambda: np.linalg.slogdet(well), size=s,
         cmp=lambda a, b: abs(float(a[1]) - float(b[1])) / abs(float(b[1])), tol=1e-8,
         note="log|det| compared")
    q = max(32, int(600 * SCALE ** (1 / 3)))
    t = RNG.standard_normal((q, q))
    T = rm.Array.from_numpy(t)
    s = f"{q}x{q} f64"

    def qr_check(o, ref):
        qm, rmm = (to_np(i) for i in o)
        return relerr(qm @ rmm, t)

    case("linalg", "qr", lambda: rm.linalg.qr(T), lambda: np.linalg.qr(t), size=s, cmp=qr_check, tol=1e-8,
         note="checks Q@R reconstructs the input")
    case("linalg", "svd", lambda: rm.linalg.svd(T), lambda: np.linalg.svd(t), size=s,
         cmp=lambda a, b: relerr(np.sort(to_np(a[1]).ravel())[::-1], b[1]), tol=1e-8,
         note="checks singular values")
    sym = (t + t.T) / 2
    SY = rm.Array.from_numpy(sym)
    case("linalg", "eigh", lambda: rm.linalg.eigh(SY), lambda: np.linalg.eigh(sym), size=s,
         cmp=lambda a, b: relerr(np.sort(to_np(a[0]).ravel()), np.sort(b[0])), tol=1e-8,
         note="checks eigenvalues")


def suite_stats():
    n = sz(5_000_000)
    x = RNG.standard_normal(n)
    y = 2.5 * x + RNG.standard_normal(n)
    VX, VY = rm.Vector.from_numpy(x), rm.Vector.from_numpy(y)
    s = f"{n:,} f64"
    case("stats", "pearson correlation", lambda: rm.stats.correlation(VX, VY),
         lambda: np.corrcoef(x, y)[0, 1], size=s)
    case("stats", "linear regression", lambda: rm.stats.linear_regression(VX, VY),
         lambda: scipy.stats.linregress(x, y), size=s, ref_name="scipy",
         cmp=lambda a, b: max(abs(a["slope"] - b.slope), abs(a["intercept"] - b.intercept)))
    case("stats", "t-test (Welch)", lambda: rm.stats.t_test_independent(VX, VY),
         lambda: scipy.stats.ttest_ind(x, y, equal_var=False), size=s, ref_name="scipy",
         cmp=lambda a, b: abs(float(a[0]) - float(b.statistic)) / max(abs(float(b.statistic)), 1e-300), tol=1e-6,
         note="statistic compared; test variant (Welch) confirmed against SciPy")
    case("stats", "skewness", lambda: rm.stats.skewness(VX), lambda: scipy.stats.skew(x, bias=False), size=s, ref_name="scipy", tol=1e-6,
         note="rmath returns the bias-corrected sample skewness")
    case("stats", "kurtosis", lambda: rm.stats.kurtosis(VX), lambda: scipy.stats.kurtosis(x, bias=False), size=s, ref_name="scipy", tol=1e-6)
    feats = 16
    cols = sz(1_000_000)
    d = RNG.standard_normal((feats, cols))
    d[1] += 0.5 * d[0]
    D = rm.Array.from_numpy(d)
    case("stats", f"correlation matrix ({feats} vars)", lambda: rm.stats.correlation_matrix(D),
         lambda: np.corrcoef(d), size=f"{feats} x {cols:,}", tol=1e-8)
    DT = rm.Array.from_numpy(np.ascontiguousarray(d.T))  # Array.covariance treats COLUMNS as variables
    case("stats", f"covariance ({feats} vars)", lambda: DT.covariance(), lambda: np.cov(d), size=f"{cols:,} x {feats}", tol=1e-8,
         note="Array.covariance expects variables in columns")


def suite_vector():
    """Vector vs a NumPy 1-D array and vs a plain Python list of floats."""
    n = sz(1_000_000)
    x = RNG.standard_normal(n)
    lst = x.tolist()
    V = rm.Vector.from_numpy(x)
    s = f"{n:,} f64"
    case("vector", "sin  vs numpy", lambda: V.sin(), lambda: np.sin(x), size=s)
    case("vector", "sin  vs python list", lambda: V.sin(), lambda: [math.sin(v) for v in lst], size=s, ref_name="python")
    case("vector", "sum  vs python sum()", lambda: V.sum(), lambda: sum(lst), size=s, ref_name="python", tol=1e-6)
    case("vector", "mean+std  vs statistics", lambda: (V.mean(), V.std_dev()),
         lambda: (statistics.fmean(lst), statistics.stdev(lst)), size=s, ref_name="python",
         cmp=lambda a, b: max(abs(a[0] - b[0]), abs(a[1] - b[1])), tol=1e-6)
    case("vector", "sort  vs sorted()", lambda: V.sort(), lambda: sorted(lst), size=s, ref_name="python")
    case("vector", "dot  vs sum(a*b)", lambda: V.dot(V), lambda: sum(v * v for v in lst), size=s, ref_name="python", tol=1e-6)
    case("vector", "dot  vs numpy", lambda: V.dot(V), lambda: float(np.dot(x, x)), size=s)
    case("vector", "cumulative sum  vs numpy", lambda: V.cumulative_sum(), lambda: np.cumsum(x), size=s, tol=1e-6)
    case("vector", "construct from list  vs numpy.array", lambda: rm.Vector(lst), lambda: np.array(lst), size=s,
         cmp=lambda a, b: relerr(to_np(a), b), note="cost of building the container from a Python list")


def suite_interop():
    n = sz(10_000_000)
    x = RNG.standard_normal(n)
    A = rm.Array.from_numpy(x)
    s = f"{n:,} f64"
    case("interop", "numpy -> rmath Array", lambda: rm.Array.from_numpy(x), lambda: x.copy(), size=s,
         cmp=lambda a, b: relerr(to_np(a), b), note="reference is a plain NumPy copy of the same data")
    case("interop", "rmath Array -> numpy", lambda: A.to_numpy(), lambda: x.copy(), size=s,
         cmp=lambda a, b: relerr(to_np(a), b), note="reference is a plain NumPy copy of the same data")


def _pipeline_rm(Vx):
    m, sd = Vx.mean(), Vx.std_dev()
    z = (Vx - m) / sd
    kept = z.filter_gt(-3.0).filter_lt(3.0)
    f1 = kept.tanh()
    f2 = kept * kept
    e = f1 * f2 + kept
    return (e.mean(), e.std_dev(), rm.stats.correlation(f1, f2), e.percentile(95.0), float(len(kept)))


def _pipeline_np(x):
    z = (x - x.mean()) / x.std(ddof=1)
    kept = z[(z > -3.0) & (z < 3.0)]
    f1 = np.tanh(kept)
    f2 = kept * kept
    e = f1 * f2 + kept
    return (e.mean(), e.std(ddof=1), np.corrcoef(f1, f2)[0, 1], np.percentile(e, 95.0), float(kept.size))


def suite_pipeline():
    n = sz(5_000_000)
    x = np.cumsum(RNG.standard_normal(n)) * 0.01 + RNG.standard_normal(n)
    V = rm.Vector.from_numpy(x)
    s = f"{n:,} rows"

    def chk(a, b):
        return max(abs(float(p) - float(q)) / max(abs(float(q)), 1e-12) for p, q in zip(a, b))

    case("pipeline", "standardise > filter > features > stats", lambda: _pipeline_rm(V), lambda: _pipeline_np(x),
         size=s, cmp=chk, tol=1e-6, note="7 chained steps; see the benchmark page for the exact pipeline")


# --------------------------------------------------------------------------- accuracy
def accuracy():
    """Error against an exactly rounded reference (math.fsum)."""
    out = []
    n = sz(10_000_000)
    base = RNG.standard_normal(n)
    cases = {
        "sum, values ~ N(0,1)": base,
        "sum, 1e8 + N(0,1)  (large offset)": 1e8 + base,
        "sum, alternating +-1e12 with 1.0 tail": np.concatenate([np.tile([1e12, -1e12], n // 2), np.ones(1000)]),
    }
    for name, arr in cases.items():
        exact = math.fsum(arr.tolist())
        got_rm = rm.Vector.from_numpy(arr).sum()
        got_np = float(arr.sum())
        scale = max(abs(exact), float(np.max(np.abs(arr))), 1.0)
        out.append({"case": name, "exact": exact, "rmath": got_rm, "numpy": got_np,
                    "rmath_abs_err": abs(got_rm - exact), "numpy_abs_err": abs(got_np - exact), "scale": scale})
    arr = 1e9 + RNG.standard_normal(sz(5_000_000))
    mean = math.fsum(arr.tolist()) / arr.size
    exact_var = math.fsum(((arr - mean) ** 2).tolist()) / (arr.size - 1)
    out.append({"case": "variance, 1e9 + N(0,1)  (catastrophic cancellation for naive formulas)",
                "exact": exact_var, "rmath": rm.Vector.from_numpy(arr).variance(), "numpy": float(arr.var(ddof=1)),
                "rmath_abs_err": abs(rm.Vector.from_numpy(arr).variance() - exact_var),
                "numpy_abs_err": abs(float(arr.var(ddof=1)) - exact_var), "scale": exact_var})
    return out


# --------------------------------------------------------------------------- memory
def memory():
    """Peak resident memory of the pipeline, one fresh process per library.

    The input is written to a .npy file first and loaded by the child, so the child's
    high-water mark is not inflated by building the data; `before` is measured after the
    input is loaded (and converted to a Vector for rmath), `peak` after the pipeline.
    """
    import subprocess
    import tempfile
    n = sz(5_000_000)
    x = np.cumsum(RNG.standard_normal(n)) * 0.01 + RNG.standard_normal(n)
    code = r"""
import sys, numpy as np
x = np.load(sys.argv[2])
which = sys.argv[1]
if which == "rmath":
    import rmath as rm
    V = rm.Vector.from_numpy(x)
    del x
def rss():
    # peak resident memory of this process so far, in MB
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (f, ctypes.c_size_t) for f in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return pmc.PeakWorkingSetSize / 2**20
    if sys.platform.startswith("linux"):
        # VmHWM starts afresh in this process; ru_maxrss would carry over the parent's peak
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM"):
                return int(line.split()[1]) / 1024
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 1024
base = rss()
if which == "rmath":
    m, sd = V.mean(), V.std_dev()
    z = (V - m) / sd
    kept = z.filter_gt(-3.0).filter_lt(3.0)
    f1 = kept.tanh(); f2 = kept * kept
    e = f1 * f2 + kept
    _ = (e.mean(), e.std_dev(), e.percentile(95.0))
else:
    z = (x - x.mean()) / x.std(ddof=1)
    kept = z[(z > -3.0) & (z < 3.0)]
    f1 = np.tanh(kept); f2 = kept * kept
    e = f1 * f2 + kept
    _ = (e.mean(), e.std(ddof=1), np.percentile(e, 95.0))
print(base, rss())
"""
    res = {"rows": n}
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "x.npy")
        np.save(path, x)
        for which in ("rmath", "numpy"):
            o = subprocess.run([sys.executable, "-c", code, which, path], capture_output=True, text=True, cwd=td)
            try:
                base, peak = (float(v) for v in o.stdout.split())
                res[which] = {"before_mb": round(base), "peak_mb": round(peak), "extra_mb": round(peak - base)}
            except Exception:
                res[which] = {"error": (o.stderr or o.stdout)[-200:]}
            print(f"  {which}: {res[which]}", flush=True)
    return res


# --------------------------------------------------------------------------- main
def machine():
    cpu = "unknown"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        cpu = platform.processor() or "unknown"
    try:
        mem_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError, AttributeError):
        mem_gb = None
    blas = "unknown"
    try:
        cfg = np.show_config(mode="dicts")
        blas = f"{cfg['Build Dependencies']['blas']['name']} {cfg['Build Dependencies']['blas'].get('version', '')}".strip()
    except Exception:
        pass
    return {
        "cpu": cpu, "logical_cpus": os.cpu_count(), "memory_gb": mem_gb,
        "os": f"{platform.system()} {platform.release()}", "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "numpy_blas": blas,
        "rmath": getattr(rm, "__version__", "0.2.0"),
        "threads_pinned": args.threads or "default",
        "scale": SCALE,
    }


SUITES = [
    ("elementwise", suite_elementwise), ("reductions", suite_reductions), ("sorting", suite_sorting),
    ("masks", suite_masks), ("random", suite_random), ("matmul_linalg", suite_matmul_linalg),
    ("stats", suite_stats), ("vector", suite_vector), ("interop", suite_interop), ("pipeline", suite_pipeline),
]

if __name__ == "__main__":
    info = machine()
    print(json.dumps(info, indent=1), flush=True)
    t0 = time.perf_counter()
    for name, fn in SUITES:
        if want(name):
            print(f"== {name}", flush=True)
            fn()
            gc.collect()
    extra = {}
    if want("accuracy"):
        print("== accuracy", flush=True)
        extra["accuracy"] = accuracy()
    if want("memory"):
        print("== memory", flush=True)
        extra["memory"] = memory()
    payload = {"machine": info, "results": RESULTS, **extra, "wall_seconds": time.perf_counter() - t0}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
    bad = [r for r in RESULTS if "error" in r or not r.get("agrees", True)]
    print(f"\n{len(RESULTS)} cases, {len(bad)} with errors or mismatches; wall {payload['wall_seconds']:.0f}s -> {args.out}")
