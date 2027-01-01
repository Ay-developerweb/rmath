"""
rmath vs NumPy — FAIR unified pipeline benchmark.

Fixes the fairness problems in the two-script setup:
  * Identical input data  — one seeded RNG generates the arrays ONCE; both
    sides consume the SAME numpy buffers (rmath ingests via Vector(np) which
    is a native memcpy; NumPy uses them directly).
  * Equivalent operations — every stage computes the same mathematical result
    on both sides (slope+intercept+R^2 for the regression stage, a single
    Pearson coefficient for correlation, identical clip bounds).
  * Warm-up + trials      — each compute stage is warmed up, then timed over
    many trials; we report the MEDIAN (robust to outliers).
  * Separate setup costs  — data ingest (np -> Vector conversion) is timed
    apart from pure compute, so it never contaminates stage timings.
  * Correctness checks    — after timing, every stage's rmath output is
    compared against NumPy's (np.allclose) before any speed number is
    trusted.
  * Environment info      — Python/NumPy/rmath versions, OS, CPU, threads.
  * Memory (optional)     — --mem runs each side in a FRESH subprocess and
    reports peak RSS (psutil), not in-process deltas.

Usage:
    python pipeline_fair.py [--n 5000000] [--trials 15] [--warmup 3] [--mem]
"""
import argparse
import os
import platform
import statistics
import sys
import time

import numpy as np
import psutil

import rmath as rm
import rmath.stats as rs


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
def env_info():
    import rmath as _rm
    proc = psutil.Process()
    try:
        cpu = platform.processor() or platform.machine()
    except Exception:
        cpu = "?"
    info = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "rmath": getattr(_rm, "__version__", "unknown"),
        "os": f"{platform.system()} {platform.release()}",
        "cpu": cpu,
        "cores_physical": psutil.cpu_count(logical=False),
        "cores_logical": psutil.cpu_count(logical=True),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "(unset)"),
        "RAYON_NUM_THREADS": os.environ.get("RAYON_NUM_THREADS", "(unset)"),
    }
    return info


# ---------------------------------------------------------------------------
# Timing helper: warm-up + trials -> median
# ---------------------------------------------------------------------------
def time_fn(fn, warmup, trials):
    """Run fn() `warmup` times (untimed), then `trials` times; return (median_s, fn_result)."""
    for _ in range(warmup):
        fn()
    times = []
    result = None
    for _ in range(trials):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), result


# ---------------------------------------------------------------------------
# Data generation (shared — identical for both sides)
# ---------------------------------------------------------------------------
def generate_data(n, seed=12345):
    """Generate all pipeline arrays ONCE with a fixed seed. Returns float64 numpy arrays."""
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 70, n).astype(np.float64)
    income = rng.normal(50000, 15000, n)
    spending = rng.normal(2000, 800, n)
    score = (0.3 * income + 0.7 * spending - 0.2 * age
             + rng.normal(0, 5000, n))
    return {"age": age, "income": income, "spending": spending, "score": score}


# ---------------------------------------------------------------------------
# Stage implementations — NumPy side
# ---------------------------------------------------------------------------
def np_stage2_clean(d):
    income = np.clip(d["income"], 0, 1_000_000)
    spending = np.clip(d["spending"], 0, 1_000_000)
    mask = (income < 150000) & (spending < 10000)
    return {
        "age": d["age"][mask],
        "income": income[mask],
        "spending": spending[mask],
        "score": d["score"][mask],
    }


def np_stage3_features(d):
    spend_ratio = d["spending"] / (d["income"] + 1.0)
    wealth_index = d["income"] * 0.6 + d["spending"] * 0.4
    return {"spend_ratio": spend_ratio, "wealth_index": wealth_index}


def np_stage4_stats(d):
    out = {}
    for k in ("income", "spending", "score"):
        a = d[k]
        # ddof=1 -> SAMPLE std, matching rmath's std_dev (which divides by n-1).
        # Without this the two sides compute different quantities
        # (population vs sample) and would never agree.
        out[k] = (float(a.mean()), float(a.std(ddof=1)), float(a.min()), float(a.max()))
    return out


def np_pearson(x, y):
    mx, my = x.mean(), y.mean()
    dx, dy = x - mx, y - my
    return float(np.dot(dx, dy) / np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))


def np_stage5_corr(d):
    return {
        "income": np_pearson(d["income"], d["score"]),
        "spending": np_pearson(d["spending"], d["score"]),
        "age": np_pearson(d["age"], d["score"]),
    }


def np_stage6_segment(d):
    bins = np.digitize(d["age"], [25, 35, 50])
    groups = {}
    for g in range(4):
        m = bins == g
        if np.any(m):
            groups[g] = (
                float(d["income"][m].mean()),
                float(d["spending"][m].mean()),
                float(d["score"][m].mean()),
            )
    return groups


def np_stage7_regression(d):
    """OLS slope + intercept + R^2 (matches rmath.stats.linear_regression output)."""
    x, y = d["income"], d["score"]
    mx, my = x.mean(), y.mean()
    dx, dy = x - mx, y - my
    ss_xx = float(np.dot(dx, dx))
    ss_yy = float(np.dot(dy, dy))
    ss_xy = float(np.dot(dx, dy))
    slope = ss_xy / ss_xx
    intercept = my - slope * mx
    ss_res = float(np.dot(dy - slope * dx, dy - slope * dx))
    r_sq = 1.0 - ss_res / ss_yy
    return {"slope": slope, "intercept": intercept, "r_squared": r_sq}


# ---------------------------------------------------------------------------
# Stage implementations — rmath side (ingest once, then operate on Vectors)
# ---------------------------------------------------------------------------
def ingest_rmath(d):
    """Convert shared numpy arrays -> rmath Vectors (timed separately as setup)."""
    return {k: rm.Vector(v) for k, v in d.items()}


def rm_stage2_clean(d):
    income = d["income"].clamp(0, 1_000_000)
    spending = d["spending"].clamp(0, 1_000_000)
    age, income, spending, score = rm.Vector.multi_filter_where(
        [d["age"], income, spending, d["score"]],
        [(income, "lt", 150000), (spending, "lt", 10000)],
    )
    return {"age": age, "income": income, "spending": spending, "score": score}


def rm_stage3_features(d):
    spend_ratio = d["spending"] / (d["income"] + 1.0)
    wealth_index = (d["income"] * 0.6) + (d["spending"] * 0.4)
    return {"spend_ratio": spend_ratio, "wealth_index": wealth_index}


def rm_stage4_stats(d):
    out = {}
    for k in ("income", "spending", "score"):
        v = d[k]
        out[k] = (float(v.mean()), float(v.std_dev()), float(v.min()), float(v.max()))
    return out


def rm_stage5_corr(d):
    return {
        "income": float(rs.correlation(d["income"], d["score"])),
        "spending": float(rs.correlation(d["spending"], d["score"])),
        "age": float(rs.correlation(d["age"], d["score"])),
    }


def rm_stage6_segment(d):
    # Mirror np.digitize(age, [25, 35, 50]) EXACTLY:
    #   group0: age < 25          -> lt 25
    #   group1: 25 <= age < 35    -> ge 25 AND lt 35
    #   group2: 35 <= age < 50    -> ge 35 AND lt 50
    #   group3: age >= 50         -> ge 50
    # (the previous le/gt form used inclusive upper bounds, which disagreed
    #  with np.digitize at the 25/35/50 boundaries and made group means differ)
    conds_by_group = [
        [(d["age"], "lt", 25.0)],
        [(d["age"], "ge", 25.0), (d["age"], "lt", 35.0)],
        [(d["age"], "ge", 35.0), (d["age"], "lt", 50.0)],
        [(d["age"], "ge", 50.0)],
    ]
    groups = {}
    for g, conds in enumerate(conds_by_group):
        gi = d["income"].filter_where(conds)
        if gi.size > 0:
            gs = d["spending"].filter_where(conds)
            gsc = d["score"].filter_where(conds)
            groups[g] = (float(gi.mean()), float(gs.mean()), float(gsc.mean()))
    return groups


def rm_stage7_regression(d):
    res = rs.linear_regression(d["income"], d["score"])
    return {"slope": res["slope"], "intercept": res["intercept"], "r_squared": res["r_squared"]}


# ---------------------------------------------------------------------------
# Correctness comparison
# ---------------------------------------------------------------------------
def _close(a, b, tol=1e-6):
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False, f"key mismatch {sorted(a.keys())} vs {sorted(b.keys())}"
        for k in a:
            ok, msg = _close(a[k], b[k], tol)
            if not ok:
                return False, f"{k}: {msg}"
        return True, ""
    if isinstance(a, (tuple, list)):
        for i, (ai, bi) in enumerate(zip(a, b)):
            if not np.allclose(ai, bi, rtol=tol, atol=tol):
                return False, f"idx {i}: {ai} vs {bi}"
        return True, ""
    if not np.allclose(a, b, rtol=tol, atol=tol):
        return False, f"{a} vs {b} (diff {abs(a-b):.3e})"
    return True, ""


def check(name, rm_out, np_out):
    ok, msg = _close(rm_out, np_out)
    status = "OK " if ok else "FAIL"
    print(f"  [{status}] {name}" + ("" if ok else f"  -> {msg}"))
    return ok


# ---------------------------------------------------------------------------
# Memory: peak RSS in a fresh subprocess
# ---------------------------------------------------------------------------
def _mem_worker(side, n, seed):
    import threading

    proc = psutil.Process()
    peak = [proc.memory_info().rss]
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss)
            time.sleep(0.002)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()

    d = generate_data(n, seed)
    if side == "rmath":
        v = ingest_rmath(d)
        del d  # rmath has its own copy; NumPy's side holds the data only once
        c = rm_stage2_clean(v)
        rm_stage3_features(c)
        rm_stage4_stats(c)
        rm_stage5_corr(c)
        rm_stage6_segment(c)
        rm_stage7_regression(c)
    else:
        c = np_stage2_clean(d)
        np_stage3_features(c)
        np_stage4_stats(c)
        np_stage5_corr(c)
        np_stage6_segment(c)
        np_stage7_regression(c)

    stop.set()
    th.join(timeout=1)
    peak_mb = peak[0] / (1024 ** 2)
    print(f"PEAK_RSS_MB {side} {peak_mb:.2f}")


def run_mem_subprocess(side, n, seed):
    import subprocess
    cmd = [sys.executable, "-X", "utf8", os.path.abspath(__file__),
           "--_mem_worker", side, "--n", str(n), "--seed", str(seed)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith("PEAK_RSS_MB"):
            return float(line.split()[2])
    print(f"  (mem worker {side} stderr: {r.stderr.strip()[:300]})")
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5_000_000)
    ap.add_argument("--trials", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--mem", action="store_true", help="measure peak RSS in fresh subprocesses")
    ap.add_argument("--_mem_worker", choices=["numpy", "rmath"], help=argparse.SUPPRESS)
    ap.add_argument("--_mem_seed", type=int, default=12345, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args._mem_worker:
        _mem_worker(args._mem_worker, args.n, args.seed)
        return

    N, WARM, TRIALS, SEED = args.n, args.warmup, args.trials, args.seed

    print("=" * 72)
    print("ENVIRONMENT")
    print("=" * 72)
    for k, v in env_info().items():
        print(f"  {k:<20} {v}")
    print(f"  {'N':<20} {N:,}")
    print(f"  {'warmup/trials':<20} {WARM}/{TRIALS}  (median reported)")
    print(f"  {'seed':<20} {SEED}  (identical data for both sides)")

    # ---- shared data generation (identical for both) ----
    print("\n" + "=" * 72)
    print("SETUP (not part of stage comparison)")
    print("=" * 72)
    d_np = generate_data(N, SEED)
    t_ingest, d_rm = time_fn(lambda: ingest_rmath(d_np), warmup=1, trials=5)
    print(f"  data generation (numpy, shared) : one-shot, reused by both sides")
    print(f"  ingest np->Vector (rmath only)  : {t_ingest*1000:.3f} ms  "
          f"(conversion cost, timed separately from compute)")

    # ---- stage 2 (clean) consumes RAW data; stages 3-7 consume CLEANED data ----
    # Clean once to get the filtered working set used by later stages.
    np_clean = np_stage2_clean(d_np)
    rm_clean = rm_stage2_clean(d_rm)

    stages = [
        # (name, numpy_fn, rmath_fn, numpy_input, rmath_input)
        ("2  cleaning",        np_stage2_clean,  rm_stage2_clean,  d_np,      d_rm),
        ("3  features",        np_stage3_features, rm_stage3_features, np_clean, rm_clean),
        ("4  descriptive stats", np_stage4_stats, rm_stage4_stats,  np_clean, rm_clean),
        ("5  correlation",     np_stage5_corr,   rm_stage5_corr,   np_clean, rm_clean),
        ("6  segmentation",    np_stage6_segment, rm_stage6_segment, np_clean, rm_clean),
        ("7  linear signal",   np_stage7_regression, rm_stage7_regression, np_clean, rm_clean),
    ]

    print("\n" + "=" * 72)
    print("PER-STAGE TIMING (median of trials) + CORRECTNESS")
    print("=" * 72)
    print(f"  {'stage':<22} {'rmath(ms)':>10} {'numpy(ms)':>10} {'ratio':>8}  winner")
    print("  " + "-" * 68)

    totals = {"rmath": 0.0, "numpy": 0.0}
    all_ok = True
    for name, nfun, rfun, nin, rin in stages:
        # correctness first — never trust a speed number on wrong output
        rm_out = rfun(rin)
        np_out = nfun(nin)
        ok = check(name.strip(), rm_out, np_out)
        all_ok &= ok

        t_rm, _ = time_fn(lambda: rfun(rin), WARM, TRIALS)
        t_np, _ = time_fn(lambda: nfun(nin), WARM, TRIALS)
        totals["rmath"] += t_rm
        totals["numpy"] += t_np

        ratio = t_np / t_rm if t_rm > 0 else float("inf")
        winner = "rmath" if t_rm < t_np else ("numpy" if t_np < t_rm else "tie")
        mark = "*" if ratio < 1.0 else ""
        print(f"  {name:<22} {t_rm*1000:>10.3f} {t_np*1000:>10.3f} {ratio:>7.2f}x {mark} {winner}")

    print("  " + "-" * 68)
    tot_ratio = totals["numpy"] / totals["rmath"] if totals["rmath"] > 0 else float("inf")
    print(f"  {'TOTAL (compute)':<22} {totals['rmath']*1000:>10.3f} {totals['numpy']*1000:>10.3f} "
          f"{tot_ratio:>7.2f}x  {'rmath' if totals['rmath'] < totals['numpy'] else 'numpy'}")
    print(f"\n  correctness: {'ALL PASS' if all_ok else 'FAILURES PRESENT — do not trust timings'}")

    # ---- optional peak-RSS memory in fresh subprocesses ----
    if args.mem:
        print("\n" + "=" * 72)
        print("MEMORY (peak RSS, fresh subprocess per side)")
        print("=" * 72)
        peak_rm = run_mem_subprocess("rmath", N, SEED)
        peak_np = run_mem_subprocess("numpy", N, SEED)
        if peak_rm is not None and peak_np is not None:
            print(f"  rmath peak RSS : {peak_rm:.2f} MB")
            print(f"  numpy peak RSS : {peak_np:.2f} MB")
            print(f"  lower          : {'rmath' if peak_rm < peak_np else 'numpy'}")

    print("\nNote: '*' marks stages where NumPy is faster (rmath loses that stage).")
    print("      Speedup = numpy_time / rmath_time (>1 => rmath faster).")


if __name__ == "__main__":
    main()
