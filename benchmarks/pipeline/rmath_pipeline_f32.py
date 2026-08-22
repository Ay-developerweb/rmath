"""
RMath F32 — Full Data Pipeline Benchmark

Benchmarks the same 7-stage financial analytics pipeline as rmath_pipeline.py,
but keeps the numerical vectors in float32 where possible.

Run alongside:
    python benchmarks/pipeline/rmath_pipeline.py
    python benchmarks/pipeline/numpy_pipeline.py

Usage:
    python benchmarks/pipeline/rmath_pipeline_f32.py
"""

import rmath as rm
import rmath.stats as rs
import time
import psutil
import os


process = psutil.Process(os.getpid())


def mem():
    return process.memory_info().rss / (1024 ** 2)


def log(step, t0, m0):
    print(f"\n--- {step} ---")
    print(f"Time: {time.perf_counter() - t0:.4f}s")
    print(f"Memory delta: {mem() - m0:.2f} MB")


def check_f32(name, v):
    """
    Verify that a vector is actually float32.
    """
    dtype = str(v.dtype)

    if dtype != "float32":
        raise RuntimeError(
            f"{name} is NOT float32! Got dtype={v.dtype}"
        )

    print(f"[F32 CHECK] {name}: {v.dtype}")


# =====================================
# 1. DATA GENERATION
# =====================================

t0, m0 = time.perf_counter(), mem()

N = 5_000_000

# -------------------------------------
# age
# -------------------------------------
# Generate with Array, then explicitly convert
# to float32 Vector.
age = rm.Vector(
    (rm.Array.rand_uniform(N) * 52 + 18).floor()
).astype("float32")

check_f32("age", age)


# -------------------------------------
# income
# -------------------------------------
# Normal.sample() may currently produce float64,
# so explicitly convert to float32.
income = rs.Normal(50000, 15000).sample(N).astype("float32")

check_f32("income", income)


# -------------------------------------
# spending
# -------------------------------------
spending = rs.Normal(2000, 800).sample(N).astype("float32")

check_f32("spending", spending)


# -------------------------------------
# score
# -------------------------------------
# Every operand is float32, so this should remain
# float32 throughout the arithmetic.
score = (
    (income * 0.3)
    + (spending * 0.7)
    - (age * 0.2)
    + rs.Normal(0, 5000).sample(N).astype("float32")
)

check_f32("score", score)


log("Data Generation", t0, m0)


# =====================================
# 2. DATA CLEANING
# =====================================

t0, m0 = time.perf_counter(), mem()

# Clip unrealistic values
income = income.clamp(0, 1_000_000)
spending = spending.clamp(0, 1_000_000)

check_f32("income after clamp", income)
check_f32("spending after clamp", spending)


# Single-pass multi-filter
age, income, spending, score = rm.Vector32.multi_filter_where(
    [age, income, spending, score],
    [
        (income, "lt", 150000),
        (spending, "lt", 10000),
    ],
)

check_f32("age after cleaning", age)
check_f32("income after cleaning", income)
check_f32("spending after cleaning", spending)
check_f32("score after cleaning", score)


log("Cleaning", t0, m0)


# =====================================
# 3. FEATURE ENGINEERING
# =====================================

t0, m0 = time.perf_counter(), mem()

# ratio + interaction features
spend_ratio = spending / (income + 1.0)
wealth_index = (income * 0.6) + (spending * 0.4)

check_f32("spend_ratio", spend_ratio)
check_f32("wealth_index", wealth_index)


log("Feature Engineering", t0, m0)


# =====================================
# 4. DESCRIPTIVE STATS
# =====================================

t0, m0 = time.perf_counter(), mem()


def stats(name, v):
    check_f32(name, v)

    print(
        f"{name}: "
        f"mean={v.mean():.2f}, "
        f"std={v.std_dev():.2f}, "
        f"min={v.min():.2f}, "
        f"max={v.max():.2f}"
    )


stats("income", income)
stats("spending", spending)
stats("score", score)


log("Descriptive Stats", t0, m0)


# =====================================
# 5. CORRELATION ANALYSIS
# =====================================

t0, m0 = time.perf_counter(), mem()

# Pearson correlation
corr_income = rs.correlation(income, score)
corr_spending = rs.correlation(spending, score)
corr_age = rs.correlation(age, score)

print("\nCorrelations:")
print(f"income vs score: {corr_income:.4f}")
print(f"spending vs score: {corr_spending:.4f}")
print(f"age vs score: {corr_age:.4f}")

log("Correlation", t0, m0)


# =====================================
# 6. GROUPED ANALYSIS (SEGMENTATION)
# =====================================

t0, m0 = time.perf_counter(), mem()

group_conditions = [
    [(age, "le", 25.0)],
    [(age, "gt", 25.0), (age, "le", 35.0)],
    [(age, "gt", 35.0), (age, "le", 50.0)],
    [(age, "gt", 50.0)],
]


for group, conds in enumerate(group_conditions):

    g_income = income.filter_where(conds)
    g_spending = spending.filter_where(conds)
    g_score = score.filter_where(conds)

    check_f32(f"group {group} income", g_income)
    check_f32(f"group {group} spending", g_spending)
    check_f32(f"group {group} score", g_score)

    if g_income.size > 0:
        print(f"\nGroup {group}:")
        print(f"avg income: {g_income.mean():.2f}")
        print(f"avg spending: {g_spending.mean():.2f}")
        print(f"avg score: {g_score.mean():.2f}")


log("Segmentation", t0, m0)


# =====================================
# 7. SIMPLE LINEAR SIGNAL
# =====================================

t0, m0 = time.perf_counter(), mem()

# Linear regression
res = rs.linear_regression(income, score)

print(
    f"\nLinear relationship (income -> score): "
    f"{res['slope']:.4f}"
)

log("Linear Signal", t0, m0)


# =====================================
# FINAL F32 VALIDATION
# =====================================

print("\n=====================================")
print("FINAL F32 VALIDATION")
print("=====================================")

check_f32("age", age)
check_f32("income", income)
check_f32("spending", spending)
check_f32("score", score)
check_f32("spend_ratio", spend_ratio)
check_f32("wealth_index", wealth_index)

print("\nPASS: Core pipeline vectors remain float32.")