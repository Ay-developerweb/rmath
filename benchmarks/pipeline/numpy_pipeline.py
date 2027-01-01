"""
rmath vs NumPy — Full Data Pipeline Benchmark (NumPy side)

Benchmarks a 7-stage financial analytics pipeline on 5 million rows.
Run alongside rmath_pipeline.py to compare results.

Requirements:
    pip install numpy psutil

Usage:
    python numpy_pipeline.py
"""
import numpy as np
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


# =====================================
# 1. DATA GENERATION
# =====================================
t0, m0 = time.perf_counter(), mem()

N = 5_000_000

# features
# age: cast to float64 to match rmath's Vector (float64) so all downstream
# numeric stages (cleaning, features, stats, correlation, segmentation,
# regression) operate on identical dtypes. randint alone returns int32.
age = np.random.randint(18, 70, N).astype(np.float64)
income = np.random.normal(50000, 15000, N)
spending = np.random.normal(2000, 800, N)

# introduce relationship
score = 0.3 * income + 0.7 * spending - 0.2 * age + np.random.normal(0, 5000, N)

log("Data Generation", t0, m0)


# =====================================
# 2. DATA CLEANING
# =====================================
t0, m0 = time.perf_counter(), mem()

# clip unrealistic values (match rmath clamp(0, 1_000_000) bounds)
income = np.clip(income, 0, 1_000_000)
spending = np.clip(spending, 0, 1_000_000)

# remove outliers (z-score approx)
mask = (income < 150000) & (spending < 10000)

age = age[mask]
income = income[mask]
spending = spending[mask]
score = score[mask]

log("Cleaning", t0, m0)


# =====================================
# 3. FEATURE ENGINEERING
# =====================================
t0, m0 = time.perf_counter(), mem()

# ratio + interaction features
spend_ratio = spending / (income + 1)
wealth_index = income * 0.6 + spending * 0.4

log("Feature Engineering", t0, m0)


# =====================================
# 4. DESCRIPTIVE STATS
# =====================================
t0, m0 = time.perf_counter(), mem()

def stats(name, arr):
    print(f"{name}: mean={np.mean(arr):.2f}, std={np.std(arr, ddof=1):.2f}, min={np.min(arr):.2f}, max={np.max(arr):.2f}")

stats("income", income)
stats("spending", spending)
stats("score", score)

log("Descriptive Stats", t0, m0)


# =====================================
# 5. CORRELATION ANALYSIS
# =====================================
t0, m0 = time.perf_counter(), mem()

# Lean single-scalar Pearson (matches rmath.stats.correlation).
# np.corrcoef builds the full 2x2 matrix + validation overhead, which is
# more work than a single coefficient — that would unfairly penalize NumPy.
def pearson(x, y):
    mx, my = x.mean(), y.mean()
    dx, dy = x - mx, y - my
    return float(np.dot(dx, dy) / np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))

corr_income = pearson(income, score)
corr_spending = pearson(spending, score)
corr_age = pearson(age, score)

print("\nCorrelations:")
print(f"income vs score: {corr_income:.4f}")
print(f"spending vs score: {corr_spending:.4f}")
print(f"age vs score: {corr_age:.4f}")

log("Correlation", t0, m0)


# =====================================
# 6. GROUPED ANALYSIS (SEGMENTATION)
# =====================================
t0, m0 = time.perf_counter(), mem()

# segment by age group
bins = np.digitize(age, [25, 35, 50], right=True)  # same edges as the rmath script

for group in range(4):
    mask = bins == group
    if np.sum(mask) > 0:
        print(f"\nGroup {group}:")
        print("avg income:", np.mean(income[mask]))
        print("avg spending:", np.mean(spending[mask]))
        print("avg score:", np.mean(score[mask]))

log("Segmentation", t0, m0)


# =====================================
# 7. SIMPLE LINEAR SIGNAL (MANUAL)
# =====================================
t0, m0 = time.perf_counter(), mem()

# slope estimate (income -> score)
# Reuse centered arrays to avoid redundant passes. rmath.stats.linear_regression
# uses Welford (2 passes) + 1 covariance pass; this matches its pass count
# (2 mean passes + 1 centered-product pass) rather than the naive 7-pass form.
mx, my = income.mean(), score.mean()
dx, dy = income - mx, score - my
cov = np.dot(dx, dy) / dx.size
var = np.dot(dx, dx) / dx.size

beta = cov / var

print("\nLinear relationship (income -> score):", beta)

log("Linear Signal", t0, m0)
