"""CPU-only regression benchmark: distinct algorithms are reported separately.

This is informational; do not treat SGD vs direct least squares as equivalent.
"""
import json
import os
import statistics
import time
import tracemalloc
import numpy as np
from sklearn.linear_model import LinearRegression
from rmath.array import Array, Tensor, SGD

rng = np.random.default_rng(2026)
results = []
for n in (256, 2048):
    x = rng.normal(size=(n, 2)).astype(np.float64)
    y = x @ np.array([[3.0], [-2.0]]) + 0.5
    y = y.astype(np.float64)
    native_x, native_y = Array(x), Array(y)
    for name in ("rmath_sgd", "sklearn_ols"):
        timings = []
        errors = []
        peaks = []
        for repeat in range(5):
            tracemalloc.start()
            t0 = time.perf_counter_ns()
            if name == "rmath_sgd":
                tx, ty = Tensor(native_x), Tensor(native_y)
                w = Tensor.zeros(2, 1, requires_grad=True)
                b = Tensor.zeros(1, 1, requires_grad=True)
                opt = SGD([w, b], lr=0.05, momentum=0.0)
                for _ in range(100):
                    opt.zero_grad()
                    loss = ((tx.matmul(w) + b - ty) ** 2).mean()
                    loss.backward()
                    opt.step()
                coef = np.asarray(w.data.to_flat_list())
                intercept = b.item()
            else:
                model = LinearRegression().fit(x, y.ravel())
                coef = model.coef_
                intercept = float(model.intercept_)
            elapsed = time.perf_counter_ns() - t0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            timings.append(elapsed / 1e6)
            peaks.append(peak)
            errors.append(float(np.mean((x @ np.asarray(coef).reshape(2, 1) + intercept - y) ** 2)))
        results.append({
            "rows": n, "algorithm": name,
            "median_ms": statistics.median(timings),
            "median_tracemalloc_peak_bytes": statistics.median(peaks),
            "mse": statistics.median(errors),
            "timings_ms": timings,
        })
print(json.dumps(results, indent=2))
with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
    f.write("## CPU regression baseline (informational)\n\n")
    f.write("RMath: 100 SGD epochs; scikit-learn: direct ordinary least squares. Not algorithm-equivalent. tracemalloc excludes most native Rust/NumPy allocations.\n\n")
    f.write("| Rows | Algorithm | Median ms | Median Python-traced peak bytes | MSE |\n|---:|---|---:|---:|---:|\n")
    for r in results:
        f.write(f"| {r['rows']} | {r['algorithm']} | {r['median_ms']:.3f} | {r['median_tracemalloc_peak_bytes']:.0f} | {r['mse']:.4g} |\n")
with open("ml-regression-results.json", "w") as f:
    json.dump(results, f, indent=2)
