import rmath as rm
import numpy as np
import time

def bench(label, fn, n=10_000_000):
    t0 = time.perf_counter()
    result = fn()
    t = (time.perf_counter() - t0) * 1000
    return t

n = 10_000_000
results = []

# --- Array -> Vector (zero-copy when sole owner) ---
a = rm.Array.randn(n)
t = bench("Array -> Vector", lambda: a.into_vector())
results.append(("Array -> Vector (sole owner)", t, "Yes", "moves buffer via Arc::try_unwrap"))

# --- Array -> Vector (copy when Arc is shared) ---
a = rm.Array.randn(100, n // 100)
v = a[0]
t = bench("Array -> Vector (shared)", lambda: a.into_vector())
results.append(("Array -> Vector (shared Arc)", t, "No", "Arc::strong_count > 1, copies"))
del v

# --- Array -> NumPy zero-copy (opt-in via to_numpy_zc) ---
a = rm.Array.randn(n)
t = bench("Array -> NumPy (zc)", lambda: a.to_numpy_zc())
results.append(("Array -> NumPy (zero-copy)", t, "Yes", "moves buffer, some Python overhead"))

# --- Array -> NumPy (old copy path) ---
a = rm.Array.randn(n)
t = bench("Array -> NumPy (copy)", lambda: a.to_numpy())
results.append(("Array -> NumPy (copy)", t, "No", "to_vec() copies then to_pyarray"))

# --- np.array(arr) via __array__ protocol ---
a = rm.Array.randn(n)
t = bench("np.array(arr)", lambda: np.array(a))
results.append(("np.array(arr)", t, "No", "via __array__ -> to_numpy (copy)"))

# --- Vector -> Array (always copy, blocked by PyO3) ---
v = rm.Vector.range(n)
t = bench("Vector -> Array", lambda: rm.Array(v))
results.append(("Vector -> Array", t, "No", "with_slice -> to_vec()"))

# --- NumPy -> Array (always copy, blocked by NumPy ownership) ---
np_arr = np.random.randn(n).astype(np.float64)
t = bench("NumPy -> Array", lambda: rm.Array.from_numpy(np_arr))
results.append(("NumPy -> Array", t, "No", "as_slice -> to_vec()"))

mb = n * 8 / 1e6
sep = "-" * 115
print(f"rmath v0.2.0 — Conversion Benchmarks (n={n:,}, {mb:.0f} MB data)")
print(sep)
print(f"{'Path':<35} {'Time (ms)':>10}  {'Zero-Copy?':>12}  {'Why'}")
print(sep)
for name, t, zc, why in results:
    print(f"{name:<35} {t:>10.4f}  {zc:>12}  {why}")
print(sep)
