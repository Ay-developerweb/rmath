"""Profile the Array -> NumPy (zc) path to find the 259ms anomaly."""
import rmath as rm
import numpy as np
import time

n = 10_000_000  # 80 MB

# Test 1: Time Vec -> numpy via into_pyarray (zero-copy path)
print("=== Test 1: Vec -> NumPy (into_pyarray) ===")
a = rm.Array.randn(n)
t0 = time.perf_counter()
np_arr = a.to_numpy_zc()
t = (time.perf_counter() - t0) * 1000
print(f"to_numpy_zc: {t:.4f}ms")

# Test 2: Time Vec -> numpy via to_pyarray (copy path)
print("\n=== Test 2: Vec -> NumPy (to_pyarray copy) ===")
a = rm.Array.randn(n)
t0 = time.perf_counter()
np_arr = a.to_numpy()  # Copy path
t = (time.perf_counter() - t0) * 1000
print(f"to_numpy (copy): {t:.4f}ms")

# Test 3: What does numpy do with a Rust-allocated buffer?
print("\n=== Test 3: Raw numpy array creation ===")
# Create a numpy array from Python-side data
v = np.random.randn(n).astype(np.float64)
t0 = time.perf_counter()
np_arr = np.array(v)  # This should be a view
t = (time.perf_counter() - t0) * 1000
print(f"np.array(v) on existing array: {t:.4f}ms (should be ~0, it's a view)")

# Test 4: Create a large numpy array from Python list (copy)
print("\n=== Test 4: NumPy from Python list (copy) ===")
# Don't create huge list - just time what we can
v = [0.0] * 1_000_000  # 1M for this test
t0 = time.perf_counter()
np_arr = np.array(v)  # This copies from Python list to NumPy
t = (time.perf_counter() - t0) * 1000
print(f"np.array(list) 1M: {t:.4f}ms")

# Test 5: Compare to_array via Vector (should be zero-copy)
print("\n=== Test 5: Array -> Vector (zc) for comparison ===")
a = rm.Array.randn(n)
t0 = time.perf_counter()
v = a.into_vector()
t = (time.perf_counter() - t0) * 1000
print(f"into_vector (zc): {t:.4f}ms")

print("\n=== Analysis ===")
print("If to_numpy_zc > 1ms for 10M elements, there's non-zero-copy overhead.")
print("The 259ms at 100M suggests O(N) work somewhere in the NumPy C-API path.")
print("The 44ms at 100M for Vector->Array (zc) vs 0.007ms for Array->Vector (zc) is also puzzling.")