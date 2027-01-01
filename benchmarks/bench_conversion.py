import rmath as rm
import numpy as np
import time

cases = [10_000, 10_000_000, 100_000_000]
names = {10_000: "10K", 10_000_000: "10M", 100_000_000: "100M"}

for n in cases:
    mb = n * 8 / 1e6
    rows = []

    # Array -> Vector (zero-copy: sole owner)
    a = rm.Array.randn(n)
    src_before = rm.memory_usage(a) / 1e6
    t0 = time.perf_counter()
    v = a.into_vector()
    t = (time.perf_counter() - t0) * 1000
    src_after = rm.memory_usage(a) / 1e6
    rows.append(("Array -> Vector (zc)", t, src_before, src_after, "Yes", "buffer moved to Vector"))

    # Array -> Vector (shared Arc: copy fallback)
    a = rm.Array.randn(100, n // 100)
    _v = a[0]
    src_before = rm.memory_usage(a) / 1e6
    t0 = time.perf_counter()
    v = a.into_vector()
    t = (time.perf_counter() - t0) * 1000
    src_after = rm.memory_usage(a) / 1e6
    rows.append(("Array -> Vector (shared)", t, src_before, src_after, "No", "copy, Arc was shared"))
    del _v, v

    # Array -> NumPy (zero-copy opt-in)
    a = rm.Array.randn(n)
    src_before = rm.memory_usage(a) / 1e6
    t0 = time.perf_counter()
    np_arr = a.to_numpy_zc()
    t = (time.perf_counter() - t0) * 1000
    src_after = rm.memory_usage(a) / 1e6
    rows.append(("Array -> NumPy (zc)", t, src_before, src_after, "Yes", f"buffer -> np ({np_arr.nbytes/1e6:.0f} MB)"))
    del np_arr

    # Array -> NumPy (copy)
    a = rm.Array.randn(n)
    src_before = rm.memory_usage(a) / 1e6
    t0 = time.perf_counter()
    np_arr = a.to_numpy()
    t = (time.perf_counter() - t0) * 1000
    src_after = rm.memory_usage(a) / 1e6
    rows.append(("Array -> NumPy (copy)", t, src_before, src_after, "No", f"copy + np ({np_arr.nbytes/1e6:.0f} MB)"))
    del np_arr

    # np.array(arr) via __array__
    a = rm.Array.randn(n)
    src_before = rm.memory_usage(a) / 1e6
    t0 = time.perf_counter()
    np_arr = np.array(a)
    t = (time.perf_counter() - t0) * 1000
    src_after = rm.memory_usage(a) / 1e6
    rows.append(("np.array(arr)", t, src_before, src_after, "No", f"via __array__ ({np_arr.nbytes/1e6:.0f} MB)"))
    del np_arr

    # Vector (Heap) -> Array via into_array (zero-copy)
    v = rm.Vector.randn(n)
    t0 = time.perf_counter()
    a = v.into_array()
    t = (time.perf_counter() - t0) * 1000
    rows.append(("Vector (Heap) -> Array (zc)", t, 0, rm.memory_usage(a)/1e6, "Yes", "Arc::try_unwrap"))
    del v, a

    # Vector (VirtualRange) -> Array via into_array (materializes)
    v = rm.Vector.range(n)
    t0 = time.perf_counter()
    a = v.into_array()
    t = (time.perf_counter() - t0) * 1000
    rows.append(("Vector (VRange) -> Array", t, 0, rm.memory_usage(a)/1e6, "No", "materialize VRange"))
    del v, a

    # Vector -> Array via constructor (always copy)
    v = rm.Vector.range(n)
    t0 = time.perf_counter()
    a = rm.Array(v)
    t = (time.perf_counter() - t0) * 1000
    rows.append(("Vector -> Array (ctor)", t, 0, rm.memory_usage(a)/1e6, "No", "with_slice to_vec"))
    del v

    # NumPy -> Array (copy)
    np_src = np.random.randn(n).astype(np.float64)
    t0 = time.perf_counter()
    a = rm.Array.from_numpy(np_src)
    t = (time.perf_counter() - t0) * 1000
    rows.append(("NumPy -> Array", t, 0, rm.memory_usage(a)/1e6, "No", "as_slice to_vec"))

    sep = "-" * 135
    print(f"rmath {rm.__version__}  —  n = {n:>12,}  ({mb:>7.1f} MB data)")
    print(sep)
    print(f"{'Path':<33} {'Time (ms)':>10}  {'Src Bef (MB)':>12}  {'Src Aft (MB)':>12}  {'ZC':>5}  {'Note'}")
    print(sep)
    for name, t, bef, aft, zc, note in rows:
        print(f"{name:<33} {t:>10.4f}  {bef:>12.2f}  {aft:>12.2f}  {'Yes' if zc=='Yes' else 'No':>5}  {note}")
    print(sep)
    print()
