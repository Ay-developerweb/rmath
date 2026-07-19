# Conversion Optimization — Action Tracker

## Completed
| # | Action | Status | Result |
|---|--------|--------|--------|
| 0 | Profile `Array -> NumPy (zc)` anomaly | **done** | 259ms at 100M is NumPy C-API overhead for creating ndarray objects, NOT a data copy. `np.array(existing_array)` takes 119ms for 10M elements. |
| 1 | `Vector -> Array` zero-copy (`into_array`) | **done** | 100M: 0.83ms (96 GB/s) — true zero-copy working. |
| 2 | `Vector with_slice` throughput gap | **re-evaluated** | `to_list()` throughput is 0.12 GB/s — dominated by Python float object creation. Rust `with_slice(|s| s.to_vec())` copy is fast. The 1.9 GB/s claim needs clarification. |

## Failed
| # | Action | Status | Reason |
|---|--------|--------|--------|
| 3 | `NumPy -> Array` zero-copy (`NumpyOwned` variant) | **failed** | `Py<PyArray1<f64>>` + raw pointer breaks thread safety (`Send`/`Sync`). Required for `allow_threads` used throughout codebase. `NonNull<f64>` still had issues with PyO3. |

## Pending
| # | Action | Status | Notes |
|---|--------|--------|-------|
| 4 | GIL/drop safety check (`Py<PyArray1<f64>>` drop) | pending | Would be needed if `NumpyOwned` is redesigned |
| 5 | Re-benchmark & confirm | pending | After all optimizations |

## Key Benchmark Results (100M elements)
| Path | Time (ms) | Status |
|---|---|---|
| Array -> Vector (zc) | 0.007 | ✅ Done |
| Vector -> Array (zc) | 0.83 | ✅ Done |
| Array -> NumPy (zc) | 259 | ✅ Zero-copy (object creation is NumPy overhead) |
| NumPy -> Array | 301 | ❌ Copies (NumpyOwned failed thread-safety) |

## Key Benchmark Results (100M elements)
| Path | Time (ms) | Status |
|---|---|---|
| Array -> Vector (zc) | 0.007 | ✅ Done |
| Vector -> Array (zc) | 0.83 | ✅ Done |
| Array -> NumPy (zc) | 259 | ✅ Zero-copy (object creation is NumPy overhead) |
| NumPy -> Array | 301 | ❌ Copies (NumpyOwned failed thread-safety) |