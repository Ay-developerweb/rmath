# Conversion Optimization — Action Tracker

| # | Action | Status | Result |
|---|--------|--------|--------|
| 0 | Profile `Array -> NumPy (zc)` anomaly | pending | — |
| 1 | `Vector -> Array` zero-copy (`into_array`) | **done** | Added `into_array(&mut self)` to Vector pymethods. Uses `std::mem::replace` swap — zero-copy for Heap sole owner via `Arc::try_unwrap`, falls back to `.to_vec()` copy for shared/Inline/VirtualRange/Projected. Also fixes `linalg.rs` covariance caller to use `let mut mu`. |
| 2 | Fix `Vector with_slice` throughput gap | pending | — |
| 3 | `NumPy -> Array` zero-copy (`NumpyOwned` variant) | pending | — |
| 4 | GIL/drop safety check (`Py<PyArray1<f64>>` drop) | pending | — |
| 5 | Re-benchmark & confirm | pending | — |
