# Conversion Optimization — Action Tracker

| # | Action | Status | Result |
|---|--------|--------|--------|
| 0 | Profile `Array -> NumPy (zc)` anomaly | **done** | Profiling revealed: 259ms at 100M is NumPy C-API overhead for creating ndarray objects, NOT a data copy. Test: `np.array(existing_array)` takes 119ms for 10M elements. The "zero-copy" is about buffer ownership transfer, not object creation time. |
| 1 | `Vector -> Array` zero-copy (`into_array`) | **done** | Heap zc: 44.6ms vs ctor 492ms (11x). Not at 0.01ms ceiling — likely PyO3 `#[pyclass(subclass)]` overhead + NumPy object creation. VRange zc: 219ms (materialization expected). |
| 2 | Fix `Vector with_slice` throughput gap | pending | — |
| 3 | `NumPy -> Array` zero-copy (`NumpyOwned` variant) | pending | — |
| 4 | GIL/drop safety check (`Py<PyArray1<f64>>` drop) | pending | — |
| 5 | Re-benchmark & confirm | pending | — |
