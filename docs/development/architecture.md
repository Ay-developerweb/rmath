# Architecture

## Overview

RMath is a Rust library compiled into a CPython extension via [PyO3](https://pyo3.rs). Python calls Rust directly — no subprocess, no serialization, no FFI overhead beyond the PyO3 boundary.

```
Python code
    ↓
PyO3 (Bound API)
    ↓
Rust core (rayon parallelism)
    ↓
CPU (SIMD via multiversion)
```

## Design Principles

### 1. GIL Discipline

All parallel operations release the Python GIL:

```rust
py.allow_threads(move || {
    // Pure Rust computation — no Python objects touched
    data.par_iter().map(|&x| x * x).sum()
});
```

This allows true multi-threaded execution when multiple Python threads call rmath simultaneously.

### 2. Error Handling

- **Operators** (`+`, `-`, `*`, `/`): IEEE-754 semantics. NaN/inf propagate silently.
- **Named methods** (`.sqrt()`, `.log()`): Raise `ValueError` on domain errors.
- **Never panic across FFI**: Release builds use `panic = "abort"`, so a panic kills the entire Python process.

### 3. Memory Model

| Type | Storage | Notes |
|------|---------|-------|
| `Scalar` | f64 | Copy type, no allocation |
| `Vector` | Vec<f64> | Owned, contiguous |
| `Vector32` | Vec<f32> | Half memory for ML workloads |
| `Array` | Arc<Vec<f64>> | Shared ownership, reference counted |
| `Tensor` | Arc<Vec<f64>> + grad | Extends Array with autograd |

### 4. NumPy Interop

- **Inbound (NumPy → rmath):** Always copies. `from_numpy` calls `ascontiguousarray` then extracts via `PyReadonlyArrayDyn`.
- **Outbound (rmath → NumPy):** Copies by default. `to_numpy_zc` is opt-in zero-copy (consumes the Array).
- **PyTorch bridge:** Deliberately avoids the numpy crate to sidestep version conflicts.

## Module Registration

Each module follows a 4-line recipe in `src/lib.rs`:

```rust
let vector_mod = PyModule::new(py, "vector")?;
vector::register_vector(&vector_mod)?;
m.add_submodule(&vector_mod)?;
pyo3::py_run!(py, vector_mod, "import sys; sys.modules['rmath.vector'] = vector_mod");
```

## Parallelism

Rayon thread pool is shared across all operations. For reductions >8192 elements, parallel iteration is used. For smaller data, serial loops with SIMD unrolling are faster.

```rust
// In src/vector/kernels.rs
pub fn map_kernel(v: &[f64], f: impl Fn(f64) -> f64 + Sync) -> Vec<f64> {
    if v.len() > SERIAL_LIMIT {
        v.par_iter().map(|&x| f(x)).collect()
    } else {
        v.iter().map(|&x| f(x)).collect()
    }
}
```
