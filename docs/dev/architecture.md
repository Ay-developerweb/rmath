# Architecture

## Overview

RMath is a Rust-backed Python numerical library. The architecture follows this data flow:

```
Python code  ->  PyO3 (Bound API)  ->  Rust core (rayon)  ->  CPU (SIMD)
```

## Directory Structure

```
src/                        # Rust source
  lib.rs                    # Module registration (10 submodules)
  scalar/                   # Scalar math, LazyPipeline
  vector/                   # 1D parallel engine (Vector, Vector32, VectorInt)
  array/                    # N-dimensional arrays
    core.rs                 # Array class
    autograd.rs             # Tensor + computational graph
    ops.rs                  # Element-wise ops + axis reductions
    lazy.rs                 # LazyArray
    linalg.rs               # Linear algebra (faer backend)
    ml.rs                   # NN activations, losses, normalization
    optimizers.rs           # SGD, Adam
    io.rs                   # File I/O (safetensors, .rmath)
    interop.rs              # NumPy/PyTorch bridge
    mod.rs                  # Registers array + linalg + nn + optim submodules
  stats/                    # Statistics + distributions
  calculus/                 # Dual numbers, integration, root finding
  geometry/                 # Distance, hull, quaternion
  signal/                   # FFT (rustfft), convolution
  special.rs                # erf, gamma, ln_gamma
  constants.rs              # Mathematical constants
  diagnostics.rs            # profile, memory_usage, benchmark

rmath/                      # Python package
  __init__.py               # Root exports
  __init__.pyi              # Type stubs
  array/                    # Array module stubs
  vector/                   # Vector module stubs
  nn/                       # Neural network stubs
  nn/optim/                 # Optimizer stubs
  (+ scalar, stats, calculus, geometry, signal, special, constants stubs)

py_test/                    # Primary test suite (388 tests)
test/                       # Legacy tests (16 tests)
benchmarks/                 # Performance benchmarks (14 scripts)
docs/                       # Documentation (VitePress)
```

## Module Registration (lib.rs)

All 10 submodules are registered in `src/lib.rs`:

1. `rmath.constants` — `constants::register_constants`
2. `rmath.scalar` — `scalar::register_scalar`
3. `rmath.stats` — `stats::register_stats`
4. `rmath.vector` — `vector::register_vector`
5. `rmath.array` — `array::register_array`
6. `rmath.linalg` — `array::linalg::register_linalg`
7. `rmath.nn` — `array::ml::register_nn`
8. `rmath.nn.optim` — `array::optimizers::register_optim`
9. `rmath.geometry` — `geometry::register_geometry`
10. `rmath.special` — `special::register_special`
11. `rmath.signal` — `signal::register_signal`
12. `rmath.diagnostics` — `diagnostics::register_diagnostics`
13. `rmath.calculus` — `calculus::register`

Root-level functions: `sum`, `mean`, `min`, `max`, `loop_range`, `profile`, `memory_usage`, `benchmark`, `is_grad_enabled`, `set_grad_enabled`.

Root-level classes: `Scalar`, `Vector`, `VectorInt`, `IntVector` (alias), `Array`, `Tensor`, `LazyArray`.

## Key Dependencies

| Crate | Version | Purpose |
|-------|---------|---------|
| `pyo3` | 0.23 | Python bindings (Bound API) |
| `rayon` | 1.10 | Data parallelism |
| `numpy` | 0.23 | NumPy interop |
| `faer` | 0.21 | Linear algebra (LAPACK-free) |
| `rustfft` | 6.1 | FFT |
| `statrs` | 0.18 | Statistical distributions |
| `matrixmultiply` | 0.3 | BLAS-like matmul |
| `rand` | 0.8 | Random number generation |

## Release Profile

```toml
[profile.release]
opt-level = 3
lto = "thin"
codegen-units = 16
panic = "abort"     # Rust panics kill entire Python process
strip = "symbols"
incremental = true
```

## Key Design Decisions

- **Bound API only**: All PyO3 parameters are `&Bound<'_, T>`, returns are `Bound<'py, T>`. No GIL-Ref legacy types.
- **Parallel by default**: Every element-wise operation uses rayon for data above the PAR threshold.
- **GIL discipline**: `py.allow_threads()` wraps all hot compute paths. Clone data out first, compute on owned data.
- **No panics across FFI**: Release builds use `panic="abort"`. All user-facing code returns `PyResult`.
- **Dual storage**: Array supports both f64 and f32 backing stores, tagged by `dtype` attribute.
- **LTO + thin**: Fast multi-threaded Link Time Optimization. Incremental compilation for edit-build cycles.
