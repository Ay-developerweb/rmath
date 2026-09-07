# Architecture

## Overview

RMath is a Rust-backed Python numerical library. The architecture follows this data flow:

```
Python code  ->  PyO3 (Bound API)  ->  Rust core (rayon)  ->  CPU (SIMD)
```

## Directory Structure

```
src/                    # Rust source
  lib.rs                # Module registration
  scalar/               # Scalar math
  vector/               # 1D parallel engine
  array/                # N-dimensional arrays
    core.rs             # Array class
    autograd.rs         # Tensor + computational graph
    ops.rs              # Element-wise ops
    linalg.rs           # Linear algebra
    ml.rs               # NN functions
    optimizers.rs       # SGD, Adam
    io.rs               # File I/O
    interop.rs          # NumPy bridge
  stats/                # Statistics
  calculus/             # Autodiff, integration
  geometry/             # Computational geometry
  signal/               # FFT, convolution
  special/              # Special functions
  constants/            # Mathematical constants

rmath/                  # Python package
  __init__.py           # Root exports
  __init__.pyi          # Type stubs
  array/                # Array module stubs
  vector/               # Vector module stubs
  nn/                   # Neural network stubs
  nn/optim/             # Optimizer stubs

py_test/                # Primary test suite (pytest)
test/                   # Legacy tests
benchmarks/             # Performance benchmarks
docs/                   # Documentation (VitePress)
```

## Key Design Decisions

- **Bound API only**: All PyO3 parameters are `&Bound<'_, T>`, returns are `Bound<'py, T>`. No GIL-Ref legacy types.
- **Parallel by default**: Every element-wise operation uses rayon for data above the PAR threshold.
- **GIL discipline**: `py.allow_threads()` wraps all hot compute paths. Clone data out first, compute on owned data.
- **No panics across FFI**: Release builds use `panic="abort"`. All user-facing code returns `PyResult`.
- **Dual storage**: Array supports both f64 and f32 backing stores, tagged by `dtype` attribute.
