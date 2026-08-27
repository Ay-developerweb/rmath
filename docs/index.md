# RMath

**High-performance numerical accelerator for Python, powered by Rust.**

RMath offloads heavy math to a Rust core via [PyO3](https://pyo3.rs), executing outside the GIL on a [Rayon](https://github.com/rayon-rs/rayon) thread pool. Drop-in compatible with NumPy, PyTorch, and pandas.

## Install

```bash
pip install rmath-py
```

Pre-built wheels for Windows, Linux, macOS. No Rust toolchain required.

## Quick Example

```python
import rmath as rm
from rmath import Vector, Array

# Vector operations (parallel, GIL-free)
v = Vector([1.0, 2.0, 3.0, 4.0, 5.0])
print(v.mean())      # 3.0
print(v.std_dev())   # 1.5811...

# Array operations
a = Array.randn(100, 10)
b = Array.randn(10, 20)
c = a.matmul(b)      # (100, 20) matrix multiply

# Statistics
data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
print(rm.stats.describe(data))
# {'count': 8.0, 'mean': 5.0, 'variance': 4.0, ...}

# Linear algebra
A = Array([[4.0, 2.0], [1.0, 3.0]])
b = Array([[1.0], [2.0]])
x = rm.linalg.solve(A, b)
```

## Modules

| Module | Description |
|--------|-------------|
| `rmath.scalar` | Scalar math — 68 functions, 3 classes, 7 constants |
| `rmath.vector` | 1D parallel engine — 75 functions, 5 classes |
| `rmath.array` | N-dimensional arrays — autograd, matmul, broadcasting |
| `rmath.stats` | Descriptive + inferential statistics |
| `rmath.linalg` | Matrix solvers via [faer](https://github.com/sarah-ek/faer-rs) |
| `rmath.calculus` | Dual-number autodiff, integration, root-finding |
| `rmath.geometry` | Distances, convex hull, quaternions |
| `rmath.signal` | FFT, convolution |
| `rmath.nn` | Activations, loss functions, normalization |
| `rmath.special` | Gamma, beta, error functions |
| `rmath.constants` | Mathematical and physical constants |

## Performance

Vector operations run **parallel** via Rayon, releasing the GIL:

```python
from rmath import Vector
import time

data = list(range(1_000_000))
v = Vector(data)

t0 = time.perf_counter()
_ = v.mean()
print(f"Vector.mean: {time.perf_counter() - t0:.4f}s")
```

## Links

- [Installation](installation.md)
- [Quickstart](quickstart.md)
- [API Reference](api/scalar.md)
- [GitHub](https://github.com/Ay-developerweb/rmath)
