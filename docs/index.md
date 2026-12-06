---
layout: home
hero:
  name: RMath
  text: Rust-powered numerical computing
  tagline: Drop-in numerical accelerator for Python, powered by Rust. High-performance arrays, linear algebra, and statistics, outside the GIL.
  actions:
    - theme: brand
      text: Get Started
      link: /install
    - theme: alt
      text: API Reference
      link: /api/array
    - theme: alt
      text: Benchmarks
      link: /benchmarks
    - theme: alt
      text: GitHub
      link: https://github.com/Ay-developerweb/rmath
  image:
    src: /logo.svg
    alt: RMath

features:
  - title: Fast
    details: Rust + rayon parallelism + SIMD kernels. GIL released for true multi-threaded execution.
    badge: See benchmarks
  - title: Safe
    details: No undefined behavior. Panics become Python exceptions. Memory-safe by default.
    badge: Panics become exceptions
  - title: Simple
    details: Drop-in acceleration. Same types, same API. pip install and go.
    badge: Zero dependencies
---

## Performance

| Operation | rmath | NumPy | Speedup |
|-----------|-------|-------|---------|
| Vector sum (10M) | 5.3ms | 12.2ms | 2.3x |
| Vector std_dev (10M) | 10.6ms | 30.6ms | 2.9x |
| Array matmul 100x100 | 58us | 123us | 2.1x |
| Array sin (1M) | 14.1ms | 15.3ms | 1.1x |

## Quick Example

```python
from rmath import Vector, Array, Tensor
import rmath.nn.optim as optim

# 10M elements: 2.3x faster than NumPy
v = Vector.random(10_000_000)
print(v.mean())           # parallel GIL-released reduction

# Matrix multiply: 2.1x faster at 100x100
A = Array.rand(500, 500)
B = Array.rand(500, 500)
C = A @ B

# Autograd training loop
W = Tensor(Array.randn(4, 3), requires_grad=True)
opt = optim.Adam([W], lr=1e-3)

x = Tensor(Array.randn(32, 4))
loss = (x.matmul(W)).mse_loss(Tensor(Array.randn(32, 3)))
loss.backward()
opt.step()
```

## Modules

| Module | Description | Count |
|--------|-------------|-------|
| [array](/api/array) | N-dimensional arrays, autograd, matmul, broadcasting | 6 classes, 8 functions |
| [vector](/api/vector) | 1D parallel engine, SIMD-accelerated math, reductions | 5 classes, 75 functions |
| [nn](/api/nn) | Activations, differentiable losses, optimizers, weight init | 17 functions + optim |
| [stats](/api/stats) | Descriptive and inferential statistics | 4 classes, 22 functions |
| [linalg](/api/linalg) | Linear algebra via faer | 10 functions |
| [scalar](/api/scalar) | 68 math functions, 3 classes | 79 items |
| [calculus](/api/calculus) | Automatic differentiation, integration | 1 class, 4 functions |
| [constants](/api/constants) | Mathematical and physical constants | 20 constants |
| [geometry](/api/geometry) | Computational geometry | 1 class, 10 functions |
| [signal](/api/signal) | FFT, convolution | 5 functions |
| [special](/api/special) | Gamma, erf | 3 functions |
