# rmath.array

The core module — creation functions, types, optimizers, and submodule access.

## Import

```python
import rmath.array as ra

A = ra.rand(100, 100)
B = ra.randn(100, 100)
C = A @ B              # 2.1x faster matmul

print(C.shape)         # [100, 100]
print(C.mean())        # parallel reduction
print(C.to_numpy())    # convert to NumPy
```

You can also import `Array` directly from the top level:

```python
from rmath import Array

A = Array.rand(100, 100)
```

But `rmath.array` gives you the full namespace (23 names).

## Namespace

| Category | Names |
|----------|-------|
| **Types** | `Array`, `Tensor`, `LazyArray`, `MmapArray`, `ChunkIterator`, `MmapChunkIterator` |
| **Creation** | `zeros`, `ones`, `arange`, `range`, `rand`, `randn`, `rand_uniform`, `normal`, `uniform`, `rand_seeded`, `randn_seeded` |
| **Optimizers** | `SGD`, `Adam` |
| **Autograd** | `is_grad_enabled`, `set_grad_enabled` |
| **Submodules** | `linalg`, `nn` |

## Creation Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `zeros` | `(rows, cols) -> Array` | Zeros array |
| `ones` | `(rows, cols) -> Array` | Ones array |
| `arange` | `(start, stop, step) -> Array` | Range with step |
| `range` | `(start, stop, step) -> Array` | Range with step |
| `rand` | `(*dims) -> Array` | Uniform [0, 1) |
| `randn` | `(*dims) -> Array` | Standard normal |
| `rand_uniform` | `(*dims) -> Array` | Uniform [0, 1) |
| `normal` | `(loc, scale, *dims) -> Array` | Normal distribution |
| `uniform` | `(low, high, *dims) -> Array` | Uniform [low, high) |

```python
import rmath.array as ra

ra.zeros(3, 3)           # 3x3 zeros
ra.ones(2, 4)            # 2x4 ones
ra.arange(0, 10, 1)      # [0, 1, ..., 9]
ra.rand(100, 100)        # 100x100 uniform [0, 1)
ra.randn(64, 32)         # 64x32 standard normal
ra.normal(0.0, 1.0, 5)   # 5 samples from N(0, 1)
ra.uniform(0.0, 1.0, 5)  # 5 samples from U(0, 1)
```

## Autograd Control

```python
import rmath.array as ra

print(ra.is_grad_enabled())    # True
ra.set_grad_enabled(False)     # disable gradient tracking
print(ra.is_grad_enabled())    # False
ra.set_grad_enabled(True)      # re-enable
```

## Optimizers

Available as `rmath.nn.optim.Adam`, `rmath.Adam`, or `rmath.array.Adam`.

```python
import rmath.array as ra

W = ra.Tensor(ra.randn(4, 3), requires_grad=True)
b = ra.Tensor(ra.zeros(1, 3), requires_grad=True)
opt = ra.Adam([W, b], lr=1e-3)
```

| Class | Signature | Description |
|-------|-----------|-------------|
| `SGD` | `(params, lr, momentum=0.0)` | SGD with optional momentum |
| `Adam` | `(params, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8)` | Adam optimizer |

## Submodules

| Module | Description |
|--------|-------------|
| [rmath.array.linalg](/api/linalg) | Linear algebra: solve, inv, QR, SVD, eigenvalues, Cholesky |
| [rmath.array.nn](/api/nn) | Activations, differentiable losses, optimizers, weight init |
