# rmath.array

The core module — N-dimensional arrays, autograd, creation functions, optimizers, and submodule access.

## Import

```python
# Option 1: top-level (Array only)
from rmath import Array

# Option 2: full module (everything below)
import rmath.array as ra
```

`rmath.array` exposes 23 names — creation functions, types, optimizers, and submodules:

```python
import rmath.array as ra

A = ra.rand(100, 100)
B = ra.randn(100, 100)
C = A @ B

print(C.shape)         # [100, 100]
print(C.mean())        # parallel reduction
print(C.to_numpy())    # convert to NumPy
```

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

## Classes

| Class | Description |
|-------|-------------|
| `Array` | N-dimensional f64 array with optional autograd |
| `Tensor` | Autodiff-enabled array (forward + reverse mode) |
| `LazyArray` | Memory-efficient lazy evaluation |
| `MmapArray` | Memory-mapped array for large datasets |
| `SGD` | Stochastic gradient descent optimizer |
| `Adam` | Adam optimizer |

## Array Methods

| Method | Description |
|--------|-------------|
| `shape` | Dimensions |
| `ndim` | Number of dimensions |
| `dtype` | Data type (f64 or f32) |
| `matmul(other)` | Matrix multiply |
| `transpose()` | Transpose |
| `reshape(*dims)` | Reshape |
| `flatten()` | Flatten to 1D |
| `to_numpy()` | Convert to NumPy |
| `to_numpy_zc()` | Zero-copy to NumPy (consumes Array) |
| `to_list()` | Convert to Python list |
| `sum(axis=None)` | Sum |
| `mean(axis=None)` | Mean |
| `var(axis=None)` | Variance |
| `std(axis=None)` | Std dev |
| `max(axis=None)` | Max |
| `min(axis=None)` | Min |
| `argmax(axis=None)` | Index of max |
| `argmin(axis=None)` | Index of min |

## Operators

`+` `-` `*` `/` `**` `%` `//` unary `-` `abs()` `==` `!=` `<` `<=` `>` `>=` `@` (matmul) indexing, iteration.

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

## Autograd Control

```python
import rmath.array as ra

print(ra.is_grad_enabled())    # True
ra.set_grad_enabled(False)     # disable gradient tracking
print(ra.is_grad_enabled())    # False
ra.set_grad_enabled(True)      # re-enable
```

## Tensor (Autograd)

`Tensor` wraps `Array` with automatic differentiation.

```python
import rmath.array as ra

a = ra.Tensor(ra.Array([[1.0, 2.0], [3.0, 4.0]]), requires_grad=True)
b = ra.Tensor(ra.Array([[5.0, 6.0], [7.0, 8.0]]), requires_grad=True)

c = a.matmul(b)
loss = c.sum()
loss.backward()

print(a.grad)
print(b.grad)
```

### Tensor Methods

| Method | Description |
|--------|-------------|
| `backward()` | Compute gradients via reverse-mode autodiff |
| `grad` | Get gradient (None if not computed) |
| `data` | Get underlying Array |
| `requires_grad` | Whether this Tensor tracks gradients |
| `mse_loss(target)` | Differentiable MSE loss |
| `mae_loss(target)` | Differentiable MAE loss |
| `huber_loss(target, delta)` | Differentiable Huber loss |
| `binary_cross_entropy(target)` | Differentiable BCE |
| `cross_entropy_loss(labels)` | Differentiable CE from logits |
| `sum()` | Sum all elements (returns Tensor) |

## Submodules

| Module | Description |
|--------|-------------|
| [rmath.array.linalg](/api/linalg) | Linear algebra: solve, inv, QR, SVD, eigenvalues, Cholesky |
| [rmath.array.nn](/api/nn) | Activations, differentiable losses, optimizers, weight init |
