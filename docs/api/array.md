# rmath.array

N-dimensional array with autograd, matmul, broadcasting.

```python
from rmath import Array

A = Array.random((100, 100))
B = Array.random((100, 100))
C = A @ B              # 2.1x faster matmul

print(C.shape)         # [100, 100]
print(C.mean())        # parallel reduction
print(C.to_numpy())    # convert to NumPy
```

## Classes

| Class | Description |
|-------|-------------|
| `Array` | N-dimensional f64 array with optional autograd |
| `Tensor` | Autodiff-enabled array (forward + reverse mode) |
| `LazyArray` | Memory-efficient lazy evaluation |
| `MmapArray` | Memory-mapped array for large datasets |
| `SGD` | Stochastic gradient descent optimizer |
| `Adam` | Adam optimizer |

## Creation

| Function | Signature | Description |
|----------|-----------|-------------|
| `zeros` | `(*dims) -> Array` | Zeros array |
| `ones` | `(*dims) -> Array` | Ones array |
| `arange` | `(stop) -> Array` | Range [0, stop) |
| `range` | `(start, stop, step) -> Array` | Custom range |
| `randn` | `(*dims) -> Array` | Standard normal |
| `rand_uniform` | `(low, high, *dims) -> Array` | Uniform random |
| `is_grad_enabled` | `() -> bool` | Check autograd status |
| `set_grad_enabled` | `(enabled: bool)` | Toggle autograd |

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

| Class | Signature | Description |
|-------|-----------|-------------|
| `SGD` | `(params, lr, momentum=0.0)` | SGD with optional momentum |
| `Adam` | `(params, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8)` | Adam optimizer |

## Tensor (Autograd)

`Tensor` wraps `Array` with automatic differentiation.

```python
import rmath as rm

a = rm.Tensor(rm.Array([[1.0, 2.0], [3.0, 4.0]]), requires_grad=True)
b = rm.Tensor(rm.Array([[5.0, 6.0], [7.0, 8.0]]), requires_grad=True)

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
| [rmath.linalg](/api/linalg) | Linear algebra: solve, inv, QR, SVD, eigenvalues, Cholesky |
| [rmath.nn](/api/nn) | Activations, differentiable losses, optimizers, weight init |
