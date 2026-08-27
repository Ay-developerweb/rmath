# rmath.array

N-dimensional array — autograd, matmul, broadcasting.

```python
from rmath import Array
```

## Classes

### Array

N-dimensional f64 array with optional autograd. Supports NumPy-style indexing.

```python
a = Array([[1.0, 2.0], [3.0, 4.0]])
print(a.shape)        # [2, 2]
print(a[0, 1])        # 2.0
```

### Tensor

Autodiff-enabled array (forward + reverse mode).

### LazyArray

Memory-efficient lazy evaluation.

### MmapArray

Memory-mapped array for large datasets.

### SGD / Adam

Optimizers for gradient descent.

## Creation

| Function | Signature | Description |
|----------|-----------|-------------|
| `zeros` | `(*dims) -> Array` | Zeros array |
| `ones` | `(*dims) -> Array` | Ones array |
| `arange` | `(stop) -> Array` | Range [0, stop) |
| `range` | `(start, stop, step) -> Array` | Custom range |
| `randn` | `(*dims) -> Array` | Standard normal |
| `rand_uniform` | `(low, high, *dims) -> Array` | Uniform random |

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
| `to_list()` | Convert to Python list |
| `sum(axis=None)` | Sum |
| `mean(axis=None)` | Mean |
| `var(axis=None)` | Variance |
| `std(axis=None)` | Std dev |
| `max(axis=None)` | Max |
| `min(axis=None)` | Min |
| `argmax(axis=None)` | Index of max |
| `argmin(axis=None)` | Index of min |

## Operator Overloading

Array supports `+`, `-`, `*`, `/`, `**`, `%`, `//`, unary `-`, `abs()`, `==`, `!=`, `<`, `<=`, `>`, `>=`, indexing, iteration.

## Submodules

### rmath.array.linalg

Linear algebra operations (also available as `rmath.linalg`).

### rmath.array.nn

Neural network layers (also available as `rmath.nn`).
