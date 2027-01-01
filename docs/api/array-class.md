# Array

N-dimensional f64 array with parallel reduction, matmul, and optional autograd.

## Import

```python
from rmath import Array          # top-level
import rmath.array as ra         # module
import rmath as rm                # via root

rm.Array is ra.Array is Array     # same class
```

## Example

```python
from rmath import Array

A = Array.rand(100, 100)
B = Array.randn(100, 100)
C = A @ B

print(C.shape)    # (100, 100)
print(C.mean())   # scalar
print(C.to_numpy())
```

## Creation

Static methods on `Array`:

| Method | Signature | Description |
|--------|-----------|-------------|
| `zeros` | `(rows, cols) -> Array` | Zeros array |
| `ones` | `(rows, cols) -> Array` | Ones array |
| `eye` | `(n) -> Array` | Identity matrix |
| `linspace` | `(start, stop, num) -> Array` | Evenly spaced |
| `from_numpy` | `(ndarray) -> Array` | From NumPy |
| `from_list` | `(list) -> Array` | From Python list |
| `load` | `(path) -> Array` | Load from file |
| `load_csv` | `(path) -> Array` | Load CSV |
| `load_safetensors` | `(path, key) -> Array` | Load safetensors |

```python
import rmath as rm

A = rm.Array.zeros(3, 3)
B = rm.Array.ones(2, 4)
I = rm.Array.eye(4)
L = rm.Array.linspace(0.0, 1.0, 10)
A = rm.Array.from_numpy(np_array)
A = rm.Array.from_list([[1.0, 2.0], [3.0, 4.0]])
```

## Attributes

| Attribute | Description |
|-----------|-------------|
| `shape` | Dimensions as list, e.g. `[100, 100]` |
| `ndim` | Number of dimensions |
| `size` | Total element count |
| `dtype` | Data type (`f64` or `f32`) |
| `nrows()` | Number of rows |
| `ncols()` | Number of columns |

```python
A = rm.Array.rand(100, 50)
print(A.shape)    # (100, 50)
print(A.ndim)     # 2
print(A.size)     # 5000
```

## Arithmetic

`+` `-` `*` `/` `**` `%` `//` unary `-`

```python
A = rm.Array.rand(3, 3)
B = rm.Array.rand(3, 3)

C = A + B          # element-wise add
C = A - B          # element-wise subtract
C = A * B          # element-wise multiply
C = A / B          # element-wise divide
C = A ** 2         # element-wise power
C = A @ B          # matrix multiply
C = -A             # negation
```

## Comparison

`==` `!=` `<` `<=` `>` `>=`

## Indexing

NumPy-style indexing — single element, row, slice, 2D subarray, negative index.

```python
import rmath as rm

A = rm.Array.rand(10, 10)

A[0]            # row 0 → Array (10,)
A[0, 0]         # element → float
A[-1]           # last row → Array (10,)
A[0:3]          # rows 0-2 → Array (3, 10)
A[0:3, 0:3]     # 3x3 subarray
A[0:3, 3]       # column slice → Array (3,)
A[0, 0:3]       # row slice → Array (3,)

A.get_row(0)        # → list
A.get_col(3)        # → list
A.slice_rows(0, 5)  # rows 0-4 → Array
A.take([0, 2, 4])   # gather by index → Array
```

### Keeping rows by condition

A 1-D mask with one entry per row keeps the rows where it is `True`:

```python
A[A[:, 0].gt(0.5)]                  # rows whose first column is above 0.5
A[A[:, 0].gt(0.2) & A[:, 1].lt(0.8)]  # combine with & | ~
A[~A.isnan().any(axis=1)]           # drop rows with a missing value
```

### Mask length and iteration

A mask has the same shape as the array it came from, and `len()` and loops go by rows:

```python
m = rm.Array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]) > 2
m.shape        # (3, 2)
len(m)         # 3
m.size         # 6
[row.tolist() for row in m]  # [[False, False], [True, True], [True, True]]
```

### Truth value

`bool()` on an `Array`, `Tensor` or mask needs exactly one element and raises `ValueError` otherwise. Test emptiness with `a.size`, and use `.all()` or `.any()` on a comparison.

Numeric vectors (`Vector`, `VectorInt` and their 32-bit forms) behave like lists instead: `if v:` means "not empty". `VectorBool` is a mask, so it raises.

### Converting lazy and memory-mapped arrays

`np.asarray` on a `LazyArray` or `MmapArray` runs the computation and loads the whole result into memory. For data larger than RAM, work through it with `chunks()` or `load_rows()` instead.

## Reductions

All accept `axis=None` (scalar), `axis=0` (per-column), or `axis=1` (per-row).

| Method | Signature | Returns | Description |
|--------|-----------|---------|-------------|
| `sum` | `(axis=None)` | `float` / `Vector` | Sum |
| `mean` | `(axis=None)` | `float` / `Vector` | Mean |
| `variance` | `(axis=None)` | `float` / `Vector` | Variance |
| `std_dev` | `(axis=None)` | `float` / `Vector` | Std dev |
| `max` | `(axis=None)` | `float` / `Vector` | Max |
| `min` | `(axis=None)` | `float` / `Vector` | Min |
| `argmax` | `(axis=None)` | `int` / `VectorInt` | Index of max |
| `argmin` | `(axis=None)` | `int` / `VectorInt` | Index of min |
| `sum_all` | `()` | `float` | Sum all to scalar |

```python
A = rm.Array.rand(4, 3)

# scalar (axis=None)
print(A.mean())       # 0.52
print(A.max())        # 0.95

# per-column (axis=0)
print(A.mean(axis=0))    # Vector([0.58, 0.49, 0.49])
print(A.max(axis=0))     # Vector([0.95, 0.66, 0.87])

# per-row (axis=1)
print(A.mean(axis=1))    # Vector([0.39, 0.20, 0.68, 0.83])
print(A.argmax(axis=1))  # VectorInt([1, 2, 0, 0])

# aliases (old style, still work)
A.mean_axis0()  # same as A.mean(axis=0)
A.mean_axis1()  # same as A.mean(axis=1)
A.std_axis0()   # same as A.std_dev(axis=0)
A.std_axis1()   # same as A.std_dev(axis=1)
A.var_axis0()   # same as A.variance(axis=0)
A.var_axis1()   # same as A.variance(axis=1)
```

### NaN-aware reductions

These ignore `NaN` values and return a scalar (population statistics use
`ddof=0`).

| Method | Returns | Description |
|--------|---------|-------------|
| `nanmean()` | `float` | Mean, ignoring NaN |
| `nansum()` | `float` | Sum, ignoring NaN |
| `nanprod()` | `float` | Product, ignoring NaN |
| `nanmin()` / `nanmax()` | `float` | Min / max, ignoring NaN |
| `nanstd()` / `nanvar()` | `float` | Std dev / variance, ignoring NaN |
| `nanargmin()` / `nanargmax()` | `int` | Flat index of min / max, ignoring NaN |

```python
a = rm.Array([1.0, float("nan"), 3.0])

print(a.nanmean())    # 2.0
print(a.nansum())     # 4.0
print(a.nanmax())     # 3.0
print(a.nanargmax())  # 2
```

### Other statistics

| Method | Returns | Description |
|--------|---------|-------------|
| `ptp()` | `float` | Peak-to-peak (`max - min`) |
| `nunique()` | `int` | Number of distinct values |
| `value_counts()` | `(values, counts)` | Unique values and counts, sorted by value |

`cumsum`, `cumprod` and `take` also accept `axis`.

## Shape

| Method | Signature | Description |
|--------|-----------|-------------|
| `reshape` | `(new_shape) -> Array` | Reshape |
| `flatten` | `() -> Array` | Flatten to 1D |
| `transpose` | `() -> Array` | Reverse all axes (NumPy rule); zero-copy view |
| `t` | `() -> Array` | Alias of `transpose()` |
| `swapaxes` | `(axis1, axis2) -> Array` | Swap two axes (negative allowed); zero-copy view |
| `T` | property | Same as `transpose()` |
| `mT` | property | Swap the last two axes (batched matrix transpose) |
| `squeeze` | `() -> Array` | Remove size-1 dims |
| `expand_dims` | `(axis) -> Array` | Add size-1 dim |
| `pad` | `(pad_width, value) -> Array` | Pad array |
| `broadcast_to` | `(shape) -> Array` | Materialize to a broadcast shape |
| `copy` | `() -> Array` | Deep copy |

```python
A = rm.Array.rand(4, 3)
B = A.reshape([3, 4])
C = A.flatten()       # shape (12,)
D = A.t()             # shape (3, 4)
E = A.transpose()     # same as t() and A.T

# 3-D batch of matrices: transpose() reverses ALL axes, like NumPy.
B3 = rm.Array.rand(8, 4, 3)
B3.transpose().shape  # (3, 4, 8)
B3.mT.shape           # (8, 3, 4)  last two axes only
B3.swapaxes(-1, -2).shape  # (8, 3, 4)
F = rm.Array([1.0, 2.0, 3.0]).broadcast_to((2, 3))  # shape (2, 3)
```

## Sorting and Searching

| Method | Signature | Description |
|--------|-----------|-------------|
| `searchsorted` | `(values: Array) -> list[int]` | Insertion indices for `values` in a sorted array (left side) |
| `argsort` | `() -> list[int]` | Indices that sort the flat array ascending |
| `argsort_desc` | `() -> list[int]` | Indices that sort the flat array descending |
| `sort` | `() -> Array` | Return an ascending sorted copy |
| `sort_desc` | `() -> Array` | Return a descending sorted copy |
| `sort_inplace` | `() -> Array` | Sort the receiver in place (flattened to 1-D) and return the sorted array |
| `value_counts` | `() -> (values, counts)` | Count occurrences of each unique value |

```python
a = rm.Array([3.0, 1.0, 2.0])

print(a.argsort_desc())                   # [0, 2, 1]
print(a.sort_inplace().to_list())         # [1.0, 2.0, 3.0]
print(a.to_list())                        # [1.0, 2.0, 3.0]  (a itself is now sorted)

sorted_a = rm.Array([1.0, 2.0, 3.0])
print(sorted_a.searchsorted(rm.Array([2.5])))  # [2]

print(rm.Array([1.0, 1.0, 2.0]).value_counts())  # ([1.0, 2.0], [2, 1])
```

::: tip
`sort_inplace` flattens multi-dimensional input to 1-D, sorts the receiver in
place, and returns the sorted array. Use `sort()` when you only need a sorted
copy and want to keep the original order.
:::

## Activation Functions

| Method | Description |
|--------|-------------|
| `relu()` | ReLU |
| `sigmoid()` | Sigmoid |
| `tanh()` | Tanh |
| `gelu()` | GELU |
| `elu()` | ELU |
| `selu()` | SELU |
| `swish()` | Swish |
| `mish()` | Mish |
| `softplus()` | Softplus |
| `hardswish()` | Hardswish |
| `leaky_relu(alpha)` | Leaky ReLU |
| `softmax()` | Softmax |
| `log_softmax()` | Log softmax |

```python
A = rm.Array([-2.0, -1.0, 0.0, 1.0, 2.0])
print(A.relu().to_list())      # [0, 0, 0, 1, 2]
print(A.sigmoid().to_list())   # [0.12, 0.27, 0.5, 0.73, 0.88]
print(A.gelu().to_list())      # [-0.045, -0.16, 0, 0.84, 1.95]
```

## Derivatives (for manual backprop)

| Method | Description |
|--------|-------------|
| `relu_deriv()` | d(relu)/d(x) |
| `sigmoid_deriv()` | d(sigmoid)/d(x) |
| `gelu_deriv()` | d(gelu)/d(x) |
| `leaky_relu_deriv(alpha)` | d(leaky_relu)/d(x) |
| `swish_deriv()` | d(swish)/d(x) |
| `log_softmax_deriv()` | d(log_softmax)/d(x) |
| `clamp_deriv()` | d(clamp)/d(x) |
| `sqrt_deriv()` | d(sqrt)/d(x) |
| `mse_grad(target)` | d(MSE)/d(x) |
| `softmax_ce_grad(labels)` | d(CE)/d(logits) |
| `softmax_jvp(v)` | JVP for softmax |

## Normalization

| Method | Signature | Description |
|--------|-----------|-------------|
| `batch_norm` | `(mu, sigma, gamma, beta) -> Array` | Batch normalization |
| `layer_norm` | `(eps) -> Array` | Layer normalization |
| `dropout` | `(p) -> Array` | Dropout |
| `normalize` | `() -> Array` | L2 normalize |

## Loss Functions (inference, returns float)

| Method | Signature | Description |
|--------|-----------|-------------|
| `mse_loss` | `(target) -> float` | MSE loss |
| `mae_loss` | `(target) -> float` | MAE loss |
| `huber_loss` | `(target, delta) -> float` | Huber loss |
| `binary_cross_entropy` | `(target) -> float` | BCE |
| `cross_entropy_loss` | `(labels) -> float` | CE from logits |

```python
pred = rm.Array([0.9, 0.1, 0.8])
target = rm.Array([1.0, 0.0, 1.0])
print(pred.mse_loss(target))          # 0.02

# cross_entropy_loss takes (N, C) logits and N class labels
logits = rm.Array([[0.9, 0.1], [0.1, 0.8], [0.2, 0.7]])
print(logits.cross_entropy_loss([1, 1, 0]))  # 0.849
```

## Linear Algebra

| Method | Signature | Description |
|--------|-----------|-------------|
| `matmul` | `(other) -> Array` | Matrix multiply |
| `matmul_trans` | `(v) -> Vector` | A @ v^T (Array × Vector) |
| `solve` | `(b) -> Array` | Solve Ax = b |
| `inv` | `() -> Array` | Inverse |
| `det` | `() -> float` | Determinant |
| `qr` | `() -> (Q, R)` | QR decomposition |
| `svd` | `() -> (U, S, V)` | SVD |
| `eigh` | `() -> (vals, vecs)` | Eigendecomposition; raises `ValueError` if not symmetric |
| `cholesky` | `() -> Array` | Cholesky decomposition |
| `pseudo_inv` | `(rcond=None) -> Array` | Moore-Penrose inverse |
| `trace` | `() -> float` | Trace |
| `rank` | `(tol=None) -> int` | Matrix rank |
| `norm_frobenius` | `() -> float` | Frobenius norm |
| `covariance` | `() -> Array` | Covariance matrix |
| `correlation_matrix` | `() -> Array` | Correlation matrix |
| `gram_matrix` | `() -> Array` | Gram matrix |
| `is_symmetric` | `() -> bool` | Check symmetry |
| `is_positive_definite` | `() -> bool` | Check positive definiteness |

```python
import rmath as rm

A = rm.Array([[4.0, 2.0], [1.0, 3.0]])

# solve Ax = b
b = rm.Array([[1.0], [2.0]])
x = A.solve(b)             # [[-0.1], [0.7]]

# inverse and determinant
inv_A = A.inv()             # [[0.3, -0.2], [-0.1, 0.4]]
d = A.det()                 # 10.0

# QR decomposition
Q, R = A.qr()

# SVD
U, S, V = A.svd()

# eigendecomposition (symmetric matrix only)
B = rm.Array([[4.0, 2.0], [2.0, 3.0]])
vals, vecs = B.eigh()

# Cholesky (positive definite matrix only)
L = B.cholesky()            # lower triangular

# other
A.trace()                   # 7.0
A.rank()                    # 2
A.norm_frobenius()          # 5.48
A.pseudo_inv()              # Moore-Penrose
A.covariance()              # covariance matrix
A.gram_matrix()             # A @ A^T
A.is_symmetric()            # True for B
A.is_positive_definite()    # True for B

# matmul_trans: A @ v^T
v = rm.Vector([1.0, 2.0])
result = A.matmul_trans(v)  # [6.0, 8.0]
```

## Pooling

| Method | Signature | Description |
|--------|-----------|-------------|
| `max_pool2d` | `(kernel_size) -> Array` | Max pooling over the last two axes |
| `avg_pool2d` | `(kernel_size) -> Array` | Average pooling over the last two axes |

The stride equals `kernel_size`. Leading axes are kept, so NCHW input of shape
`(N, C, H, W)` gives `(N, C, H/k, W/k)`. Both sizes pooled must be divisible by `kernel_size`.

## Interop

```python
import rmath as rm
import numpy as np
import torch

a = rm.Array([[1.0, 2.0], [3.0, 4.0]])

# Direct constructor (no .from_ needed)
rm.Array(np_arr)              # numpy -> rmath
rm.Array(torch_tensor)        # torch -> rmath
rm.Array(vector)              # Vector -> Array (column)
rm.Array(vector32)            # Vector32 -> Array (column)

# Reverse: numpy/torch accept rmath directly
np_arr = np.array(a)          # rmath -> numpy
t = torch.tensor(a)           # rmath -> torch

# Explicit conversion
np_arr = a.to_numpy()         # rmath -> numpy (writable copy)
view = a.to_numpy(copy=False) # read-only view sharing memory, no copy
a = rm.Array.from_numpy(arr)  # numpy -> rmath
t = a.to_torch()              # rmath -> torch
a = rm.Array.from_torch(t)    # torch -> rmath

# Move the buffer into NumPy (consumes the Array; copies if the buffer is shared)
zc = a.to_numpy_zc()

# JAX (if installed)
# rm.Array(jax_array)          # jax -> rmath
# a.to_jax()                   # rmath -> jax
# rm.Array.from_jax(arr)       # jax -> rmath

# pandas
import pandas as pd
df = pd.DataFrame({'a': [1.0, 2.0], 'b': [3.0, 4.0]})
rm.Array.from_dataframe(df)   # DataFrame -> Array
a.to_dataframe()              # Array -> DataFrame

# Python builtins
a.to_list()                   # [[1.0, 2.0], [3.0, 4.0]]
a.to_flat_list()              # [1.0, 2.0, 3.0, 4.0]
rm.Array.from_list([1.0, 2.0, 3.0, 4.0], [2, 2])  # flat + shape

# Type casting
a.to_f32()                    # f32 Array
a.to_f64()                    # f64 Array

# Vector conversion
v = a.into_vector()           # Array -> Vector (f64), any shape becomes column
v32 = a.into_vector32()       # Array -> Vector32 (f32)
arr = v.into_array()          # Vector -> Array (column)
```

| Method | Signature | Description |
|--------|-----------|-------------|
| `to_numpy` | `(copy=True) -> ndarray` | Convert to NumPy. `copy=False` returns a read-only view without copying when possible |
| `to_numpy_zc` | `() -> ndarray` | Moves the buffer into NumPy (consumes Array; copies if shared) |
| `to_list` | `() -> list` | To Python list |
| `to_flat_list` | `() -> list` | Flat Python list |
| `to_torch` | `() -> Tensor` | To PyTorch tensor |
| `to_jax` | `() -> jax.Array` | To JAX array |
| `to_f32` | `() -> Array` | Cast to f32 |
| `to_f64` | `() -> Array` | Cast to f64 |
| `to_dataframe` | `() -> DataFrame` | To pandas DataFrame |
| `to_series` | `() -> Series` | To pandas Series |
| `from_numpy` | `(ndarray) -> Array` | From NumPy |
| `from_torch` | `(tensor) -> Array` | From PyTorch tensor |
| `from_jax` | `(array) -> Array` | From JAX array |
| `from_dataframe` | `(df) -> Array` | From pandas DataFrame |
| `from_list` | `(flat_list, shape) -> Array` | From flat list + shape |
| `into_vector` | `() -> Vector` | To Vector (f64) |
| `into_vector32` | `() -> Vector32` | To Vector32 (f32) |

## Serialization

```python
import rmath as rm

a = rm.Array.rand(3, 3)

# rmath native (fastest)
a.save("model.rmath")
loaded = rm.Array.load("model.rmath")

# raw binary (for mmap)
a.save_bin("model.bin")
loaded = rm.Array.load_bin("model.bin", 3, 3)

# CSV (no header)
a.save_csv("model.csv")
loaded = rm.Array.load_csv("model.csv")

# CSV with a header row (returns column names too)
# loaded, columns = rm.Array.load_csv_with_header("data.csv")

# safetensors
a.save_safetensors("model.safetensors", "weight")
loaded = rm.Array.load_safetensors("model.safetensors", "weight")

# NumPy .npy / .npz
a.save_npy("model.npy")
loaded = rm.Array.load_npy("model.npy")
a.save_npz("model.npz", {"weight": a})
loaded = rm.Array.load_npz("model.npz")["weight"]
```

| Method | Signature | Description |
|--------|-----------|-------------|
| `save` | `(path)` | Save to .rmath format |
| `save_bin` | `(path)` | Save raw f64 binary |
| `save_csv` | `(path)` | Save CSV |
| `save_npy` | `(path)` | Save NumPy `.npy` |
| `save_npz` | `(path, arrays)` | Save NumPy `.npz` archive |
| `save_safetensors` | `(path, key)` | Save safetensors (needs key) |
| `load` | `(path) -> Array` | Load .rmath (static) |
| `load_bin` | `(path, rows, cols, dtype="float64") -> Array` | Load raw binary (static) |
| `load_csv` | `(path) -> Array` | Load CSV (static) |
| `load_csv_with_header` | `(path) -> (Array, list[str])` | Load CSV with header (static) |
| `load_npy` | `(path) -> Array` | Load NumPy `.npy` (static) |
| `load_npz` | `(path) -> dict` | Load NumPy `.npz` (static) |
| `load_safetensors` | `(path, key) -> Array` | Load safetensors (static) |

Arrays can also be pickled and copied, so they can be passed to `multiprocessing`.

## Misc

```python
import rmath as rm
import numpy as np

a = rm.Array.rand(3, 3)

# lazy pipeline
lazy = a.lazy().mul(2.0).abs()
result = lazy.execute()

# memory
a.estimated_bytes()   # includes overhead
a.memory_bytes()      # raw data only

# sklearn integration
a.sklearn_shape()     # (3, 3)
a.validate_sklearn()  # None if ok

# gather by index
idx = np.array([0, 2])
a.take(idx)           # rows 0 and 2

# set single element
a.set_element_flat(0, 99.0)   # set flat index 0 to 99.0

# conditional set (the mask must be an ArrayBool, not a list)
mask = rm.array.ArrayBool([True, False, True, False, True, False, True, False, True])
a.where_scalar(mask, -1.0)    # where True -> keep, where False -> -1.0

# linear interpolation
a.lerp_scalar(1.0, 0.5)       # lerp each element toward 1.0 by 0.5
```

| Method | Signature | Description |
|--------|-----------|-------------|
| `lazy` | `() -> LazyArray` | Convert to lazy evaluation |
| `estimated_bytes` | `() -> int` | Memory usage (with overhead) |
| `memory_bytes` | `() -> int` | Memory usage (raw data) |
| `sklearn_shape` | `() -> tuple` | Reshape for sklearn |
| `validate_sklearn` | `() -> None` | Validate sklearn-compatible |
| `take` | `(indices) -> Array` | Gather by index |
| `set_element_flat` | `(idx, val)` | Set flat index |
| `where_scalar` | `(cond, val)` | Conditional set |
| `lerp_scalar` | `(other, t)` | Linear interpolation |
