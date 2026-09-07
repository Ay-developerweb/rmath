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

print(C.shape)    # [100, 100]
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
| `load_safetensors` | `(path) -> Array` | Load safetensors |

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
print(A.shape)    # [100, 50]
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
| `argmax` | `(axis=None)` | `float` / `Vector` | Index of max |
| `argmin` | `(axis=None)` | `float` / `Vector` | Index of min |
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
print(A.argmax(axis=1))  # Vector([1.0, 2.0, 0.0, 0.0])

# aliases (old style, still work)
A.mean_axis0()  # same as A.mean(axis=0)
A.mean_axis1()  # same as A.mean(axis=1)
A.std_axis0()   # same as A.std_dev(axis=0)
A.std_axis1()   # same as A.std_dev(axis=1)
A.var_axis0()   # same as A.variance(axis=0)
A.var_axis1()   # same as A.variance(axis=1)
```

## Shape

| Method | Signature | Description |
|--------|-----------|-------------|
| `reshape` | `(new_shape) -> Array` | Reshape |
| `flatten` | `() -> Array` | Flatten to 1D |
| `transpose` | `() -> Array` | Transpose |
| `t` | `() -> Array` | Transpose (alias) |
| `squeeze` | `() -> Array` | Remove size-1 dims |
| `expand_dims` | `(axis) -> Array` | Add size-1 dim |
| `pad` | `(pad_width, value) -> Array` | Pad array |
| `copy` | `() -> Array` | Deep copy |

```python
A = rm.Array.rand(4, 3)
B = A.reshape([3, 4])
C = A.flatten()       # shape [12]
D = A.t()             # shape [3, 4]
E = A.transpose()     # same as t()
```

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
print(pred.cross_entropy_loss([0, 1, 0]))  # -0.833
```

## Linear Algebra

| Method | Signature | Description |
|--------|-----------|-------------|
| `matmul` | `(other) -> Array` | Matrix multiply |
| `matmul_trans` | `(other) -> Array` | A @ B^T |
| `solve` | `(b) -> Array` | Solve Ax = b |
| `inv` | `() -> Array` | Inverse |
| `det` | `() -> float` | Determinant |
| `qr` | `() -> (Q, R)` | QR decomposition |
| `svd` | `() -> (U, S, V)` | SVD |
| `eigh` | `() -> (vals, vecs)` | Eigendecomposition (symmetric) |
| `cholesky` | `() -> Array` | Cholesky decomposition |
| `pseudo_inv` | `() -> Array` | Moore-Penrose inverse |
| `trace` | `() -> float` | Trace |
| `rank` | `() -> int` | Matrix rank |
| `norm_frobenius` | `() -> float` | Frobenius norm |
| `covariance` | `() -> Array` | Covariance matrix |
| `correlation_matrix` | `() -> Array` | Correlation matrix |
| `gram_matrix` | `() -> Array` | Gram matrix |
| `is_symmetric` | `() -> bool` | Check symmetry |
| `is_positive_definite` | `() -> bool` | Check positive definiteness |

## Pooling

| Method | Signature | Description |
|--------|-----------|-------------|
| `max_pool2d` | `(kernel, stride) -> Array` | 2D max pooling |
| `avg_pool2d` | `(kernel, stride) -> Array` | 2D average pooling |

## Interop

| Method | Signature | Description |
|--------|-----------|-------------|
| `to_numpy` | `() -> ndarray` | Convert to NumPy |
| `to_numpy_zc` | `() -> ndarray` | Zero-copy (consumes Array) |
| `to_list` | `() -> list` | To Python list |
| `to_flat_list` | `() -> list` | Flat Python list |
| `to_torch` | `() -> Tensor` | To PyTorch tensor |
| `to_jax` | `() -> jax.Array` | To JAX array |
| `to_f32` | `() -> Array` | Cast to f32 |
| `to_f64` | `() -> Array` | Cast to f64 |
| `to_dataframe` | `() -> DataFrame` | To pandas DataFrame |
| `to_series` | `() -> Series` | To pandas Series |
| `from_torch` | `(tensor) -> Array` | From PyTorch tensor |
| `from_jax` | `(array) -> Array` | From JAX array |
| `from_dataframe` | `(df) -> Array` | From pandas DataFrame |

## Serialization

| Method | Signature | Description |
|--------|-----------|-------------|
| `save` | `(path)` | Save to file |
| `save_bin` | `(path)` | Save binary |
| `save_csv` | `(path)` | Save CSV |
| `save_safetensors` | `(path)` | Save safetensors |
| `load_csv` | `(path) -> Array` | Load CSV (static) |
| `load_safetensors` | `(path) -> Array` | Load safetensors (static) |

## Misc

| Method | Signature | Description |
|--------|-----------|-------------|
| `lazy` | `() -> LazyArray` | Convert to lazy evaluation |
| `estimated_bytes` | `() -> int` | Memory usage |
| `memory_bytes` | `() -> int` | Memory usage |
| `sklearn_shape` | `() -> tuple` | Reshape for sklearn |
| `validate_sklearn` | `() -> bool` | Check sklearn-compatible |
| `into_vector` | `() -> Vector` | Convert to Vector (f64) |
| `into_vector32` | `() -> Vector32` | Convert to Vector32 (f32) |
| `take` | `(indices) -> Array` | Gather by index |
| `set_element_flat` | `(idx, val)` | Set flat index |
| `where_scalar` | `(cond, val)` | Conditional set |
| `lerp_scalar` | `(other, t)` | Linear interpolation |
