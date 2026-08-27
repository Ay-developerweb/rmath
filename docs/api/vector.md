# rmath.vector

1D parallel vector engine — 75 functions, 5 classes.

```python
from rmath import Vector
```

## Classes

### Vector

f64 vector with parallel operations via Rayon. All operations release the GIL.

```python
v = Vector([1.0, 2.0, 3.0])
print(v.mean())    # 2.0
print(v + v)       # Vector([2.0, 4.0, 6.0])
```

### Vector32

f32 variant — same API as Vector, half memory.

### ComplexVector

Complex number vector.

### Float32Vector

Alias for Vector32.

### VectorIter

Iterator over Vector elements.

## Creation

| Function | Signature | Description |
|----------|-----------|-------------|
| `zeros` | `(n: int) -> Vector` | Vector of zeros |
| `ones` | `(n: int) -> Vector` | Vector of ones |
| `full` | `(n: int, val: float) -> Vector` | Fill with value |
| `arange` | `(stop) -> Vector` | Range [0, stop) |
| `range` | `(start, stop, step=1) -> Vector` | Custom range |
| `linspace` | `(start, stop, n) -> Vector` | Evenly spaced |
| `rand` | `(n: int) -> Vector` | Uniform [0, 1) |
| `randn` | `(n: int) -> Vector` | Standard normal |
| `rand_seeded` | `(n, seed) -> Vector` | Seeded uniform |
| `randn_seeded` | `(n, seed) -> Vector` | Seeded normal |
| `from_numpy` | `(arr) -> Vector` | From NumPy array |

## Arithmetic

| Function | Signature | Description |
|----------|-----------|-------------|
| `add_vec` | `(a, b) -> Vector` | Element-wise add |
| `sub_vec` | `(a, b) -> Vector` | Element-wise subtract |
| `mul_vec` | `(a, b) -> Vector` | Element-wise multiply |
| `div_vec` | `(a, b) -> Vector` | Element-wise divide |
| `add_scalar` | `(v, s) -> Vector` | Add scalar to all |
| `sub_scalar` | `(v, s) -> Vector` | Subtract scalar |
| `mul_scalar` | `(v, s) -> Vector` | Multiply by scalar |
| `div_scalar` | `(v, s) -> Vector` | Divide by scalar |
| `pow_scalar` | `(v, s) -> Vector` | Raise to power |
| `dot` | `(a, b) -> float` | Dot product |

## Reductions (parallel)

| Function | Signature | Description |
|----------|-----------|-------------|
| `vsum` | `(v) -> float` | Sum of elements |
| `prod` | `(v) -> float` | Product of elements |
| `mean` | `(v) -> float` | Arithmetic mean |
| `median` | `(v) -> float` | Median |
| `std_dev` | `(v) -> float` | Sample std dev (ddof=1) |
| `variance` | `(v) -> float` | Sample variance (ddof=1) |
| `pop_std_dev` | `(v) -> float` | Population std dev |
| `pop_variance` | `(v) -> float` | Population variance |
| `vmin` | `(v) -> float` | Minimum |
| `vmax` | `(v) -> float` | Maximum |
| `argmin` | `(v) -> int` | Index of minimum |
| `argmax` | `(v) -> int` | Index of maximum |
| `sum_range` | `(v, start, end) -> float` | Sum of slice |
| `norm` | `(v) -> float` | Euclidean norm |
| `norm_l1` | `(v) -> float` | L1 norm |
| `norm_inf` | `(v) -> float` | L-infinity norm |
| `norm_lp` | `(v, p) -> float` | Lp norm |

## Transforms

| Function | Signature | Description |
|----------|-----------|-------------|
| `sort` | `(v) -> Vector` | Sorted copy |
| `argsort` | `(v) -> Vector[int]` | Sort indices |
| `topk` | `(v, k) -> Vector` | K largest |
| `unique` | `(v) -> Vector` | Unique values |
| `percentile` | `(v, p) -> float` | Percentile |

## Element-wise Math

| Function | Signature | Description |
|----------|-----------|-------------|
| `abs` | `(v) -> Vector` | Absolute value |
| `signum` | `(v) -> Vector` | Sign (-1, 0, 1) |
| `recip` | `(v) -> Vector` | Reciprocal (1/x) |
| `ceil` | `(v) -> Vector` | Ceiling |
| `floor` | `(v) -> Vector` | Floor |
| `trunc` | `(v) -> Vector` | Truncate |
| `round` | `(v) -> Vector` | Round |
| `fract` | `(v) -> Vector` | Fractional part |
| `clamp` | `(v, low, high) -> Vector` | Clamp to range |
| `sqrt` | `(v) -> Vector` | Square root |
| `cbrt` | `(v) -> Vector` | Cube root |
| `exp` | `(v) -> Vector` | e^x |
| `exp2` | `(v) -> Vector` | 2^x |
| `expm1` | `(v) -> Vector` | e^x - 1 |
| `log` | `(v) -> Vector` | Natural log |
| `log2` | `(v) -> Vector` | Base-2 log |
| `log10` | `(v) -> Vector` | Base-10 log |
| `log1p` | `(v) -> Vector` | ln(1+x) |
| `sin` | `(v) -> Vector` | Sine |
| `cos` | `(v) -> Vector` | Cosine |
| `tan` | `(v) -> Vector` | Tangent |
| `asin` | `(v) -> Vector` | Arcsine |
| `acos` | `(v) -> Vector` | Arccosine |
| `atan` | `(v) -> Vector` | Arctangent |
| `sinh` | `(v) -> Vector` | Hyperbolic sine |
| `cosh` | `(v) -> Vector` | Hyperbolic cosine |
| `tanh` | `(v) -> Vector` | Hyperbolic tangent |

## Predicates

| Function | Signature | Description |
|----------|-----------|-------------|
| `isfinite` | `(v) -> Vector[bool]` | Element-wise finite check |
| `isinf` | `(v) -> Vector[bool]` | Element-wise infinity check |
| `isnan` | `(v) -> Vector[bool]` | Element-wise NaN check |
| `is_integer` | `(v) -> Vector[bool]` | Element-wise integer check |
| `is_prime` | `(n: int) -> bool` | Primality test |

## Operator Overloading

Vector supports `+`, `-`, `*`, `/`, `**`, `%`, `//`, unary `-`, `abs()`, `==`, `!=`, `<`, `<=`, `>`, `>=`, `len()`, `repr()`, `str()`, `getitem` (indexing), `iter`.
