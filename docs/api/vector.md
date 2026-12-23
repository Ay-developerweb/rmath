# vector (module)

1-D vector operations — creation, math, reductions, and interop.

## Import

```python
import rmath.vector as rv   # module
import rmath as rm           # also works
```

## Classes

| Class | Backing | Description |
|-------|---------|-------------|
| `Vector` | f64 | 64-bit float vector |
| `Vector32` | f32 | 32-bit float vector (same API as Vector) |
| `VectorInt` | i64 | 64-bit integer vector |
| `VectorInt32` | i32 | 32-bit integer vector |
| `VectorBool` | 1-bit packed | Boolean mask vector (64x smaller than f64, 8x smaller than a NumPy `bool` array) |
| `ComplexVector` | f64 pairs | Complex numbers (to_mags, to_phases) |

### Aliases

These names are the **same class objects**, not subclasses:

| Alias | Canonical |
|-------|-----------|
| `Float32Vector` | `Vector32` |
| `IntVector` | `VectorInt` |
| `Int32Vector` | `VectorInt32` |

`VectorBool` is a distinct class, not an alias.

### Iterators

`iter()` on any vector returns a lightweight iterator. You rarely need to
name these directly, but they are what `type(iter(v))` reports:

| Iterator | Produced by |
|----------|-------------|
| `VectorIter` | `iter(Vector)` |
| `Vector32Iter` | `iter(Vector32)` |
| `VectorIntIter` | `iter(VectorInt)` |
| `VectorInt32Iter` | `iter(VectorInt32)` |
| `VectorBoolIter` | `iter(VectorBool)` — yields Python `bool` |

```python
import rmath.vector as rv

v = rv.Vector([1.0, 2.0, 3.0])
it = iter(v)
print('iter type', type(it).__name__)
print('next     ', next(it), next(it))
print('list(v)  ', list(v))
```

```
iter type VectorIter
next      1.0 2.0
list(v)   [1.0, 2.0, 3.0]
```

## Random

`rmath.vector` re-exports the stateless RNG functions. They return
`VectorInt`.

| Function | Signature |
|----------|-----------|
| `permutation` | `(n, seed=None) -> VectorInt` |
| `integers` | `(low, high, n, seed=None) -> VectorInt` |
| `randint` | `(low, high, n, seed=None) -> VectorInt` — alias of `integers` |
| `choice` | `(n, size=None, replace=True, seed=None) -> VectorInt` |
| `manual_seed` | `(seed) -> None` |

```python
import rmath.vector as rv

p = rv.permutation(6, seed=11)
print('perm    ', p, type(p).__name__)
i = rv.integers(0, 100, 4, seed=11)
print('integers', i, type(i).__name__)
c = rv.choice(50, size=3, seed=11)
print('choice  ', c, type(c).__name__)
print('manual_seed:', rv.manual_seed(11))
```

```
perm     VectorInt([0, 5, 2, 4, 3, 1], dtype=int64) VectorInt
integers VectorInt([6, 75, 62, 13], dtype=int64) VectorInt
choice   VectorInt([3, 37, 31], dtype=int64) VectorInt
manual_seed: None
```

::: tip Generator is array-only
The stateful `Generator` class lives in `rmath.array`, not `rmath.vector`.
See [RNG / Generators](/api/rng).
:::

## Creation

| Function | Signature | Returns |
|----------|-----------|---------|
| `zeros` | `(n, dtype=None) -> Vector` | Zeros |
| `ones` | `(n, dtype=None) -> Vector` | Ones |
| `full` | `(n, val) -> Vector` | Fill value |
| `arange` | `(start, stop, step) -> VectorInt` | Range (int). With float arguments it returns a float `Vector`, see "Lazy ranges" below |
| `range` | `(start, stop, step) -> VectorInt` | Range (int) |
| `linspace` | `(start, stop, num) -> Vector` | Evenly spaced |
| `rand` | `(n, seed=None) -> Vector` | Uniform [0, 1) |
| `randn` | `(n, seed=None) -> Vector` | Standard normal |
| `rand_seeded` | `(n, seed) -> Vector` | Seeded uniform |
| `randn_seeded` | `(n, seed) -> Vector` | Seeded normal |
| `from_numpy` | `(arr) -> Vector` | From numpy array |

```python
import rmath.vector as rv
import numpy as np

rv.zeros(5)           # [0.0, 0.0, 0.0, 0.0, 0.0]
rv.ones(3)            # [1.0, 1.0, 1.0]
rv.full(3, 7.0)       # [7.0, 7.0, 7.0]
rv.arange(0, 5, 1)    # VectorInt [0, 1, 2, 3, 4]
rv.linspace(0.0, 1.0, 5)  # [0.0, 0.25, 0.5, 0.75, 1.0]
rv.rand(5)            # random [0, 1)
rv.randn(5)           # standard normal
rv.rand_seeded(5, 42) # reproducible
rv.from_numpy(np.array([1.0, 2.0, 3.0]))
```

## Math

Element-wise operations on Vector.

| Function | Description |
|----------|-------------|
| `abs` | Absolute value |
| `sin`, `cos`, `tan` | Trigonometry |
| `acos`, `asin`, `atan` | Inverse trig |
| `cosh`, `sinh` | Hyperbolic |
| `exp`, `exp2`, `expm1` | Exponential |
| `log`, `log2`, `log10`, `log1p` | Logarithm |
| `sqrt`, `cbrt` | Roots |
| `floor`, `ceil`, `round`, `trunc` | Rounding |
| `fract` | Fractional part |
| `recip` | Reciprocal (1/x) |
| `signum` | Sign (-1, 0, 1) |

```python
import rmath.vector as rv

v = rv.Vector([1.0, 2.0, 3.0])
rv.abs(v)      # [1.0, 2.0, 3.0]
rv.sqrt(v)     # [1.0, 1.414, 1.732]
rv.sin(v)      # [0.841, 0.909, 0.141]
rv.exp(v)      # [2.718, 7.389, 20.086]
rv.log(v)      # [0.0, 0.693, 1.099]
rv.floor(v)    # [1.0, 2.0, 3.0]
rv.ceil(v)     # [1.0, 2.0, 3.0]
rv.recip(v)    # [1.0, 0.5, 0.333]
rv.cosh(v)     # [1.543, 3.762, 10.068]
rv.sinh(v)     # [1.175, 3.627, 10.018]
```

## Arithmetic

Scalar and element-wise vector operations.

| Function | Signature | Description |
|----------|-----------|-------------|
| `add_scalar` | `(v, s) -> Vector` | v + s |
| `sub_scalar` | `(v, s) -> Vector` | v - s |
| `mul_scalar` | `(v, s) -> Vector` | v * s |
| `div_scalar` | `(v, s) -> Vector` | v / s |
| `add_vec` | `(v1, v2) -> Vector` | a + b |
| `sub_vec` | `(v1, v2) -> Vector` | a - b |
| `mul_vec` | `(v1, v2) -> Vector` | a * b |
| `div_vec` | `(v1, v2) -> Vector` | a / b |
| `dot` | `(v1, v2) -> float` | Dot product |
| `pow_scalar` | `(v, e) -> Vector` | v ** s |
| `clamp` | `(v, lo, hi) -> Vector` | Clamp to [lo, hi] |

```python
import rmath.vector as rv

v = rv.Vector([1.0, 2.0, 3.0])
rv.add_scalar(v, 1.0)    # [2.0, 3.0, 4.0]
rv.mul_scalar(v, 2.0)    # [2.0, 4.0, 6.0]
rv.dot(v, v)             # 14.0
rv.clamp(v, 1.5, 2.5)   # [1.5, 2.0, 2.5]
```

## Reductions

| Function | Signature | Returns |
|----------|-----------|---------|
| `mean` | `(v) -> float` | Mean |
| `median` | `(v) -> float` | Median |
| `std_dev` | `(v) -> float` | Standard deviation |
| `variance` | `(v) -> float` | Variance |
| `pop_std_dev` | `(v) -> float` | Population std dev |
| `pop_variance` | `(v) -> float` | Population variance |
| `prod` | `(v) -> float` | Product of all elements |
| `argmax` | `(v) -> int` | Index of max |
| `argmin` | `(v) -> int` | Index of min |
| `vsum` | `(v) -> float` | Sum of all elements |
| `vmin` | `(v) -> float` | Min element |
| `vmax` | `(v) -> float` | Max element |
| `norm` | `(v) -> float` | L2 norm |
| `norm_inf` | `(v) -> float` | L-infinity norm |
| `norm_l1` | `(v) -> float` | L1 norm |
| `norm_lp` | `(v, p) -> float` | Lp norm |
| `percentile` | `(v, q) -> float` | Percentile |

```python
import rmath.vector as rv

v = rv.Vector([1.0, 2.0, 3.0, 4.0, 5.0])
rv.mean(v)          # 3.0
rv.median(v)        # 3.0
rv.std_dev(v)       # 1.581
rv.variance(v)      # 2.5
rv.argmax(v)        # 4
rv.argmin(v)        # 0
rv.vsum(v)          # 15.0
rv.vmin(v)          # 1.0
rv.vmax(v)          # 5.0
rv.norm(v)          # 7.416
rv.percentile(v, 50) # 3.0
```

## Sorting and Selection

| Function | Signature | Description |
|----------|-----------|-------------|
| `sort` | `(v) -> Vector` | Ascending sort |
| `argsort` | `(v) -> list[int]` | Indices of sorted order |
| `topk` | `(v, k, largest=True) -> tuple` | (values, indices) of top k |
| `unique` | `(v, sorted=True) -> Vector` | Unique sorted values |
| `percentile` | `(v, q) -> float` | p-th percentile |
| `median` | `(v) -> float` | Median (50th percentile) |

```python
import rmath.vector as rv

v = rv.Vector([3.0, 1.0, 4.0, 1.5, 9.0])
rv.sort(v)                      # [1.0, 1.5, 3.0, 4.0, 9.0]
rv.argsort(v)                   # [1, 3, 0, 2, 4]
values, indices = rv.topk(v, 2) # ([9.0, 4.0], [4, 2])
rv.unique(v)                    # [1.0, 1.5, 3.0, 4.0, 9.0]
rv.percentile(v, 50)            # 3.0
rv.median(v)                    # 3.0
```

## Checks

| Function | Signature | Returns |
|----------|-----------|---------|
| `isfinite` | `(v) -> list[bool]` | Per-element finite check |
| `isinf` | `(v) -> list[bool]` | Per-element infinity check |
| `isnan` | `(v) -> list[bool]` | Per-element NaN check |
| `is_integer` | `(v) -> list[bool]` | Per-element integer check |
| `is_prime` | `(v) -> list[bool]` | Per-element prime check |

```python
import rmath.vector as rv

rv.isfinite(rv.Vector([1.0, float('inf'), 2.0]))  # [True, False, True]
rv.is_prime(rv.Vector([7.0, 11.0, 4.0]))           # [True, True, False]
```

## Interop

| Function | Signature | Description |
|----------|-----------|-------------|
| `from_numpy` | `(arr) -> Vector` | NumPy array to Vector |

```python
import rmath.vector as rv
import numpy as np

v = rv.from_numpy(np.array([1.0, 2.0, 3.0]))
a = v.into_array()       # Vector -> Array (column)
```

## See Also

- [Vector class](vector-class.md) — instance methods for Vector/Vector32
- [VectorInt class](vector-int.md) — integer vector operations


## Masks

`gt_mask`, `lt_mask` and `eq_mask` return a `VectorBool` on integer vectors and a
0.0/1.0 `Vector` on float vectors (`Vector32` for `Vector32`). Every consumer accepts
both, plus NumPy boolean arrays and lists of bools:
`filter_by_mask`, `filter_by_masks` (any mix of mask types), `where_`.
For large data the bit-packed form is smaller and faster downstream; get it with
`v.gt_mask(t).astype(bool)`. `astype` accepts the Python types `bool`, `float` and `int`
as well as strings.

`nbytes` is available on every vector type, and `nonzero()` on `Vector`/`Vector32`
as well as `VectorBool`.

## Lazy ranges

`rv.arange(0.0, n, 1.0)` with float arguments returns a float `Vector` backed by a
range description instead of an allocated buffer: it costs a few bytes whatever `n` is,
and indexing, slicing, `sum`, `min` and `max` work without materializing it. Most other
operations (arithmetic, comparisons, masks) materialize a normal dense `Vector`.
