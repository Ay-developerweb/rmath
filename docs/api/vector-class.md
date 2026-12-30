# Vector (class)

1-D contiguous array of f64 values. `Vector32` is the f32 variant with identical API.

## Import

```python
import rmath as rm

v = rm.Vector([1.0, 2.0, 3.0])
v32 = rm.Vector32([1.0, 2.0, 3.0])  # f32 variant
```

## Construction

| Method | Signature | Description |
|--------|-----------|-------------|
| `__init__` | `(list) -> Vector` | From Python list |
| `Vector.zeros` | `(n)` | n zeros |
| `Vector.ones` | `(n)` | n ones |
| `Vector.full` | `(n, val)` | Fill value |
| `Vector.random` | `(n)` | Uniform [0, 1) |
| `Vector.randn` | `(n)` | Standard normal |
| `Vector.linspace` | `(start, stop, n)` | Evenly spaced |
| `Vector.from_numpy` | `(arr)` | From numpy array |
| `Vector.from_buffer` | `(bytes)` | From raw bytes |

```python
import rmath as rm
import numpy as np

v = rm.Vector([1.0, 2.0, 3.0])
rm.Vector.zeros(5)                    # [0.0, 0.0, 0.0, 0.0, 0.0]
rm.Vector.ones(3)                     # [1.0, 1.0, 1.0]
rm.Vector.full(3, 7.0)                # [7.0, 7.0, 7.0]
rm.Vector.random(5)                     # random [0, 1)
rm.Vector.randn(5)                    # standard normal
rm.Vector.linspace(0.0, 1.0, 5)       # [0.0, 0.25, 0.5, 0.75, 1.0]
rm.Vector.from_numpy(np.array([1.0, 2.0, 3.0]))
```

## Attributes

| Attribute | Description |
|-----------|-------------|
| `shape` | `(n,)` |
| `size` | Number of elements |
| `ndim` | Always 1 |
| `dtype` | `"float64"` (Vector) or `"float32"` (Vector32) |

```python
v = rm.Vector([1.0, 2.0, 3.0])
v.shape    # (3,)
v.size     # 3
v.ndim     # 1
v.dtype    # "float64"
```

## Operators

| Op | Result |
|----|--------|
| `v + v` | Element-wise add |
| `v - v` | Element-wise subtract |
| `v * v` | Element-wise multiply |
| `v / v` | Element-wise divide |
| `v ** s` | Power |
| `v // s` | Floor divide |
| `v % s` | Modulo |
| `-v` | Negate |
| `abs(v)` | Absolute value |
| `v + s` | Scalar add |
| `v * s` | Scalar multiply |
| `v == v` | Element-wise equality (list) |
| `len(v)` | Number of elements |
| `v[i]` | Index |
| `v[i:j]` | Slice |

```python
v = rm.Vector([1.0, 2.0, 3.0])
(v + v).to_list()   # [2.0, 4.0, 6.0]
(v * 2).to_list()   # [2.0, 4.0, 6.0]
(v ** 2).to_list()  # [1.0, 4.0, 9.0]
(v // 2).to_list()  # [0.0, 1.0, 1.0]
(v % 2).to_list()   # [1.0, 0.0, 1.0]
(-v).to_list()       # [-1.0, -2.0, -3.0]
v[0]                 # 1.0
v[1:3].to_list()     # [2.0, 3.0]
```

`a @ b` is the dot product of two vectors. `Vector()` creates an empty vector. `to_list()` and `to_numpy()` raise `MemoryError` on a range too large to hold in memory.

## Reductions

| Method | Returns | Description |
|--------|---------|-------------|
| `sum()` | `float` | Sum |
| `mean()` | `float` | Mean |
| `median()` | `float` | Median |
| `max()` | `float` | Max |
| `min()` | `float` | Min |
| `argmax()` | `int` | Index of max |
| `argmin()` | `int` | Index of min |
| `std_dev()` | `float` | Standard deviation |
| `variance()` | `float` | Variance |
| `prod()` | `float` | Product |
| `norm()` | `float` | L2 norm |
| `sum_range(start, end)` | `float` | Sum of slice [start, end) |

```python
v = rm.Vector([1.0, 2.0, 3.0, 4.0, 5.0])
v.sum()        # 15.0
v.mean()       # 3.0
v.max()        # 5.0
v.min()        # 1.0
v.argmax()     # 4
v.argmin()     # 0
v.std_dev()    # 1.581
v.prod()       # 120.0
v.norm()       # 7.416
v.sum_range(0, 3)  # 6.0
```

## Math (new)

Each returns a new Vector.

| Method | Description |
|--------|-------------|
| `sin()`, `cos()`, `tan()` | Trigonometry |
| `acos()`, `asin()`, `atan()` | Inverse trig |
| `cosh()`, `sinh()` | Hyperbolic |
| `exp()`, `exp2()`, `expm1()` | Exponential |
| `log()`, `log2()`, `log10()`, `log1p()` | Logarithm |
| `sqrt()` | Square root |
| `cbrt()` | Cube root |
| `abs()` | Absolute value |
| `floor()`, `ceil()`, `round()`, `trunc()` | Rounding |
| `fract()` | Fractional part |
| `recip()` | Reciprocal |
| `signum()` | Sign |
| `sigmoid()` | Sigmoid |
| `softmax()` | Softmax |

```python
v = rm.Vector([1.0, 2.0, 3.0])
v.sin().to_list()     # [0.841, 0.909, 0.141]
v.exp().to_list()     # [2.718, 7.389, 20.086]
v.sigmoid().to_list() # [0.731, 0.881, 0.953]
v.softmax().to_list() # [0.012, 0.032, 0.086]
```

## Math (in-place)

Modifies the Vector in place.

| Method | Description |
|--------|-------------|
| `add_(s)` | Add scalar |
| `sub_(s)` | Subtract scalar |
| `mul_(s)` | Multiply scalar |
| `div_(s)` | Divide scalar |
| `add_scalar_(s)` | Add scalar in-place |
| `sub_scalar_(s)` | Subtract scalar in-place |
| `mul_scalar_(s)` | Multiply scalar in-place |
| `div_scalar_(s)` | Divide scalar in-place |
| `sin_()` | Sin in-place |
| `cos_()` | Cos in-place |
| `exp_()` | Exp in-place |
| `sqrt_()` | Sqrt in-place |
| `abs_()` | Abs in-place |
| `clamp_(lo, hi)` | Clamp in-place |

```python
v = rm.Vector([1.0, 2.0, 3.0])
v.add_(1.0)    # [2.0, 3.0, 4.0]
v.mul_(2.0)    # [4.0, 6.0, 8.0]
v.sqrt_()      # [2.0, 2.449, 2.828]
```

## Cumulative

| Method | Returns | Description |
|--------|---------|-------------|
| `cumsum()` | `Vector` | Cumulative sum |
| `cumprod()` | `Vector` | Cumulative product |
| `diff()` | `Vector` | Differences |

```python
v = rm.Vector([1.0, 2.0, 3.0, 4.0, 5.0])
v.cumsum().to_list()   # [1.0, 3.0, 6.0, 10.0, 15.0]
v.cumprod().to_list()  # [1.0, 2.0, 6.0, 24.0, 120.0]
v.diff().to_list()     # [1.0, 1.0, 1.0, 1.0]
```

## Shape and Slicing

| Method | Returns | Description |
|--------|---------|-------------|
| `head(n)` | `Vector` | First n elements |
| `tail(n)` | `Vector` | Last n elements |
| `reverse()` | `Vector` | Reversed copy |
| `append(val)` | `Vector` | Append element |
| `extend(list)` | `Vector` | Extend elements |
| `sort()` | `Vector` | Ascending sort |
| `sort_desc()` | `Vector` | Descending sort |
| `argsort()` | `list[int]` | Sorted indices |

```python
v = rm.Vector([1.0, 2.0, 3.0, 4.0, 5.0])
v.head(3).to_list()      # [1.0, 2.0, 3.0]
v.tail(3).to_list()      # [3.0, 4.0, 5.0]
v.reverse().to_list()     # [5.0, 4.0, 3.0, 2.0, 1.0]
v.sort().to_list()        # [1.0, 2.0, 3.0, 4.0, 5.0]
v.sort_desc().to_list()   # [5.0, 4.0, 3.0, 2.0, 1.0]
v.append(6.0).to_list()   # [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
```

## Filtering

| Method | Signature | Description |
|--------|-----------|-------------|
| `filter_by_mask` | `(mask) -> Vector` | Keep where mask is True |
| `filter_by_masks` | `(masks) -> Vector` | Keep where all masks True |
| `filter_gt` | `(val) -> Vector` | Keep elements > val |
| `filter_lt` | `(val) -> Vector` | Keep elements < val |
| `filter_where` | `(conditions, mode="all") -> Vector` | Combine conditions from `(vector, op, value)` tuples, then gather matching values |
| `multi_filter_where` | `(vecs, conditions) -> list[Vector]` | Filter multiple vectors by conditions |
| `where_` | `(mask, other) -> Vector` | Element-wise: self where True, other where False |

```python
v = rm.Vector([1.0, 2.0, 3.0, 4.0, 5.0])
v.filter_by_mask([True, False, True, False, True]).to_list()  # [1.0, 3.0, 5.0]
v.filter_gt(3.0).to_list()   # [4.0, 5.0]
v.filter_lt(3.0).to_list()   # [1.0, 2.0]

# filter_where: combine conditions before gathering; avoids intermediate filtered vectors
# operators: "lt", "gt", "le", "ge", "eq", "ne"
v.filter_where([(v, "gt", 2.0)]).to_list()                  # [3.0, 4.0, 5.0]
v.filter_where([(v, "gt", 2.0), (v, "lt", 5.0)]).to_list()  # [3.0, 4.0]
v.filter_where([(v, "lt", 2.0), (v, "gt", 4.0)], "any").to_list()  # [1.0, 5.0]

# Performance note: when every condition compares this same vector to a scalar,
# direct filter_gt/filter_lt chains can be faster for small and medium vectors.
# filter_where is more useful when conditions come from separate vectors or when
# combining multiple predicates avoids repeatedly filtering/copying large inputs.

# multi_filter_where: filter multiple vectors together
# takes (list_of_vectors, list_of_conditions)
# conditions are (vector, operator, value) tuples
age = rm.Vector([25.0, 30.0, 35.0, 40.0, 45.0])
income = rm.Vector([40000.0, 120000.0, 80000.0, 200000.0, 60000.0])
spending = rm.Vector([5000.0, 9000.0, 7000.0, 15000.0, 3000.0])
score = rm.Vector([0.8, 0.9, 0.7, 0.6, 0.95])

age, income, spending, score = rm.Vector.multi_filter_where(
    [age, income, spending, score],
    [(income, "lt", 150000), (spending, "lt", 10000)]
)
# age: [25.0, 30.0, 35.0, 45.0]
# income: [40000.0, 120000.0, 80000.0, 60000.0]

# where_: element-wise conditional
other = rm.Vector([10.0, 20.0, 30.0, 40.0, 50.0])
v.where_([True, False, True, False, True], other).to_list()  # [1.0, 20.0, 3.0, 40.0, 5.0]
```

## Masks

| Method | Signature | Returns |
|--------|-----------|---------|
| `eq_mask` | `(val) -> Vector` | 1.0 where == val |
| `gt_mask` | `(val) -> Vector` | 1.0 where > val |
| `lt_mask` | `(val) -> Vector` | 1.0 where < val |

```python
v = rm.Vector([1.0, 2.0, 3.0, 4.0, 5.0])
v.eq_mask(3.0).to_list()  # [0.0, 0.0, 1.0, 0.0, 0.0]
v.gt_mask(3.0).to_list()  # [0.0, 0.0, 0.0, 1.0, 1.0]
v.lt_mask(3.0).to_list()  # [1.0, 1.0, 0.0, 0.0, 0.0]
```

## Mapping

| Method | Signature | Description |
|--------|-----------|-------------|
| `map` | `(fn) -> Vector` | Apply fn to each element |
| `zip_map` | `(other, fn) -> Vector` | Apply fn to pairs |

```python
v = rm.Vector([1.0, 2.0, 3.0])
v.map(lambda x: x * 2).to_list()             # [2.0, 4.0, 6.0]
v.zip_map(v, lambda a, b: a + b).to_list()   # [2.0, 4.0, 6.0]
```

## Utilities

| Method | Returns | Description |
|--------|---------|-------------|
| `clamp` | `Vector` | Clamp to [lo, hi] |
| `clip` | `Vector` | Alias for clamp |
| `lerp_scalar` | `Vector` | Linear interpolation toward other |
| `standardize` | `Vector` | Z-score normalization |
| `topk` | `tuple` | (values, indices) of top k |
| `unique` | `Vector` | Unique sorted values |
| `pow` | `Vector` | Power (element-wise) |
| `hypot_scalar` | `Vector` | Hypotenuse sqrt(x^2 + s^2) |
| `atan2_scalar` | `Vector` | atan2(x, s) |
| `atan2(other)` | `Vector` | atan2(x[i], other[i]) |
| `hypot(other)` | `Vector` | sqrt(x[i]^2 + other[i]^2) |
| `degrees()`, `radians()` | `Vector` | Angle conversion |
| `asinh()`, `acosh()`, `atanh()` | `Vector` | Inverse hyperbolic functions |
| `searchsorted` | `list[int]` | Insertion indices in a sorted vector (left side) |

```python
v = rm.Vector([1.0, 2.0, 3.0, 4.0, 5.0])
v.clamp(2.0, 4.0).to_list()       # [2.0, 2.0, 3.0, 4.0, 4.0]
v.clip(2.0, 4.0).to_list()        # same as clamp
v.standardize().to_list()           # z-scored
values, indices = v.topk(2)         # ([5.0, 4.0], [4, 3])
v.unique().to_list()               # [1.0, 2.0, 3.0, 4.0, 5.0]
v.pow(2).to_list()                 # [1.0, 4.0, 9.0, 16.0, 25.0]
v.hypot_scalar(1.0).to_list()      # [1.414, 2.236, 3.162, ...]
v.atan2_scalar(1.0).to_list()      # [0.785, 1.107, 1.249, ...]
v.lerp_scalar(10.0, 0.5).to_list() # [5.5, 6.0, 6.5, 7.0, 7.5]

# searchsorted: insertion indices in a sorted vector (left side)
rm.Vector([1.0, 3.0, 5.0]).searchsorted([2.0, 4.0, 5.0])  # [1, 2, 2]
```

## Conversion

| Method | Returns | Description |
|--------|---------|-------------|
| `to_list()` | `list[float]` | To Python list |
| `tolist()` | `list[float]` | Alias |
| `to_numpy()` | `ndarray` | To numpy array |
| `to_f32()` | `Vector32` | Cast to f32 |
| `into_array()` | `Array` | To Array (column) |
| `clone()` | `Vector` | Deep copy |
| `copy()` | `Vector` | Deep copy |
| `copy_to_vec()` | `list[float]` | Copy to Python list |
| `astype(dtype)` | `Vector` | Cast type ("float32", "float64") |

```python
v = rm.Vector([1.0, 2.0, 3.0])
v.to_list()             # [1.0, 2.0, 3.0]
v.to_numpy()            # numpy array
v.to_f32()              # Vector32
v.into_array()          # Array (column)
v.copy_to_vec()         # [1.0, 2.0, 3.0]
v.astype("float32")     # Vector32
```

## Type Casting

| From | Method | To |
|------|--------|----|
| `Vector` | `to_f32()` | `Vector32` |
| `Vector` | `into_array()` | `Array` |
| `Vector` | `astype("float32")` | `Vector32` |
| `Vector32` | `to_f64()` | `Vector` |
| `Vector32` | `into_array()` | `Array` |
| `VectorInt` | `to_f64()` | `Vector` |
| `VectorInt` | `to_f32()` | `Vector32` |

```python
import rmath as rm

v = rm.Vector([1.0, 2.0, 3.0])
v32 = v.to_f32()          # Vector32
a = v.into_array()        # Array

v32 = rm.Vector32([1.0, 2.0, 3.0])
v = v32.to_f64()          # Vector

vi = rm.VectorInt([1, 2, 3])
v = vi.to_f64()           # Vector
v32 = vi.to_f32()         # Vector32
```

## Checks

| Method | Returns | Description |
|--------|---------|-------------|
| `all()` | `bool` | True if all elements truthy |
| `any()` | `bool` | True if any element truthy |
| `isfinite()` | `list[bool]` | Per-element finite check |
| `isinf()` | `list[bool]` | Per-element infinity check |
| `isnan()` | `list[bool]` | Per-element NaN check |
| `is_integer()` | `list[bool]` | Per-element integer check |
| `is_prime()` | `list[bool]` | Per-element prime check |

```python
v = rm.Vector([1.0, 2.0, 3.0])
v.all()                    # True
v.any()                    # True
v.isfinite()               # [True, True, True]
rm.Vector([7.0, 11.0, 4.0]).is_prime()  # [True, True, False]
```

## Iteration

| Method | Description |
|--------|-------------|
| `chunks(n)` | Iterator over chunks of size n |
| `lazy()` | Lazy evaluation pipeline |

```python
v = rm.Vector([1.0, 2.0, 3.0, 4.0, 5.0])
for chunk in v.chunks(2):
    print(chunk.to_list())
# [1.0, 2.0]
# [3.0, 4.0]
# [5.0]
```

Vectors can be pickled and copied.

## Interop

| Method | Returns | Description |
|--------|---------|-------------|
| `from_numpy` | `Vector` | (static) From numpy |
| `from_buffer` | `Vector` | (static) From bytes |
| `into_array` | `Array` | To Array |

```python
import rmath as rm
import numpy as np

# numpy -> Vector
v = rm.Vector.from_numpy(np.array([1.0, 2.0, 3.0]))

# Vector -> Array
a = v.into_array()       # column Array

# Array -> Vector
a = rm.Array.rand(3, 3)
v = a.into_vector()       # Vector (f64)
v32 = a.into_vector32()   # Vector32 (f32)
```

## Vector32

`Vector32` has the same API as `Vector` with f32 backing. Additional methods:

| Method | Returns | Description |
|--------|---------|-------------|
| `to_f64()` | `Vector` | Cast to f64 |
| `vmax()` | `float` | Max element |
| `vmin()` | `float` | Min element |
| `vsum()` | `float` | Sum |

```python
v32 = rm.Vector32([1.0, 2.0, 3.0])
v32.dtype         # "float32"
v32.to_f64()      # Vector (f64)
v32.vmax()        # 3.0
v32.vsum()        # 6.0
```

## ComplexVector

`ComplexVector` stores `(real, imaginary)` f64 pairs and is what
`rmath.signal.fft` returns. Import it from `rmath.vector`.

| Method | Signature | Description |
|--------|-----------|-------------|
| `to_mags()` | `() -> Vector` | Magnitudes |
| `to_phases()` | `() -> Vector` | Phases (radians) |
| `mask_inplace(mask)` | `(mask: list[bool]) -> None` | Zero out elements where mask is False |

```python
import rmath.vector as rv

cv = rv.ComplexVector([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])

print(cv.to_mags().to_list())    # [4.123, 5.385, 6.708]
print(cv.to_phases().to_list())  # [1.326, 1.190, 1.107]

cv.mask_inplace([True, False, True])
print(cv.to_mags().to_list())    # [4.123, 0.0, 6.708]
```
