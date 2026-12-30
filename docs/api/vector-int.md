# VectorInt (class)

1-D contiguous array of i64 values. Supports cross-type arithmetic with Vector and Vector32.

## Import

```python
import rmath as rm

vi = rm.VectorInt([1, 2, 3])
```

## Construction

| Method | Signature | Description |
|--------|-----------|-------------|
| `__init__` | `(list[int]) -> VectorInt` | From Python list |
| `VectorInt.zeros` | `(n)` | n zeros |
| `VectorInt.ones` | `(n)` | n ones |
| `VectorInt.full` | `(n, val)` | Fill value |
| `VectorInt.arange` | `(start, stop, step)` | Range |

```python
import rmath as rm

vi = rm.VectorInt([1, 2, 3, 4, 5])
rm.VectorInt.zeros(5)          # [0, 0, 0, 0, 0]
rm.VectorInt.ones(3)           # [1, 1, 1]
rm.VectorInt.full(3, 7)        # [7, 7, 7]
rm.VectorInt.arange(0, 10, 2)  # [0, 2, 4, 6, 8]
```

## Attributes

| Attribute | Description |
|-----------|-------------|
| `shape` | `(n,)` |
| `size` | Number of elements |
| `ndim` | Always 1 |
| `dtype` | `"int64"` |

```python
vi = rm.VectorInt([1, 2, 3])
vi.shape   # (3,)
vi.size    # 3
vi.dtype   # "int64"
```

## Operators

| Op | Result |
|----|--------|
| `vi + vi` | Element-wise add |
| `vi - vi` | Element-wise subtract |
| `vi * vi` | Element-wise multiply |
| `vi // s` | Floor divide |
| `vi % s` | Modulo |
| `-vi` | Negate |
| `abs(vi)` | Absolute value |
| `len(vi)` | Number of elements |
| `vi[i]` | Index |
| `vi[i:j]` | Slice |

Cross-type arithmetic promotes to the higher precision type:

| Op | Result | Rule |
|----|--------|------|
| `Vector + VectorInt` | `Vector` | f64 wins |
| `VectorInt + Vector` | `Vector` | f64 wins |
| `Vector32 + VectorInt` | `Vector32` | f32 wins |
| `VectorInt + Vector32` | `Vector32` | f32 wins |

```python
vi = rm.VectorInt([1, 2, 3, 4, 5])
(vi + vi).to_list()   # [2, 4, 6, 8, 10]
(vi // 2).to_list()   # [0, 1, 1, 2, 2]
(vi % 2).to_list()    # [1, 0, 1, 0, 1]

# Cross-type: higher precision wins
v = rm.Vector([1.5, 2.5, 3.5, 4.5, 5.5])
(vi + v).to_list()    # [2.5, 4.5, 6.5, 8.5, 10.5]  (Vector)
(v + vi).to_list()    # [2.5, 4.5, 6.5, 8.5, 10.5]  (Vector)

v32 = rm.Vector32([1.0, 2.0, 3.0, 4.0, 5.0])
(vi + v32).dtype      # float32 (Vector32)
```

In-place division (`div_`, `div_scalar_`, `/=`) floors like `//`. A fractional divisor raises `TypeError`.

## Reductions

| Method | Returns | Description |
|--------|---------|-------------|
| `sum()` | `int` | Sum |
| `max()` | `int` | Max |
| `min()` | `int` | Min |
| `argmax()` | `int` | Index of max |
| `argmin()` | `int` | Index of min |
| `dot(other)` | `int` | Dot product |

```python
vi = rm.VectorInt([1, 2, 3, 4, 5])
vi.sum()     # 15
vi.max()     # 5
vi.min()     # 1
vi.argmax()  # 4
vi.argmin()  # 0
vi.dot(vi)   # 55
```

## Math

| Method | Returns | Description |
|--------|---------|-------------|
| `sin()` | `Vector` | Sin (returns float) |
| `cos()` | `Vector` | Cos (returns float) |
| `tan()` | `Vector` | Tan (returns float) |
| `cosh()` | `Vector` | Hyperbolic cos |
| `sinh()` | `Vector` | Hyperbolic sin |
| `tanh()` | `Vector` | Hyperbolic tan |
| `exp()` | `Vector` | Exponential |
| `exp2()` | `Vector` | 2^x |
| `expm1()` | `Vector` | exp(x) - 1 |
| `log()` | `Vector` | Natural log |
| `log2()` | `Vector` | Log base 2 |
| `log10()` | `Vector` | Log base 10 |
| `log1p()` | `Vector` | log(1 + x) |
| `sqrt()` | `Vector` | Square root |
| `cbrt()` | `Vector` | Cube root |
| `recip()` | `Vector` | Reciprocal (1/x) |
| `signum()` | `Vector` | Sign (-1, 0, 1) |
| `floor()` | `Vector` | Floor |
| `ceil()` | `Vector` | Ceil |
| `round()` | `Vector` | Round |
| `trunc()` | `Vector` | Truncate |
| `fract()` | `Vector` | Fractional part |
| `sigmoid()` | `Vector` | Sigmoid |

```python
vi = rm.VectorInt([1, 2, 3, 4, 5])
vi.sin().to_list()     # [0.841, 0.909, 0.141, ...]
vi.exp().to_list()     # [2.718, 7.389, 20.086, ...]
vi.cosh().to_list()    # [1.543, 3.762, 10.068, ...]
vi.exp2().to_list()    # [2.0, 4.0, 8.0, 16.0, 32.0]
vi.log2().to_list()    # [0.0, 1.0, 1.585, 2.0, 2.322]
vi.cbrt().to_list()    # [1.0, 1.260, 1.442, ...]
vi.sigmoid().to_list() # [0.731, 0.881, 0.953, ...]
```

## In-place

Modifies the VectorInt in place.

| Method | Description |
|--------|-------------|
| `add_(s)` | Add scalar |
| `sub_(s)` | Subtract scalar |
| `mul_(s)` | Multiply scalar |
| `div_(s)` | Divide scalar |

```python
vi = rm.VectorInt([1, 2, 3, 4, 5])
vi.copy().add_(1).to_list()   # [2, 3, 4, 5, 6]
vi.copy().mul_(2).to_list()   # [2, 4, 6, 8, 10]
```

## Integer-Specific

| Method | Returns | Description |
|--------|---------|-------------|
| `floordiv` | `VectorInt` | Floor divide |
| `modulo` | `VectorInt` | Modulo |
| `is_negative` | `list[bool]` | Per-element < 0 |
| `is_positive` | `list[bool]` | Per-element > 0 |
| `is_zero` | `list[bool]` | Per-element == 0 |
| `is_prime` | `list[bool]` | Per-element prime check |
| `cumsum` | `VectorInt` | Cumulative sum |
| `cumprod` | `VectorInt` | Cumulative product |
| `cumulative_sum` | `VectorInt` | Alias for cumsum |
| `cumulative_product` | `VectorInt` | Alias for cumprod |
| `diff` | `VectorInt` | Differences |

```python
vi = rm.VectorInt([1, 2, 3, 4, 5])
vi.floordiv(2).to_list()    # [0, 1, 1, 2, 2]
vi.modulo(2).to_list()      # [1, 0, 1, 0, 1]
vi.is_positive()             # [True, True, True, True, True]
vi.is_zero()                 # [False, False, False, False, False]
vi.cumsum().to_list()        # [1, 3, 6, 10, 15]
vi.cumprod().to_list()       # [1, 2, 6, 24, 120]
vi.diff().to_list()          # [1, 1, 1, 1]
rm.VectorInt([7, 11, 4]).is_prime()  # [True, True, False]
```

## Filtering

| Method | Signature | Description |
|--------|-----------|-------------|
| `filter_by_mask` | `(mask) -> VectorInt` | Keep where mask True |
| `filter_by_masks` | `(masks) -> VectorInt` | Keep where ALL masks True |
| `filter_gt` | `(val) -> VectorInt` | Keep > val |
| `filter_lt` | `(val) -> VectorInt` | Keep < val |
| `filter_where` | `(conditions, mode="all") -> VectorInt` | Fused filter from `(vector, op, value)` tuples |
| `where_` | `(mask, other) -> VectorInt` | Element-wise conditional |
| `multi_filter_where` | `(vecs, conds, mode) -> list[VectorInt]` | Filter multiple vectors |

```python
vi = rm.VectorInt([1, 2, 3, 4, 5])
vi.filter_gt(3).to_list()     # [4, 5]
vi.filter_lt(3).to_list()     # [1, 2]

# filter_where: fused conditions, no intermediate masks
# operators: "lt", "gt", "le", "ge", "eq", "ne"
vi.filter_where([(vi, "ge", 2)]).to_list()                  # [2, 3, 4, 5]
vi.filter_where([(vi, "ge", 2), (vi, "le", 4)]).to_list()   # [2, 3, 4]
vi.filter_where([(vi, "eq", 1), (vi, "eq", 5)], "any").to_list()  # [1, 5]

# filter_by_masks: keep where ALL masks are True
m1 = vi.gt_mask(1)   # [False, True, True, True, True]
m2 = vi.lt_mask(5)   # [True, True, True, True, False]
vi.filter_by_masks([m1, m2]).to_list()  # [2, 3, 4]

# multi_filter_where: filter multiple vectors together
age = rm.VectorInt([25, 30, 35, 40, 45])
income = rm.VectorInt([40000, 120000, 80000, 200000, 60000])
spending = rm.VectorInt([5000, 9000, 7000, 15000, 3000])

age, income, spending = rm.VectorInt.multi_filter_where(
    [age, income, spending],
    [(income, "lt", 150000), (spending, "lt", 10000)]
)
# age: [25, 30, 35, 45]
# income: [40000, 120000, 80000, 60000]

# where_: element-wise conditional
other = rm.VectorInt([10, 20, 30, 40, 50])
vi.where_([True, False, True, False, True], other).to_list()  # [1, 20, 3, 40, 5]
```

## Masks

| Method | Signature | Returns |
|--------|-----------|---------|
| `eq_mask` | `(val) -> list[bool]` | Per-element == val |
| `gt_mask` | `(val) -> list[bool]` | Per-element > val |
| `lt_mask` | `(val) -> list[bool]` | Per-element < val |

```python
vi = rm.VectorInt([1, 2, 3, 4, 5])
vi.eq_mask(3)  # [False, False, True, False, False]
vi.gt_mask(3)  # [False, False, False, True, True]
vi.lt_mask(3)  # [True, True, False, False, False]
```

## Checks

| Method | Returns | Description |
|--------|---------|-------------|
| `all()` | `bool` | True if all truthy |
| `any()` | `bool` | True if any truthy |
| `isfinite()` | `list[bool]` | Per-element finite |
| `isinf()` | `list[bool]` | Per-element infinity |
| `isnan()` | `list[bool]` | Per-element NaN |
| `is_integer()` | `list[bool]` | Always True for ints |

```python
vi = rm.VectorInt([1, 2, 3])
vi.all()          # True
vi.any()          # True
vi.isfinite()     # [True, True, True]
vi.is_integer()   # [True, True, True]
```

## Shape and Sorting

| Method | Returns | Description |
|--------|---------|-------------|
| `head(n)` | `VectorInt` | First n |
| `tail(n)` | `VectorInt` | Last n |
| `reverse()` | `VectorInt` | Reversed |
| `sort()` | `VectorInt` | Ascending sort |
| `sort_desc()` | `VectorInt` | Descending sort |
| `argsort()` | `list[int]` | Sorted indices |
| `searchsorted(values)` | `list[int]` | Insertion indices in a sorted vector (left side) |
| `topk` | `tuple` | (values, indices) of top k |
| `unique()` | `VectorInt` | Unique sorted |
| `map(fn)` | `VectorInt` | Apply function |
| `zip_map(other, fn)` | `VectorInt` | Apply fn to pairs |

```python
vi = rm.VectorInt([3, 1, 4, 1, 5])
vi.sort().to_list()           # [1, 1, 3, 4, 5]
vi.sort_desc().to_list()      # [5, 4, 3, 1, 1]
vi.unique().to_list()         # [1, 3, 4, 5]
vi.head(3).to_list()          # [3, 1, 4]
vi.tail(3).to_list()          # [4, 1, 5]
vi.map(lambda x: x * 2).to_list()             # [6, 2, 8, 2, 10]
vi.zip_map(vi, lambda a, b: a + b).to_list()   # [6, 2, 8, 2, 10]

# searchsorted: insertion indices in a sorted vector (left side)
rm.VectorInt([1, 3, 5]).searchsorted([2, 4, 5])  # [1, 2, 2]
```

## Conversion

| Method | Returns | Description |
|--------|---------|-------------|
| `to_list()` | `list[int]` | To Python list |
| `tolist()` | `list[int]` | Alias |
| `to_numpy()` | `ndarray` | To numpy int64 array |
| `to_f32()` | `Vector32` | Cast to f32 |
| `to_f64()` | `Vector` | Cast to f64 |
| `astype(dtype)` | `Vector` | Cast to float |
| `copy()` | `VectorInt` | Deep copy |

```python
vi = rm.VectorInt([1, 2, 3])
vi.to_list()             # [1, 2, 3]
vi.to_numpy()            # numpy int64 array
vi.to_f32()              # Vector32
vi.to_f64()              # Vector
vi.copy()                # independent copy
```

## Type Casting

Convert between Vector, Vector32, and VectorInt:

| From | Method | To |
|------|--------|----|
| `Vector` | `to_f32()` | `Vector32` |
| `Vector` | `into_array()` | `Array` |
| `Vector` | `astype("float32")` | `Vector32` |
| `Vector32` | `to_f64()` | `Vector` |
| `Vector32` | `into_array()` | `Array` |
| `VectorInt` | `to_f32()` | `Vector32` |
| `VectorInt` | `to_f64()` | `Vector` |
| `VectorInt` | `astype("float32")` | `Vector32` |

Cross-type arithmetic automatically promotes:

```python
import rmath as rm

vi = rm.VectorInt([1, 2, 3])
v = rm.Vector([1.5, 2.5, 3.5])

(vi + v).to_list()    # [2.5, 4.5, 6.5]  (VectorInt + Vector -> Vector)
(vi * v).to_list()    # [1.5, 5.0, 10.5]
```

## See Also

- [Vector class](vector-class.md) — f64 vector with math/trig/exp
- [vector module](vector.md) — module-level functions
