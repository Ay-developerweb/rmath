# rmath.vector

1D parallel vector engine with SIMD acceleration.

```python
from rmath import Vector

v = Vector([1.0, 2.0, 3.0, 4.0, 5.0])
v = Vector.random(1000)
v = Vector.zeros(1000)

print(v.mean())       # parallel reduction
print(v.std_dev())    # 2.9x faster than NumPy
print(v.sum())        # sum of all elements
```

## Classes

| Class | Description |
|-------|-------------|
| `Vector` | f64 1D vector (main class) |
| `Vector32` / `Float32Vector` | f32 variant, same API, half memory |
| `VectorInt` / `IntVector` | i64 integer vector |
| `ComplexVector` | Complex number vector |
| `VectorIter` | Iterator for vectors |

## Creation

| Method | Description |
|--------|-------------|
| `Vector(data)` | From Python list |
| `Vector.random(n)` | Random uniform [0, 1) |
| `Vector.zeros(n)` | Zeros |
| `Vector.ones(n)` | Ones |
| `Vector.from_numpy(arr)` | From NumPy array |

## Methods

| Method | Description |
|--------|-------------|
| `sum()` | Sum of all elements |
| `mean()` | Mean |
| `std_dev()` | Standard deviation |
| `variance()` | Variance |
| `min()` | Minimum value |
| `max()` | Maximum value |
| `argmin()` | Index of minimum |
| `argmax()` | Index of maximum |
| `sort()` | Return sorted copy |
| `argsort()` | Return sorted indices |
| `unique()` | Unique values |
| `topk(k)` | k largest values |
| `to_list()` | Convert to Python list |
| `to_numpy()` | Convert to NumPy array |
| `len()` | Number of elements |

## Operators

`+` `-` `*` `/` `//` `%` `**` unary `-` `abs()` `==` `!=` `<` `<=` `>` `>=` indexing, slicing, iteration.
