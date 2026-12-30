# Compiled formulas

`rmath.scalar.compile` runs a formula written for one number over a whole `Vector`, list or 1-D NumPy array, inside Rust. Added in 0.2.4.

```python
from rmath import scalar

f = scalar.compile(lambda x: x.sin() * x + 1)

f([1.0, 2.0, 3.0])   # Vector
f(2.0)               # float
```

It is not a machine-code compiler like Numba. The function is called once, when you call `compile`, to record its operations, and Rust replays them on your data. There is no slow first call.

## Inputs and output

| Argument | Accepted |
|---|---|
| Sequence | `Vector`, `list`, `tuple`, 1-D `Array`, 1-D NumPy array |
| Single number | `int`, `float`, `Scalar`; repeated for every element |

The result is a `Vector`, or a `float` when every argument is a single number. Sequences must have the same length. Inputs must be 1-D:

```python
import numpy as np

a = np.arange(6.0).reshape(2, 3)
out = f(a.ravel()).to_numpy().reshape(a.shape)
```

## Several arguments

```python
def score(x, y):
    d = x - y
    return scalar.where(d > 0, d.sqrt(), 0)

fast_score = scalar.compile(score)
fast_score([5.0, 1.0], [1.0, 5.0]).to_list()   # [2.0, 0.0]
```

## What a formula can use

- Arithmetic: `+ - * / // % **`, unary `-`, `abs()`
- Comparisons: `< <= > >= == !=`, combined with `&`, `|`, `~`
- `scalar.where(condition, a, b)`
- Methods: `sqrt cbrt exp exp2 expm1 log log2 log10 log1p sin cos tan asin acos atan atan2 sinh cosh tanh asinh acosh atanh hypot pow clamp lerp floor ceil round trunc fract signum`

## Limits

- Use `x.sin()`, not `math.sin(x)`.
- Use `scalar.where` instead of `if`, and `&`, `|`, `~` instead of `and`, `or`, `not`. Write `(x > 0) & (x < 1)`, not `0 < x < 1`.
- `where` computes both branches for every value.
- A bare condition returns `1.0` or `0.0`.
- Invalid maths gives `nan` or `inf` instead of raising.
- Values read from outside the function are fixed when you call `compile`, and side effects such as `print` happen only once.
