# rmath.calculus

Automatic differentiation and numerical integration.

```python
from rmath.calculus import Dual

x = Dual(2.0, 1.0)  # value=2.0, derivative=1.0
y = x * x + 3 * x
print(y.value)      # 10.0 (2^2 + 3*2)
print(y.derivative) # 7.0  (2*2 + 3)
```

## Classes

| Class | Description |
|-------|-------------|
| `Dual` | Dual number for automatic differentiation |

## Functions

| Function | Description |
|----------|-------------|
| `integrate_trapezoidal(f, a, b, n)` | Trapezoidal integration |
| `integrate_simpson_array(x, y)` | Simpson's rule (array input) |
| `integrate_simpson(f, a, b, n)` | Simpson's rule |
| `find_root_newton(f, df, x0, tol)` | Newton's method root finder |
