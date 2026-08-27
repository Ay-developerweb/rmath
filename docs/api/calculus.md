# rmath.calculus

Automatic differentiation, integration, root-finding — 1 class, 4 functions.

```python
import rmath.calculus as calc
```

## Classes

### Dual

Dual number for forward-mode automatic differentiation.

```python
x = calc.Dual(2.0, 1.0)  # value=2.0, derivative=1.0
y = x * x + 3.0 * x
print(y.val)    # 10.0 (value)
print(y.der)    # 7.0 (derivative at x=2)
```

## Integration

| Function | Signature | Description |
|----------|-----------|-------------|
| `integrate_trapezoidal` | `(f, a, b, n) -> float` | Trapezoidal rule |
| `integrate_simpson` | `(f, a, b, n) -> float` | Simpson's rule |
| `integrate_simpson_array` | `(f, a, b, n) -> float` | Simpson's rule (array variant) |

## Root-Finding

| Function | Signature | Description |
|----------|-----------|-------------|
| `find_root_newton` | `(f, df, x0, tol, max_iter) -> float` | Newton's method |

## Usage

```python
import rmath.calculus as calc
import math

# Integration
result = calc.integrate_trapezoidal(math.sin, 0.0, math.pi, 1000)
print(result)  # ~2.0

result = calc.integrate_simpson(math.exp, 0.0, 1.0, 100)
print(result)  # ~1.718...

# Newton's method: find root of x^2 - 2 = 0
f = lambda x: x**2 - 2.0
df = lambda x: 2.0 * x
root = calc.find_root_newton(f, df, 1.0, 1e-10, 100)
print(root)  # ~1.4142... (√2)

# Forward-mode autodiff
x = calc.Dual(3.0, 1.0)
y = x ** 2 + 2.0 * x + 1.0
print(f"f(3) = {y.val}, f'(3) = {y.der}")
# f(3) = 16.0, f'(3) = 8.0
```
