# rmath.calculus

Automatic differentiation via dual numbers and numerical integration.

```python
from rmath.calculus import Dual, find_root_newton, integrate_simpson

# Auto-diff: f(x) = x^2 + 3x + 1
x = Dual(2.0, 1.0)
y = x * x + 3 * x + 1
print(y.value)       # 11.0
print(y.derivative)  # 7.0  (2*2 + 3)
```

## Dual

Dual number for forward-mode automatic differentiation. Each Dual carries a value and a derivative, propagated through arithmetic and math operations.

```python
from rmath.calculus import Dual

x = Dual(2.0, 1.0)  # value=2.0, derivative=1.0
print(x.value)       # 2.0
print(x.derivative)  # 1.0
```

### Operators

All standard arithmetic operators propagate derivatives:

```python
from rmath.calculus import Dual

a = Dual(2.0, 1.0)
b = Dual(3.0, 0.0)

print((a + b).value)       # 5.0
print((a + b).derivative)  # 1.0

print((a * b).value)       # 6.0
print((a * b).derivative)  # 3.0  (chain rule: a.deriv * b + a * b.deriv)
```

### Math Methods

Each method returns a new Dual with updated value and derivative:

| Method | f(x) | f'(x) | Example |
|--------|-------|--------|---------|
| `sin()` | sin(x) | cos(x) | `Dual(0,1).sin()` -> val=0, der=1 |
| `cos()` | cos(x) | -sin(x) | `Dual(0,1).cos()` -> val=1, der=0 |
| `exp()` | e^x | e^x | `Dual(0,1).exp()` -> val=1, der=1 |
| `log()` | ln(x) | 1/x | `Dual(2,1).log()` -> val=0.693, der=0.5 |
| `erf()` | erf(x) | 2/sqrt(pi) * e^(-x^2) | Gaussian error function |
| `gamma()` | Gamma(x) | Gamma(x) * psi(x) | Gamma function |

```python
from rmath.calculus import Dual
import math

x = Dual(0.0, 1.0)
y = x.sin()
print(y.value)       # 0.0
print(y.derivative)  # 1.0 (cos(0) = 1)

x = Dual(2.0, 1.0)
y = x.log()
print(y.value)       # 0.6931...
print(y.derivative)  # 0.5 (1/2)
```

### Example: Polynomial Derivative

```python
from rmath.calculus import Dual

# f(x) = x^3 - 2x + 1, f'(1) = 3*1 - 2 = 1
x = Dual(1.0, 1.0)
f = x * x * x - 2 * x + 1
print(f.value)       # 0.0  (1 - 2 + 1)
print(f.derivative)  # 1.0  (3 - 2)
```

---

## Numerical Integration

### integrate_trapezoidal(x, y)

Trapezoidal rule given pre-computed x and y arrays.

- **Args:** `x` (Vector), `y` (Vector) — sampled points
- **Returns:** float — approximate integral

```python
from rmath.vector import Vector
from rmath.calculus import integrate_trapezoidal

x = Vector([0.0, 1.0, 2.0])
y = Vector([1.0, 1.0, 1.0])
print(integrate_trapezoidal(x, y))  # 2.0
```

### integrate_simpson(f, a, b, n)

Simpson's rule from a callable `f`. `n` must be even.

- **Args:** `f` (callable), `a` (float), `b` (float), `n` (int)
- **Returns:** float — approximate integral

```python
from rmath.calculus import integrate_simpson

result = integrate_simpson(lambda x: x**2, 0, 1, 100)
print(result)  # 0.3333333333333334
```

### integrate_simpson_array(y, dx)

Simpson's rule from evenly spaced y values.

- **Args:** `y` (Vector), `dx` (float) — spacing between points
- **Returns:** float — approximate integral

```python
from rmath.vector import Vector
from rmath.calculus import integrate_simpson_array

y = Vector([0.0, 1.0, 4.0])  # x^2 at x=0,1,2
print(integrate_simpson_array(y, dx=1.0))  # 2.6666666666666665
```

---

## Root Finding

### find_root_newton(f, x0, tol, max_iter)

Newton's method using `Dual` numbers for automatic derivative computation. No separate derivative function needed — `f` must accept and return a `Dual`.

- **Args:** `f` (callable), `x0` (float), `tol` (float), `max_iter` (int)
- **Returns:** float — root estimate

```python
from rmath.calculus import Dual, find_root_newton

# Solve x^2 - 2 = 0 (find sqrt(2))
f = lambda x: x * x - 2
root = find_root_newton(f, 1.5, 1e-7, 10)
print(root)  # 1.4142135623746899
```
