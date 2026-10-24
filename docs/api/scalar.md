# rmath.scalar

Scalar math functions, 3 classes, 68 functions, 8 constants.

```python
import rmath.scalar as sc

print(sc.sqrt(2.0))       # 1.4142...
print(sc.sin(sc.pi / 2))  # 1.0
print(sc.log(2.71828))    # 0.9999...
```

## Module Overview

64 module-level functions, 8 constants, 3 classes (Scalar, Complex, LazyPipeline).

The module-level functions are direct Rust calls -- comparable to Python's `math`
module in speed. For LazyPipeline loop fusion (28-122x faster), see
[LazyPipeline](/api/scalar-pipeline).

---

## Arithmetic

### div

```python
rs.div(a, b) -> float
```

Division. Inputs are promoted, so integers are accepted and the result is
always a float.

```python
import rmath.scalar as rs

print('div(10.0, 4.0) =', rs.div(10.0, 4.0))
print('div(7, 2)      =', rs.div(7, 2))
```

```
div(10.0, 4.0) = 2.5
div(7, 2)      = 3.5
```

### sub

```python
rs.sub(a, b) -> float
```

Subtraction.

```python
import rmath.scalar as rs

print('sub(10.0, 4.0) =', rs.sub(10.0, 4.0))
```

```
sub(10.0, 4.0) = 6.0
```

---

## Power & Logarithm

### sqrt

```python
sc.sqrt(x) -> float
```

Square root.

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `float`: Square root of `x`.

- **Example:**

```python
import rmath.scalar as sc

sc.sqrt(4.0)
# 2.0
```

### cbrt

```python
sc.cbrt(x) -> float
```

Cube root.

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `float`: Cube root of `x`.

- **Example:**

```python
import rmath.scalar as sc

sc.cbrt(8.0)
# 2.0
```

### pow

```python
sc.pow(x, y) -> float
```

x raised to the power y. Alias for `x**y`.

- **Args:**
    - `x` (float): Base.
    - `y` (float): Exponent.

- **Returns:**
    - `float`: `x` raised to `y`.

- **Example:**

```python
import rmath.scalar as sc

sc.pow(2.0, 3.0)
# 8.0
```

### exp

```python
sc.exp(x) -> float
```

e raised to the power x.

- **Args:**
    - `x` (float): Exponent.

- **Returns:**
    - `float`: e^x.

- **Example:**

```python
import rmath.scalar as sc

sc.exp(1.0)
# 2.718281828459045
```

### exp2

```python
sc.exp2(x) -> float
```

2 raised to the power x.

- **Args:**
    - `x` (float): Exponent.

- **Returns:**
    - `float`: 2^x.

- **Example:**

```python
import rmath.scalar as sc

sc.exp2(3.0)
# 8.0
```

### expm1

```python
sc.expm1(x) -> float
```

e^x - 1. Accurate for values of `x` close to zero.

- **Args:**
    - `x` (float): Exponent.

- **Returns:**
    - `float`: e^x - 1.

- **Example:**

```python
import rmath.scalar as sc

sc.expm1(0.0)
# 0.0
```

### log

```python
sc.log(x, base=None) -> float
```

Logarithm of `x`. If `base` is provided, returns log base `base` of `x`.

- **Args:**
    - `x` (float): Input value.
    - `base` (float, optional): Logarithm base. Defaults to natural log.

- **Returns:**
    - `float`: Logarithm of `x`.

- **Example:**

```python
import rmath.scalar as sc

sc.log(8.0, 2.0)
# 3.0
```

### log2

```python
sc.log2(x) -> float
```

Base-2 logarithm.

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `float`: log2(x).

- **Example:**

```python
import rmath.scalar as sc

sc.log2(8.0)
# 3.0
```

### log10

```python
sc.log10(x) -> float
```

Base-10 logarithm.

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `float`: log10(x).

- **Example:**

```python
import rmath.scalar as sc

sc.log10(100.0)
# 2.0
```

### log1p

```python
sc.log1p(x) -> float
```

ln(1 + x). Accurate for values of `x` close to zero.

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `float`: ln(1 + x).

- **Example:**

```python
import rmath.scalar as sc

sc.log1p(0.0)
# 0.0
```

### logsumexp2

```python
sc.logsumexp2(x, y) -> float
```

log(2^x + 2^y). Useful in log-space arithmetic.

- **Args:**
    - `x` (float): First exponent.
    - `y` (float): Second exponent.

- **Returns:**
    - `float`: log2(2^x + 2^y).

- **Example:**

```python
import rmath.scalar as sc

sc.logsumexp2(1.0, 2.0)
# 2.3133...
```

### inv_sqrt

```python
sc.inv_sqrt(x) -> float
```

1 / sqrt(x).

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `float`: Reciprocal of the square root.

- **Example:**

```python
import rmath.scalar as sc

sc.inv_sqrt(4.0)
# 0.5
```

---

## Trigonometry

### sin

```python
sc.sin(x) -> float
```

Sine of `x` (radians).

- **Args:**
    - `x` (float): Angle in radians.

- **Returns:**
    - `float`: sin(x).

- **Example:**

```python
import rmath.scalar as sc

sc.sin(1.0)
# 0.8414709848078965
```

### cos

```python
sc.cos(x) -> float
```

Cosine of `x` (radians).

- **Args:**
    - `x` (float): Angle in radians.

- **Returns:**
    - `float`: cos(x).

- **Example:**

```python
import rmath.scalar as sc

sc.cos(0.0)
# 1.0
```

### tan

```python
sc.tan(x) -> float
```

Tangent of `x` (radians).

- **Args:**
    - `x` (float): Angle in radians.

- **Returns:**
    - `float`: tan(x).

- **Example:**

```python
import rmath.scalar as sc

sc.tan(0.0)
# 0.0
```

### asin

```python
sc.asin(x) -> float
```

Arcsine of `x`.

- **Args:**
    - `x` (float): Input value in [-1, 1].

- **Returns:**
    - `float`: Arcsine in radians.

- **Example:**

```python
import rmath.scalar as sc

sc.asin(0.5)
# 0.5235987755982988
```

### acos

```python
sc.acos(x) -> float
```

Arccosine of `x`.

- **Args:**
    - `x` (float): Input value in [-1, 1].

- **Returns:**
    - `float`: Arccosine in radians.

- **Example:**

```python
import rmath.scalar as sc

sc.acos(0.5)
# 1.0471975511965979
```

### atan

```python
sc.atan(x) -> float
```

Arctangent of `x`.

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `float`: Arctangent in radians.

- **Example:**

```python
import rmath.scalar as sc

sc.atan(1.0)
# 0.7853981633974483
```

### atan2

```python
sc.atan2(y, x) -> float
```

Arctangent of y/x, using the signs of both arguments to determine the correct
quadrant.

- **Args:**
    - `y` (float): y-coordinate.
    - `x` (float): x-coordinate.

- **Returns:**
    - `float`: Angle in radians in [-pi, pi].

- **Example:**

```python
import rmath.scalar as sc

sc.atan2(1.0, 1.0)
# 0.7853981633974483
```

---

## Hyperbolic

### sinh

```python
sc.sinh(x) -> float
```

Hyperbolic sine of `x`.

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `float`: sinh(x).

- **Example:**

```python
import rmath.scalar as sc

sc.sinh(1.0)
# 1.1752011936438014
```

### cosh

```python
sc.cosh(x) -> float
```

Hyperbolic cosine of `x`.

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `float`: cosh(x).

- **Example:**

```python
import rmath.scalar as sc

sc.cosh(0.0)
# 1.0
```

### tanh

```python
sc.tanh(x) -> float
```

Hyperbolic tangent of `x`.

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `float`: tanh(x).

- **Example:**

```python
import rmath.scalar as sc

sc.tanh(1.0)
# 0.7615941559557649
```

### asinh

```python
sc.asinh(x) -> float
```

Inverse hyperbolic sine of `x`.

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `float`: asinh(x).

- **Example:**

```python
import rmath.scalar as sc

sc.asinh(1.0)
# 0.881373587019543
```

### acosh

```python
sc.acosh(x) -> float
```

Inverse hyperbolic cosine of `x`.

- **Args:**
    - `x` (float): Input value >= 1.0.

- **Returns:**
    - `float`: acosh(x).

- **Example:**

```python
import rmath.scalar as sc

sc.acosh(1.5)
# 0.9624236501192069
```

### atanh

```python
sc.atanh(x) -> float
```

Inverse hyperbolic tangent of `x`.

- **Args:**
    - `x` (float): Input value in (-1, 1).

- **Returns:**
    - `float`: atanh(x).

- **Example:**

```python
import rmath.scalar as sc

sc.atanh(0.5)
# 0.5493061443340549
```

---

## Rounding

### ceil

```python
sc.ceil(x) -> float
```

Round toward positive infinity.

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `float`: Smallest integer >= x.

- **Example:**

```python
import rmath.scalar as sc

sc.ceil(2.3)
# 3.0
```

### floor

```python
sc.floor(x) -> float
```

Round toward negative infinity.

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `float`: Largest integer <= x.

- **Example:**

```python
import rmath.scalar as sc

sc.floor(2.7)
# 2.0
```

### round

```python
sc.round(x) -> float
```

Round to the nearest integer, rounding halfway cases away from zero.

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `float`: Rounded value.

- **Example:**

```python
import rmath.scalar as sc

sc.round(2.5)
# 3.0
```

### round_half_even

```python
sc.round_half_even(x) -> float
```

Banker's rounding. Round to the nearest integer, rounding halfway cases to the
nearest even integer.

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `float`: Rounded value.

- **Example:**

```python
import rmath.scalar as sc

sc.round_half_even(2.5)
# 2.0
```

### trunc

```python
sc.trunc(x) -> float
```

Truncate toward zero.

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `float`: Truncated value.

- **Example:**

```python
import rmath.scalar as sc

sc.trunc(2.9)
# 2.0
```

---

## Distance & Interpolation

### hypot

```python
sc.hypot(x, y) -> float
```

Euclidean distance: sqrt(x^2 + y^2).

- **Args:**
    - `x` (float): First component.
    - `y` (float): Second component.

- **Returns:**
    - `float`: sqrt(x^2 + y^2).

- **Example:**

```python
import rmath.scalar as sc

sc.hypot(3.0, 4.0)
# 5.0
```

### hypot_3d

```python
sc.hypot_3d(x, y, z) -> float
```

3D Euclidean distance: sqrt(x^2 + y^2 + z^2).

- **Args:**
    - `x` (float): First component.
    - `y` (float): Second component.
    - `z` (float): Third component.

- **Returns:**
    - `float`: sqrt(x^2 + y^2 + z^2).

- **Example:**

```python
import rmath.scalar as sc

sc.hypot_3d(1.0, 2.0, 2.0)
# 3.0
```

### lerp

```python
sc.lerp(a, b, t) -> float
```

Linear interpolation between `a` and `b` at parameter `t`.

- **Args:**
    - `a` (float): Start value.
    - `b` (float): End value.
    - `t` (float): Interpolation parameter.

- **Returns:**
    - `float`: a + (b - a) * t.

- **Example:**

```python
import rmath.scalar as sc

sc.lerp(0.0, 10.0, 0.5)
# 5.0
```

### clamp

```python
sc.clamp(x, lo, hi) -> float
```

Clamp `x` to the range [lo, hi].

- **Args:**
    - `x` (float): Input value.
    - `lo` (float): Lower bound.
    - `hi` (float): Upper bound.

- **Returns:**
    - `float`: `x` clamped to [lo, hi].

- **Example:**

```python
import rmath.scalar as sc

sc.clamp(15.0, 0.0, 10.0)
# 10.0
```

### copysign

```python
sc.copysign(x, y) -> float
```

Value with the magnitude of `x` and the sign of `y`.

- **Args:**
    - `x` (float): Magnitude.
    - `y` (float): Sign source.

- **Returns:**
    - `float`: `x` with sign of `y`.

- **Example:**

```python
import rmath.scalar as sc

sc.copysign(1.0, -2.0)
# -1.0
```

### signum

```python
sc.signum(x) -> float
```

Sign of `x`: -1.0, 0.0, or 1.0.

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `float`: -1.0, 0.0, or 1.0.

- **Example:**

```python
import rmath.scalar as sc

sc.signum(3.0)
# 1.0
```

### fma

```python
sc.fma(a, b, c) -> float
```

Fused multiply-add: a * b + c. Computed with a single rounding step.

- **Args:**
    - `a` (float): First multiplier.
    - `b` (float): Second multiplier.
    - `c` (float): Addend.

- **Returns:**
    - `float`: a * b + c.

- **Example:**

```python
import rmath.scalar as sc

sc.fma(2.0, 3.0, 1.0)
# 7.0
```

### fmod

```python
sc.fmod(x, y) -> float
```

Floating-point remainder of x / y.

- **Args:**
    - `x` (float): Dividend.
    - `y` (float): Divisor.

- **Returns:**
    - `float`: Remainder of x / y.

- **Example:**

```python
import rmath.scalar as sc

sc.fmod(7.0, 3.0)
# 1.0
```

### remainder

```python
sc.remainder(x, y) -> float
```

IEEE 754 remainder of x / y.

- **Args:**
    - `x` (float): Dividend.
    - `y` (float): Divisor.

- **Returns:**
    - `float`: IEEE remainder.

- **Example:**

```python
import rmath.scalar as sc

sc.remainder(7.0, 3.0)
# 1.0
```

### root

```python
sc.root(x, n) -> float
```

nth root of `x`. `n` must be an integer.

- **Args:**
    - `x` (float): Input value.
    - `n` (int): Root index.

- **Returns:**
    - `float`: x^(1/n).

- **Example:**

```python
import rmath.scalar as sc

sc.root(8.0, 3)
# 2.0
```

---

## Angle Conversion

### degrees

```python
sc.degrees(x) -> float
```

Convert radians to degrees.

- **Args:**
    - `x` (float): Angle in radians.

- **Returns:**
    - `float`: Angle in degrees.

- **Example:**

```python
import rmath.scalar as sc

sc.degrees(3.14159)
# 180.000...
```

### radians

```python
sc.radians(x) -> float
```

Convert degrees to radians.

- **Args:**
    - `x` (float): Angle in degrees.

- **Returns:**
    - `float`: Angle in radians.

- **Example:**

```python
import rmath.scalar as sc

sc.radians(180.0)
# 3.141592653589793
```

---

## IEEE-754

### isfinite

```python
sc.isfinite(x) -> bool
```

Return True if `x` is neither infinity nor NaN.

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `bool`: True if finite.

- **Example:**

```python
import rmath.scalar as sc

sc.isfinite(1.0)
# True
```

### isinf

```python
sc.isinf(x) -> bool
```

Return True if `x` is positive or negative infinity.

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `bool`: True if infinite.

- **Example:**

```python
import rmath.scalar as sc

sc.isinf(float('inf'))
# True
```

### isnan

```python
sc.isnan(x) -> bool
```

Return True if `x` is NaN (not a number).

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `bool`: True if NaN.

- **Example:**

```python
import rmath.scalar as sc

sc.isnan(float('nan'))
# True
```

### isclose

```python
sc.isclose(a, b) -> bool
```

Return True if `a` and `b` are approximately equal.

- **Args:**
    - `a` (float): First value.
    - `b` (float): Second value.

- **Returns:**
    - `bool`: True if approximately equal.

- **Example:**

```python
import rmath.scalar as sc

sc.isclose(1.0, 1.0001)
# False
```

### nextafter

```python
sc.nextafter(x, y) -> float
```

Next representable float from `x` toward `y`.

- **Args:**
    - `x` (float): Starting value.
    - `y` (float): Direction.

- **Returns:**
    - `float`: Next representable float.

- **Example:**

```python
import rmath.scalar as sc

sc.nextafter(1.0, 2.0)
# 1.0000000000000002
```

### ulp

```python
sc.ulp(x) -> float
```

Unit in the last place of `x`. The gap between `x` and the next representable
float.

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `float`: The ULP of `x`.

- **Example:**

```python
import rmath.scalar as sc

sc.ulp(1.0)
# 2.220446049250313e-16
```

### frexp

```python
sc.frexp(x) -> tuple
```

Decompose `x` into mantissa and exponent: x = mantissa * 2^exponent.

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `tuple[float, int]`: (mantissa, exponent) where 0.5 <= abs(mantissa) < 1.

- **Example:**

```python
import rmath.scalar as sc

sc.frexp(8.0)
# (0.5, 4)
```

### is_integer

```python
sc.is_integer(x) -> bool
```

Return True if `x` is an integer value (has no fractional part).

- **Args:**
    - `x` (float): Input value.

- **Returns:**
    - `bool`: True if integer.

- **Example:**

```python
import rmath.scalar as sc

sc.is_integer(3.0)
# True
```

---

## Number Theory

### factorial

```python
sc.factorial(n) -> int
```

Factorial of `n` (n!).

- **Args:**
    - `n` (int): Non-negative integer.

- **Returns:**
    - `int`: n!.

- **Example:**

```python
import rmath.scalar as sc

sc.factorial(5)
# 120
```

### gcd

```python
sc.gcd(a, b) -> int
```

Greatest common divisor of `a` and `b`.

- **Args:**
    - `a` (int): First integer.
    - `b` (int): Second integer.

- **Returns:**
    - `int`: Greatest common divisor.

- **Example:**

```python
import rmath.scalar as sc

sc.gcd(12, 8)
# 4
```

### lcm

```python
sc.lcm(a, b) -> int
```

Least common multiple of `a` and `b`.

- **Args:**
    - `a` (int): First integer.
    - `b` (int): Second integer.

- **Returns:**
    - `int`: Least common multiple.

- **Example:**

```python
import rmath.scalar as sc

sc.lcm(4, 6)
# 12
```

### is_prime

```python
sc.is_prime(n) -> bool
```

Return True if `n` is a prime number.

- **Args:**
    - `n` (int): Integer to test.

- **Returns:**
    - `bool`: True if prime.

- **Example:**

```python
import rmath.scalar as sc

sc.is_prime(7)
# True
```

### is_power_of_two

```python
sc.is_power_of_two(n) -> bool
```

Return True if `n` is a power of two.

- **Args:**
    - `n` (int): Integer to test.

- **Returns:**
    - `bool`: True if power of two.

- **Example:**

```python
import rmath.scalar as sc

sc.is_power_of_two(8)
# True
```

### next_power_of_two

```python
sc.next_power_of_two(n) -> int
```

Smallest power of two greater than or equal to `n`.

- **Args:**
    - `n` (int): Integer.

- **Returns:**
    - `int`: Next power of two.

- **Example:**

```python
import rmath.scalar as sc

sc.next_power_of_two(5)
# 8
```

---

## Constants

| Name | Value |
|------|-------|
| `sc.pi` | 3.141592653589793 |
| `sc.e` | 2.718281828459045 |
| `sc.tau` | 6.283185307179586 |
| `sc.sqrt2` | 1.4142135623730951 |
| `sc.ln2` | 0.6931471805599453 |
| `sc.ln10` | 2.302585092994046 |
| `sc.inf` | float('inf') |
| `sc.nan` | float('nan') |

---

## Classes

| Class | Description |
|-------|-------------|
| `Scalar` | Immutable scalar wrapper |
| `Complex` | Complex number |
| `LazyPipeline` | Chainable lazy operations with loop fusion |

> Module-level functions are direct Rust calls -- comparable to Python's `math`
> module in speed. For loop fusion (28-122x faster), see
> [LazyPipeline](/api/scalar-pipeline).
