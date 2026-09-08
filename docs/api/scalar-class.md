# Scalar (class)

Immutable wrapper around a Python float. Provides method-based math API (`.sqrt()`, `.clamp()`, `.signum()`) and full operator overloading.

```python
from rmath.scalar import Scalar

x = Scalar(3.14)
print(float(x))      # 3.14
print(x.sqrt())      # 1.7720...
print(x.clamp(0, 3)) # 3.0
```

**Performance note:** Scalar wraps a Python float with PyO3 boundary crossing per operation. Individual Scalar operations are 2-5x slower than native Python float. Use Scalar for its method API (.clamp, .signum, .lerp, .is_nan, etc.), not for speed.

## Import

```python
from rmath.scalar import Scalar
```

## Constructor

Create a Scalar from a float, int, or another Scalar.

```python
Scalar(3.14)        # Scalar(3.14)
Scalar(42)          # Scalar(42.0)
Scalar(Scalar(1))   # Scalar(1.0)
```

## Conversion Protocols

### float(s)

Extract value.

```python
float(Scalar(3.14))  # 3.14
```

### int(s)

Truncate toward zero (C-style cast). Raises `ValueError` on NaN, `OverflowError` on infinity.

```python
int(Scalar(3.7))  # 3
int(Scalar(-2.9)) # -2
```

### bool(s)

False if zero or NaN.

```python
bool(Scalar(0.0))  # False
bool(Scalar(1.0))  # True
bool(Scalar(float('nan')))  # False
```

### format(s, spec)

Format specifier. Works with f-strings.

```python
format(Scalar(3.14159), ".2f")  # "3.14"
f"{Scalar(3.14):.2f}"           # "3.14"
```

### to_python()

Extract raw float.

```python
Scalar(3.14).to_python()  # 3.14
```

## Operators

### Arithmetic

All standard arithmetic operators work. Mixed operations with float and int are supported on both sides.

| Operator | Example | Result |
|----------|---------|--------|
| `+` | `Scalar(7) + Scalar(3)` | `10.0` |
| `-` | `Scalar(7) - Scalar(3)` | `4.0` |
| `*` | `Scalar(7) * Scalar(3)` | `21.0` |
| `/` | `Scalar(7) / Scalar(3)` | `2.333...` |
| `//` | `Scalar(7) // Scalar(3)` | `2.0` |
| `%` | `Scalar(7) % Scalar(3)` | `1.0` |
| `**` | `Scalar(7) ** Scalar(3)` | `343.0` |
| `-` (neg) | `-Scalar(7)` | `-7.0` |
| `+` (pos) | `+Scalar(7)` | `7.0` |
| `abs()` | `abs(Scalar(-7))` | `7.0` |

```python
Scalar(7) + Scalar(3)   # Scalar(10.0)
Scalar(7) - 3.0         # Scalar(4.0)
3.0 + Scalar(7)         # Scalar(10.0)
Scalar(7) * 3           # Scalar(21.0)
2.0 * Scalar(3.5)       # Scalar(7.0)
Scalar(10) / 4          # Scalar(2.5)
1.0 / Scalar(4.0)       # Scalar(0.25)
Scalar(10) // 3         # Scalar(3.0)
Scalar(10) % 3          # Scalar(1.0)
Scalar(2) ** 3          # Scalar(8.0)
2.0 ** Scalar(3.0)      # Scalar(8.0)
-Scalar(42.0)           # Scalar(-42.0)
abs(Scalar(-5.0))       # Scalar(5.0)
```

Division by zero raises `ZeroDivisionError` for `/`, `//`, and `%`. `Scalar(-1) ** Scalar(0.5)` returns NaN (no exception) per IEEE-754 semantics.

### Comparison

| Operator | Example | Result |
|----------|---------|--------|
| `==` | `Scalar(1.0) == Scalar(1.0)` | `True` |
| `!=` | `Scalar(1.0) != Scalar(2.0)` | `True` |
| `<` | `Scalar(1.0) < Scalar(2.0)` | `True` |
| `<=` | `Scalar(1.0) <= Scalar(1.0)` | `True` |
| `>` | `Scalar(2.0) > Scalar(1.0)` | `True` |
| `>=` | `Scalar(1.0) >= Scalar(1.0)` | `True` |

Comparison with float and int works:

```python
Scalar(1.0) == 1.0     # True
Scalar(1.0) < 2.0      # True
1.0 < Scalar(2.0)      # True
Scalar(float('nan')) == Scalar(float('nan'))  # False (IEEE-754)
```

### Hashing

Hash matches Python's float hashing, so `hash(Scalar(1.0)) == hash(1.0)`. Usable in sets and dicts.

```python
hash(Scalar(1.0))  # consistent with hash(1.0)
d = {Scalar(1.0): "one"}
d[1.0]  # "one"
```

## Math Methods

### No-argument methods

Called on self, return a new Scalar.

```python
x = Scalar(2.0)
x.sqrt()    # Scalar(1.4142135623730951)
x.cbrt()    # Scalar(1.2599210498948732)
x.exp()     # Scalar(7.38905609893065)
x.exp2()    # Scalar(4.0)
x.log()     # Scalar(0.6931471805599453)
x.log2()    # Scalar(1.0)
x.log10()   # Scalar(0.3010299956639812)
x.sin()     # Scalar(0.9092974268256817)
x.cos()     # Scalar(-0.4161468365471424)
x.tan()     # Scalar(-2.185039863261519)
x.asin()    # raises ValueError (input > 1)
x.acos()    # raises ValueError (input > 1)
x.atan()    # Scalar(1.1071487177940904)
x.sinh()    # Scalar(3.626860407847019)
x.cosh()    # Scalar(3.7621956910836314)
x.tanh()    # Scalar(0.9640275800758169)
x.asinh()   # Scalar(1.4436354751788144)
x.acosh()   # raises ValueError (input < 1)
x.atan(x)   # raised on domain errors; returns Scalar for valid input
x.abs()     # Scalar(2.0)
x.ceil()    # Scalar(2.0)
x.floor()   # Scalar(2.0)
x.round()   # Scalar(2.0)
x.trunc()   # Scalar(2.0)
x.fract()   # Scalar(0.0)
x.signum()  # Scalar(1.0)
```

| Method | Description |
|--------|-------------|
| `sqrt()` | Square root (raises `ValueError` if negative) |
| `cbrt()` | Cube root (defined for all reals) |
| `exp()` | e^x |
| `exp2()` | 2^x |
| `log()` | Natural logarithm (raises `ValueError` if non-positive) |
| `log2()` | Base-2 logarithm |
| `log10()` | Base-10 logarithm |
| `sin()` | Sine (radians) |
| `cos()` | Cosine (radians) |
| `tan()` | Tangent (radians) |
| `asin()` | Arcsine (raises `ValueError` if outside [-1, 1]) |
| `acos()` | Arccosine (raises `ValueError` if outside [-1, 1]) |
| `atan()` | Arctangent |
| `sinh()` | Hyperbolic sine |
| `cosh()` | Hyperbolic cosine |
| `tanh()` | Hyperbolic tangent |
| `asinh()` | Inverse hyperbolic sine |
| `acosh()` | Inverse hyperbolic cosine (raises `ValueError` if input < 1) |
| `atanh()` | Inverse hyperbolic tangent (raises `ValueError` if outside (-1, 1)) |
| `abs()` | Absolute value |
| `ceil()` | Round toward +infinity |
| `floor()` | Round toward -infinity |
| `round()` | Round to nearest integer, ties away from zero |
| `trunc()` | Truncate toward zero |
| `fract()` | Fractional part: `self - self.trunc()` |
| `signum()` | Sign: returns -1.0, 0.0, or 1.0 (NaN input returns NaN) |

### Methods with arguments

```python
Scalar(2).pow(3)            # Scalar(8.0)
Scalar(8).log(2)            # Scalar(3.0)
Scalar(1).atan2(1)          # Scalar(0.7853981633974483)
Scalar(3).hypot(4)          # Scalar(5.0)
Scalar(15).clamp(0, 10)     # Scalar(10.0)
Scalar(0).lerp(10, 0.5)     # Scalar(5.0)
Scalar(2.5).round()         # Scalar(3.0)
```

| Method | Args | Description |
|--------|------|-------------|
| `pow(exp)` | `exp: float` | Raise to a power (raises `ValueError` on domain error) |
| `log(base)` | `base: float` (optional) | Logarithm with arbitrary base. Natural log if omitted. |
| `atan2(x)` | `x: float` | Two-argument arctangent of `(self, x)`, returns angle in (-pi, pi] |
| `hypot(other)` | `other: float` | Numerically stable `sqrt(self^2 + other^2)` |
| `clamp(low, high)` | `low: float, high: float` | Clamp to [low, high]. Raises `ValueError` if low > high. |
| `lerp(other, t)` | `other: float, t: float` | Linear interpolation: `self + t * (other - self)`. t is not clamped. |

### atan2

Two-argument arctangent. `self` is treated as `y`, the argument is `x`.

```python
Scalar(1.0).atan2(1.0)   # Scalar(0.7853981633974483)  (pi/4)
Scalar(0.0).atan2(-1.0)  # Scalar(3.141592653589793)  (pi)
```

### hypot

Numerically stable Euclidean distance `sqrt(self^2 + other^2)`.

```python
Scalar(3.0).hypot(4.0)  # Scalar(5.0)
Scalar(5.0).hypot(12.0) # Scalar(13.0)
```

### clamp

Clamp the value to `[low, high]`. Raises `ValueError` if `low > high`.

```python
Scalar(15).clamp(0, 10)   # Scalar(10.0)
Scalar(5).clamp(0, 10)    # Scalar(5.0)
Scalar(-3).clamp(0, 10)   # Scalar(0.0)
```

### lerp

Linear interpolation: `self + t * (other - self)`. `t = 0.0` returns self, `t = 1.0` returns other. t is not clamped, so extrapolation is allowed.

```python
Scalar(0).lerp(10, 0.0)   # Scalar(0.0)
Scalar(0).lerp(10, 0.5)   # Scalar(5.0)
Scalar(0).lerp(10, 1.0)   # Scalar(10.0)
Scalar(0).lerp(10, 1.5)   # Scalar(15.0)
```

## IEEE-754 Predicates

```python
Scalar(float('nan')).is_nan()    # True
Scalar(3.14).is_nan()            # False
Scalar(float('inf')).is_inf()    # True
Scalar(float('-inf')).is_inf()   # True
Scalar(3.14).is_inf()            # False
Scalar(3.14).is_finite()         # True
Scalar(float('inf')).is_finite() # False
Scalar(float('nan')).is_finite() # False
```

| Method | Returns | Description |
|--------|---------|-------------|
| `is_nan()` | `bool` | True if NaN |
| `is_inf()` | `bool` | True if positive or negative infinity |
| `is_finite()` | `bool` | True if neither NaN nor infinite |

## NaN and Error Policy

Scalar distinguishes between *operators* and *named methods*:

1. **Operators** (`+`, `-`, `*`, `/`, `**`) follow IEEE-754 semantics strictly. They never raise exceptions for domain errors; they return NaN or inf.
2. **Named Methods** (`.sqrt()`, `.log()`, `.pow()`) are stricter. Since they represent a deliberate mathematical call, they raise `ValueError` for domain errors to help catch bugs early.

```python
# Operator: returns NaN, no exception
Scalar(-1.0) ** 0.5           # Scalar(nan)

# Method: raises ValueError
Scalar(-1.0).sqrt()           # ValueError: sqrt: domain error
Scalar(0.0).log()             # ValueError: log: domain error
```

## String Representation

```python
repr(Scalar(3.14))   # "Scalar(3.14)"
str(Scalar(3.14))    # "3.14"
f"{Scalar(3.14):.2f}"  # "3.14"
```
