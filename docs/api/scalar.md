# rmath.scalar

Scalar math — 68 functions, 3 classes, 7 constants.

```python
import rmath.scalar as rs
```

## Classes

### Scalar

High-precision f64 wrapper with operator overloading and method chaining.

```python
s = rs.Scalar(3.14)
print(float(s))        # 3.14
print(s * 2)           # Scalar(6.28)

# Method chaining (executes in Rust)
result = rs.Scalar(2.0).sin().cos().exp()
```

**Methods:** `to_python`, `is_nan`, `is_inf`, `is_finite`, `clamp`, `signum`, `lerp`, `abs`, `sqrt`, `cbrt`, `pow`, `exp`, `exp2`, `log`, `log2`, `log10`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `ceil`, `floor`, `round`, `trunc`, `fract`, `hypot`

### Complex

Complex number type.

### LazyPipeline

Loop fusion engine for chained operations.

## Functions

### Arithmetic

| Function | Signature | Description |
|----------|-----------|-------------|
| `add` | `(a: float, b: float) -> float` | Addition |
| `sub` | `(a: float, b: float) -> float` | Subtraction |
| `mul` | `(a: float, b: float) -> float` | Multiplication |
| `div` | `(a: float, b: float) -> float` | Division (raises ZeroDivisionError) |
| `fmod` | `(x: float, y: float) -> float` | C-style modulo (sign follows x) |
| `remainder` | `(x: float, y: float) -> float` | Python-style floor modulo (sign follows y) |

### Rounding

| Function | Signature | Description |
|----------|-----------|-------------|
| `ceil` | `(x: float) -> float` | Round toward +inf |
| `floor` | `(x: float) -> float` | Round toward -inf |
| `trunc` | `(x: float) -> float` | Truncate toward zero |
| `round` | `(x: float) -> float` | Round away from zero |
| `round_half_even` | `(x: float) -> float` | Banker's rounding (ties to even) |
| `signum` | `(x: float) -> float` | Sign: -1.0, 0.0, or 1.0 |
| `clamp` | `(x, low, high) -> float` | Clamp to [low, high] (raises ValueError if low > high) |
| `lerp` | `(a, b, t) -> float` | Linear interpolation: a + t * (b - a) |

### Roots & Powers

| Function | Signature | Description |
|----------|-----------|-------------|
| `sqrt` | `(x: float) -> float` | Square root (raises ValueError for x < 0) |
| `cbrt` | `(x: float) -> float` | Cube root |
| `root` | `(x: float, n: int) -> float` | Nth root (raises ValueError for even root of negative) |
| `pow` | `(x, exp) -> float` | Power (raises ValueError on domain error) |
| `inv_sqrt` | `(x: float) -> float` | 1/sqrt(x) (raises ValueError for x <= 0) |

### Exponential & Logarithmic

| Function | Signature | Description |
|----------|-----------|-------------|
| `exp` | `(x: float) -> float` | e^x |
| `exp2` | `(x: float) -> float` | 2^x |
| `expm1` | `(x: float) -> float` | e^x - 1 (accurate for small x) |
| `log` | `(x, base=None) -> float` | Logarithm (raises ValueError for x <= 0) |
| `log2` | `(x: float) -> float` | Base-2 log |
| `log10` | `(x: float) -> float` | Base-10 log |
| `log1p` | `(x: float) -> float` | ln(1+x) (accurate for small x) |
| `logsumexp2` | `(x, y) -> float` | ln(exp(x) + exp(y)) (numerically stable) |

### Trigonometric

| Function | Signature | Description |
|----------|-----------|-------------|
| `sin` | `(x: float) -> float` | Sine (radians) |
| `cos` | `(x: float) -> float` | Cosine (radians) |
| `tan` | `(x: float) -> float` | Tangent (radians) |
| `asin` | `(x: float) -> float` | Arcsine (raises ValueError for |x| > 1) |
| `acos` | `(x: float) -> float` | Arccosine (raises ValueError for |x| > 1) |
| `atan` | `(x: float) -> float` | Arctangent |
| `atan2` | `(y, x) -> float` | Two-argument arctangent |
| `hypot` | `(x, y) -> float` | sqrt(x² + y²) |

### Hyperbolic

| Function | Signature | Description |
|----------|-----------|-------------|
| `sinh` | `(x: float) -> float` | Hyperbolic sine |
| `cosh` | `(x: float) -> float` | Hyperbolic cosine |
| `tanh` | `(x: float) -> float` | Hyperbolic tangent |
| `asinh` | `(x: float) -> float` | Inverse hyperbolic sine |
| `acosh` | `(x: float) -> float` | Inverse hyperbolic cosine (raises ValueError for x < 1) |
| `atanh` | `(x: float) -> float` | Inverse hyperbolic tangent (raises ValueError for |x| >= 1) |

### Geometry & Utilities

| Function | Signature | Description |
|----------|-----------|-------------|
| `hypot_3d` | `(x, y, z) -> float` | sqrt(x² + y² + z²) (numerically stable) |
| `fma` | `(x, y, z) -> float` | Fused multiply-add: x * y + z |
| `copysign` | `(x, y) -> float` | Magnitude of x with sign of y |
| `nextafter` | `(x, y) -> float` | Next float toward y |
| `degrees` | `(x: float) -> float` | Radians to degrees |
| `radians` | `(x: float) -> float` | Degrees to radians |
| `frexp` | `(x: float) -> (float, int)` | Decompose: x = m * 2^e |
| `ulp` | `(x: float) -> float` | Unit in the last place |

### Predicates

| Function | Signature | Description |
|----------|-----------|-------------|
| `isfinite` | `(x: float) -> bool` | True if not NaN or inf |
| `isinf` | `(x: float) -> bool` | True if positive or negative infinity |
| `isnan` | `(x: float) -> bool` | True if NaN |
| `is_integer` | `(x: float) -> bool` | True if x is an integer (False for inf/nan) |
| `isclose` | `(a, b, rel_tol=1e-9, abs_tol=0.0) -> bool` | Approximate equality |

### Integer Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `factorial` | `(n: int) -> int` | n! (raises OverflowError for n > 34) |
| `gcd` | `(a: int, b: int) -> int` | Greatest common divisor |
| `lcm` | `(a: int, b: int) -> int` | Least common multiple (always positive) |
| `is_power_of_two` | `(n: int) -> bool` | True if n is a power of 2 |
| `next_power_of_two` | `(n: int) -> int` | Next power of 2 >= n |
| `is_prime` | `(n: int) -> bool` | Primality test |

### Pipeline

| Function | Signature | Description |
|----------|-----------|-------------|
| `loop_range` | `(n: int) -> LazyPipeline` | Create pipeline over range |
| `from_list` | `(data: list) -> LazyPipeline` | Create pipeline from list |
| `zeros` | `(n: int) -> LazyPipeline` | Pipeline of zeros |
| `linspace` | `(start, stop, n) -> LazyPipeline` | Evenly spaced values |

## Constants

| Name | Value |
|------|-------|
| `pi` | 3.141592653589793 |
| `e` | 2.718281828459045 |
| `tau` | 6.283185307179586 |
| `sqrt2` | 1.4142135623730951 |
| `ln2` | 0.6931471805599453 |
| `ln10` | 2.302585092994046 |
| `inf` | inf |
| `nan` | nan |
