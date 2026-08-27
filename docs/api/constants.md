# rmath.constants

Mathematical and physical constants — 20 constants.

```python
import rmath.constants as c
```

## Constants

| Name | Value | Description |
|------|-------|-------------|
| `PI` | 3.141592653589793 | π |
| `TAU` | 6.283185307179586 | 2π |
| `E` | 2.718281828459045 | Euler's number |
| `SQRT_2` | 1.4142135623730951 | √2 |
| `SQRT_3` | 1.7320508075688772 | √3 |
| `SQRT_5` | 2.23606797749979 | √5 |
| `SQRT_1_2` | 0.7071067811865476 | √(1/2) |
| `LN_2` | 0.6931471805599453 | ln(2) |
| `LN_10` | 2.302585092994046 | ln(10) |
| `LOG2_E` | 1.4426950408889634 | log₂(e) |
| `LOG10_E` | 0.4342944819032518 | log₁₀(e) |
| `PHI` | 1.618033988749895 | Golden ratio |
| `EPSILON_F64` | 2.220446049250313e-16 | Machine epsilon (f64) |
| `EPSILON_F32` | 1.1920929e-7 | Machine epsilon (f32) |
| `MAX_F64` | 1.7976931348623157e308 | Max f64 |
| `MAX_F32` | 3.4028235e38 | Max f32 |
| `MIN_POSITIVE_F64` | 2.2250738585072014e-308 | Min positive f64 |
| `NAN` | nan | Not a number |
| `INF` | inf | Positive infinity |
| `NEG_INF` | -inf | Negative infinity |

## Usage

```python
import rmath.constants as c

print(c.PI)
print(c.E)
print(c.EPSILON_F64)
```
