# rmath.constants

Mathematical and machine constants.

```python
from rmath.constants import PI, E, TAU, SQRT_2, PHI

print(PI)      # 3.141592653589793
print(E)       # 2.718281828459045
print(TAU)     # 6.283185307179586
print(PHI)     # 1.618033988749895 (golden ratio)
```

## Mathematical Constants

| Constant | Value | Description |
|----------|-------|-------------|
| `PI` | 3.141592653589793 | pi |
| `TAU` | 6.283185307179586 | 2 * pi |
| `E` | 2.718281828459045 | Euler's number |
| `PHI` | 1.618033988749895 | Golden ratio |
| `SQRT_2` | 1.4142135623730951 | sqrt(2) |
| `SQRT_3` | 1.7320508075688772 | sqrt(3) |
| `SQRT_5` | 2.23606797749979 | sqrt(5) |
| `SQRT_1_2` | 0.7071067811865476 | sqrt(1/2) |
| `LN_2` | 0.6931471805599453 | ln(2) |
| `LN_10` | 2.302585092994046 | ln(10) |
| `LOG2_E` | 1.4426950408889634 | log2(e) |
| `LOG10_E` | 0.4342944819032518 | log10(e) |

## Machine Constants

| Constant | Value | Description |
|----------|-------|-------------|
| `EPSILON_F64` | 2.220446049250313e-16 | Machine epsilon for f64 |
| `EPSILON_F32` | 1.1920928955078125e-07 | Machine epsilon for f32 |
| `MAX_F64` | 1.7976931348623157e+308 | Max finite f64 |
| `MAX_F32` | 3.4028234663852886e+38 | Max finite f32 |
| `MIN_POSITIVE_F64` | 2.2250738585072014e-308 | Min positive normal f64 |
| `INF` | inf | Positive infinity |
| `NEG_INF` | -inf | Negative infinity |
| `NAN` | nan | Not a Number |
