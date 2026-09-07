# rmath.scalar

Scalar math functions, 3 classes, 68 functions, 8 constants.

```python
import rmath.scalar as sc

print(sc.sqrt(2.0))       # 1.4142...
print(sc.sin(sc.pi / 2))  # 1.0
print(sc.log(2.71828))    # 0.9999...
```

## Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `sqrt` | `(x) -> float` | Square root |
| `cbrt` | `(x) -> float` | Cube root |
| `exp` | `(x) -> float` | e^x |
| `exp2` | `(x) -> float` | 2^x |
| `log` | `(x) -> float` | Natural log |
| `log2` | `(x) -> float` | Base-2 log |
| `log10` | `(x) -> float` | Base-10 log |
| `sin` | `(x) -> float` | Sine |
| `cos` | `(x) -> float` | Cosine |
| `tan` | `(x) -> float` | Tangent |
| `asin` | `(x) -> float` | Arcsine |
| `acos` | `(x) -> float` | Arccosine |
| `atan` | `(x) -> float` | Arctangent |
| `atan2` | `(y, x) -> float` | Arctangent of y/x |
| `ceil` | `(x) -> float` | Round toward +infinity |
| `floor` | `(x) -> float` | Round toward -infinity |
| `round` | `(x) -> float` | Round to nearest integer |
| `trunc` | `(x) -> float` | Truncate toward zero |
| `hypot` | `(x, y) -> float` | Euclidean distance √(x²+y²) |
| `hypot` | `(x, y) -> float` | sqrt(x^2 + y^2) |
| `hypot_3d` | `(x, y, z) -> float` | sqrt(x^2 + y^2 + z^2) |

## Classes

| Class | Description |
|-------|-------------|
| `Scalar` | Immutable scalar wrapper |
| `Complex` | Complex number |
| `LazyPipeline` | Chainable lazy operations |
