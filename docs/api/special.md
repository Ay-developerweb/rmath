# rmath.special

Special mathematical functions — 3 functions.

```python
import rmath.special as sp
```

## Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `gamma` | `(x: float) -> float` | Gamma function Γ(x) |
| `ln_gamma` | `(x: float) -> float` | Natural log of gamma: ln(Γ(x)) |
| `erf` | `(x: float) -> float` | Error function |

## Usage

```python
import rmath.special as sp

print(sp.gamma(5.0))      # 24.0 (4!)
print(sp.ln_gamma(5.0))   # 3.178...
print(sp.erf(0.0))        # 0.0
print(sp.erf(1.0))        # 0.8427...
```

## Notes

- `gamma(x)` is defined for all x except non-positive integers.
- `ln_gamma(x)` is useful for large arguments where Γ(x) would overflow.
- `erf(x)` is the Gauss error function, related to the normal CDF.
