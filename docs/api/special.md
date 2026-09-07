# rmath.special

Special mathematical functions.

```python
from rmath.special import gamma, ln_gamma, erf

print(gamma(5.0))     # 24.0 (4!)
print(erf(1.0))       # 0.8427...
print(ln_gamma(10.0)) # 12.8018...
```

## Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `gamma` | `(x) -> float` | Gamma function |
| `ln_gamma` | `(x) -> float` | Natural log of gamma |
| `erf` | `(x) -> float` | Error function |

::: tip
`ln_gamma(x)` is useful for large arguments where gamma(x) would overflow.
:::
