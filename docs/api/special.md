# rmath.special

Special mathematical functions.

```python
from rmath.special import gamma, ln_gamma, erf

print(gamma(5.0))     # 24.0 (4!)
print(erf(1.0))       # 0.8427...
print(ln_gamma(10.0)) # 12.8018...
```

## Functions

### gamma(x) -> float

Gamma function: Gamma(x) = (x-1)! for positive integers.

```python
from rmath.special import gamma

gamma(5.0)    # 24.0  (= 4!)
gamma(0.5)    # 1.7725... (sqrt(pi))
gamma(1.0)    # 1.0
```

### ln_gamma(x) -> float

Natural logarithm of the gamma function. Use this instead of `log(gamma(x))` when `x` is large — `gamma(170)` overflows f64, but `ln_gamma(170)` works fine.

```python
from rmath.special import ln_gamma

ln_gamma(5.0)    # 3.1781... (= ln(24))
ln_gamma(10.0)   # 12.8018...
```

### erf(x) -> float

Gaussian error function: erf(x) = (2/sqrt(pi)) * integral from 0 to x of e^(-t^2) dt.

```python
from rmath.special import erf

erf(0.0)    # 0.0
erf(1.0)    # 0.8427...
erf(2.0)    # 0.9953...
```
