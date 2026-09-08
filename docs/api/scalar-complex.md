# Complex

Complex number type with real and imaginary parts. Comparable to Python's built-in
`complex`.

```python
from rmath.scalar import Complex

c = Complex(3.0, 4.0)
print(c.re)     # 3.0
print(c.im)     # 4.0
print(abs(c))   # 5.0
```

---

## Constructor

### Complex

```python
Complex(re, im) -> Complex
```

Create a complex number from real and imaginary parts.

- **Args:**
    - `re` (float): Real part.
    - `im` (float): Imaginary part.

- **Returns:**
    - `Complex`: A new complex number `re + im*j`.

- **Example:**

```python
from rmath.scalar import Complex

c = Complex(3.0, 4.0)
print(c.re)  # 3.0
print(c.im)  # 4.0
```

### from_polar

```python
Complex.from_polar(r, theta) -> Complex
```

Construct from polar coordinates. `r` is the modulus (must be >= 0), `theta` is
the argument in radians.

- **Args:**
    - `r` (float): Modulus (non-negative).
    - `theta` (float): Argument in radians.

- **Returns:**
    - `Complex`: The complex number `r * (cos(theta) + sin(theta)*j)`.

- **Example:**

```python
from rmath.scalar import Complex

c = Complex.from_polar(1.0, 0.0)
print(c)  # (1.000000+0.000000j)
```

---

## Properties

### re

```python
c.re -> float
```

Real part. Read-write.

### im

```python
c.im -> float
```

Imaginary part. Read-write.

---

## Operators

| Operator | Example | Result |
|----------|---------|--------|
| `+` | `Complex(3,4) + Complex(1,2)` | `(4.000000+6.000000j)` |
| `-` | `Complex(3,4) - Complex(1,2)` | `(2.000000+2.000000j)` |
| `*` | `Complex(3,4) * Complex(1,2)` | `(-5.000000+10.000000j)` |
| `/` | `Complex(3,4) / Complex(1,2)` | `(2.200000-0.400000j)` |
| `**` | `Complex(0,1) ** 2` | `(-1.000000+0.000000j)` |
| `-` (neg) | `-Complex(3,4)` | `(-3.000000-4.000000j)` |
| `+` (pos) | `+Complex(3,4)` | `(3.000000+4.000000j)` |
| `abs()` | `abs(Complex(3,4))` | `5.0` |
| `==` | `Complex(3,4) == Complex(3,4)` | `True` |
| `!=` | `Complex(3,4) != Complex(1,2)` | `True` |

Mixed operations with real numbers:

```python
from rmath.scalar import Complex

print(1.0 + Complex(3,4))  # (4.000000+4.000000j)
print(2.0 * Complex(3,4))  # (6.000000+8.000000j)
```

Ordering operators (`<`, `<=`, `>`, `>=`) compare by modulus.

---

## Math Methods

### abs

```python
c.abs() -> float
```

Modulus (absolute value) |z| = sqrt(re^2 + im^2). Same as `abs(c)`.

- **Returns:**
    - `float`: The modulus of the complex number.

- **Example:**

```python
from rmath.scalar import Complex

print(Complex(3,4).abs())  # 5.0
```

### arg

```python
c.arg() -> float
```

Argument (phase angle) in radians, in (-pi, pi].

- **Returns:**
    - `float`: The angle of the complex number.

- **Example:**

```python
from rmath.scalar import Complex

print(Complex(1,0).arg())   # 0.0
print(Complex(0,1).arg())   # 1.5707963267948966
print(Complex(-1,0).arg())  # 3.141592653589793
```

### conjugate

```python
c.conjugate() -> Complex
```

Complex conjugate: `re - im*j`.

- **Returns:**
    - `Complex`: The conjugate of the complex number.

- **Example:**

```python
from rmath.scalar import Complex

print(Complex(3,4).conjugate())  # (3.000000-4.000000j)
```

### exp

```python
c.exp() -> Complex
```

Complex exponential: e^z.

- **Returns:**
    - `Complex`: e raised to the power of this complex number.

- **Example:**

```python
from rmath.scalar import Complex
import math

print(Complex(0, math.pi).exp())  # (-1.000000+0.000000j)
```

### log

```python
c.log() -> Complex
```

Natural logarithm: ln(z). Raises `ValueError` if z is zero.

- **Returns:**
    - `Complex`: The natural logarithm.

- **Example:**

```python
from rmath.scalar import Complex

print(Complex(1,0).log())  # (0.000000+0.000000j)
print(Complex(1,1).log())  # (0.346574+0.785398j)
```

### sqrt

```python
c.sqrt() -> Complex
```

Square root (principal branch).

- **Returns:**
    - `Complex`: The principal square root.

- **Example:**

```python
from rmath.scalar import Complex

print(Complex(4,0).sqrt())  # (2.000000+0.000000j)
```

### pow

```python
c.pow(other) -> Complex
```

Complex power: z^other. Raises `ValueError` if base is zero and exponent has
non-positive real part.

- **Args:**
    - `other` (Complex | float | int): Exponent.

- **Returns:**
    - `Complex`: The result of z^other.

- **Example:**

```python
from rmath.scalar import Complex

print(Complex(0,1).pow(2))   # (-1.000000+0.000000j)
print(Complex(2,0).pow(3))   # (8.000000+0.000000j)
```

### sin

```python
c.sin() -> Complex
```

Complex sine.

- **Returns:**
    - `Complex`: sin(z).

- **Example:**

```python
from rmath.scalar import Complex

print(Complex(0,0).sin())  # (0.000000+0.000000j)
```

### cos

```python
c.cos() -> Complex
```

Complex cosine.

- **Returns:**
    - `Complex`: cos(z).

- **Example:**

```python
from rmath.scalar import Complex

print(Complex(0,0).cos())  # (1.000000+0.000000j)
```

---

## Polar Coordinates

### to_polar

```python
c.to_polar() -> (float, float)
```

Convert to polar form: returns `(modulus, argument)`.

- **Returns:**
    - `tuple[float, float]`: (r, theta) where r is the modulus and theta is the
      argument in radians.

- **Example:**

```python
from rmath.scalar import Complex

print(Complex(1,0).to_polar())  # (1.0, 0.0)
```

### from_polar

```python
Complex.from_polar(r, theta) -> Complex
```

Create from polar coordinates. `r` must be >= 0.

- **Args:**
    - `r` (float): Modulus (non-negative).
    - `theta` (float): Argument in radians.

- **Returns:**
    - `Complex`: The complex number in rectangular form.

- **Example:**

```python
from rmath.scalar import Complex

print(Complex.from_polar(1.0, 0.0))  # (1.000000+0.000000j)
```

---

## Other

### bool

```python
bool(c) -> bool
```

False if both real and imaginary parts are zero, True otherwise.

- **Example:**

```python
from rmath.scalar import Complex

print(bool(Complex(0,0)))  # False
print(bool(Complex(1,0)))  # True
```

### hash

```python
hash(c) -> int
```

Hash based on the component pair. Usable in sets and as dict keys.

- **Example:**

```python
from rmath.scalar import Complex

s = {Complex(1,2), Complex(1,2), Complex(3,4)}
print(len(s))  # 2
```
