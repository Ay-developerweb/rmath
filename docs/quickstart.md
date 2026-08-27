# Quickstart

## Vector math

```python
from rmath import Vector

# Create vectors
v = Vector([1.0, 2.0, 3.0, 4.0, 5.0])
zeros = Vector.zeros(1000)
ones = Vector.ones(500)
linspace = Vector.linspace(0.0, 1.0, 100)

# Arithmetic (element-wise)
a = Vector([1.0, 2.0, 3.0])
b = Vector([4.0, 5.0, 6.0])
c = a + b          # [5.0, 7.0, 9.0]
c = a * b          # [4.0, 10.0, 18.0]
c = a ** 2         # [1.0, 4.0, 9.0]

# Reductions (parallel, GIL-free)
print(v.mean())       # 3.0
print(v.sum())        # 15.0
print(v.std_dev())    # 1.5811...
print(v.variance())   # 2.5
print(v.norm())       # euclidean norm

# Transcendental functions
radians = Vector([0.0, 0.5, 1.0])
sine = radians.sin()
cosine = radians.cos()
exps = Vector([1.0, 2.0, 3.0]).exp()

# Sorting
sorted_v = v.sort()          # returns sorted copy
indices = v.argsort()        # indices that would sort
top5 = v.topk(5)             # 5 largest elements
unique_v = v.unique()        # unique values
```

## Array math

```python
from rmath import Array

# Create arrays
a = Array.zeros(3, 4)
b = Array.ones(4, 3)
r = Array.randn(100, 10)     # random normal

# Matrix operations
c = a.matmul(b)              # matrix multiply
t = a.transpose()            # transpose
d = a + b                    # element-wise add

# Indexing
sub = a[0:2, 1:3]            # slice
val = a[0, 0]                # single element
```

## Statistics

```python
import rmath.stats as rs

data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]

print(rs.mean(data))         # 5.0
print(rs.variance(data))     # 4.0
print(rs.std_dev(data))      # 2.0
print(rs.median(data))       # 4.5
print(rs.mode(data))         # 4.0
print(rs.skewness(data))     # 0.707...
print(rs.describe(data))     # full summary dict

# Correlation
x = [1.0, 2.0, 3.0, 4.0, 5.0]
y = [2.0, 4.0, 5.0, 4.0, 5.0]
print(rs.correlation(x, y))  # Pearson r

# Distributions
n = rs.Normal(0.0, 1.0)
print(n.pdf(0.0))            # density
print(n.cdf(0.0))            # cumulative
```

## Linear algebra

```python
import rmath.linalg as la
from rmath import Array

A = Array([[4.0, 2.0], [1.0, 3.0]])
b = Array([[1.0], [2.0]])

x = la.solve(A, b)           # solve Ax = b
inv_A = la.inv(A)            # inverse
d = la.det(A)                # determinant
Q, R = la.qr(A)              # QR decomposition
U, S, V = la.svd(A)          # SVD
```

## Scalar math

```python
import rmath.scalar as rs

# Free functions (match Python's math module)
print(rs.sqrt(64.0))         # 8.0
print(rs.sin(rs.pi / 2))    # 1.0
print(rs.exp(1.0))           # 2.718...
print(rs.log(100.0, 10.0))  # 2.0

# Scalar class (chaining)
s = rs.Scalar(2.0)
result = s.sin().cos().exp()  # chain operations in Rust

# Integer functions
print(rs.factorial(10))      # 3628800
print(rs.gcd(48, 18))        # 6
print(rs.is_prime(97))       # True
```

## NumPy interop

```python
from rmath import Vector, Array
import numpy as np

# Vector ↔ NumPy
arr = np.array([1.0, 2.0, 3.0])
v = Vector(arr.tolist())      # from NumPy
back = v.to_numpy()           # to NumPy

# Array ↔ NumPy
a = Array.randn(10, 10)
np_arr = a.to_numpy()         # to NumPy
a2 = Array(np_arr.tolist())   # from NumPy
```
