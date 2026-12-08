# Quickstart

## Vectors

```python
from rmath import Vector

v = Vector([1.0, 2.0, 3.0, 4.0, 5.0])
v = Vector.random(1000)
v = Vector.zeros(1000)

print(v.mean())       # parallel reduction
print(v.std_dev())    # 2.9x faster than NumPy
print(v.sum())        # sum of all elements

w = v * 2.0 + 1.0     # operations release the GIL
print(w[0])            # indexing

sorted_v = v.sort()
top = v.topk(10)       # 10 largest values
```

## Arrays

```python
from rmath import Array

A = Array([[1.0, 2.0], [3.0, 4.0]])
B = Array.rand(2, 2)

C = A @ B              # 2.1x faster matmul
C = A.matmul(B)

print(A.shape)         # [2, 2]
print(A.ndim)          # 2
```

## Autograd and Training

```python
import rmath as rm
import rmath.nn.optim as optim

# Create learnable parameters
W = rm.Tensor(rm.Array.randn(4, 3), requires_grad=True)
b = rm.Tensor(rm.Array.zeros(3), requires_grad=True)

# Optimizer
opt = optim.Adam([W, b], lr=1e-3)

# Training loop
for epoch in range(1000):
    x = rm.Tensor(rm.Array.randn(32, 4))
    target = rm.Tensor(rm.Array.randn(32, 3))

    # Forward
    pred = x.matmul(W) + b
    loss = pred.mse_loss(target)    # differentiable loss

    # Backward + update
    loss.backward()
    opt.step()
    opt.zero_grad()

# Inference (no gradients)
with rm.no_grad():
    out = x.matmul(W) + b
```

## Statistics

```python
import rmath.stats as rs

data = [1.0, 2.0, 3.0, 4.0, 5.0]

print(rs.mean(data))        # 3.0
print(rs.variance(data))    # 2.5
print(rs.std_dev(data))     # 1.5811...
print(rs.median(data))      # 3.0
print(rs.describe(data))    # full summary dict

# Inferential
x = [1.0, 2.0, 3.0, 4.0]
y = [2.0, 4.0, 5.0, 8.0]
print(rs.correlation(x, y))  # 0.98...

# Distributions
n = rs.Normal(0.0, 1.0)
print(n.sample(1))           # random normal sample
```

## Linear Algebra

```python
import rmath.linalg as la
from rmath import Array

A = Array([[4.0, 2.0], [1.0, 3.0]])
b = Array([[1.0], [2.0]])

x = la.solve(A, b)
inv_A = la.inv(A)
d = la.det(A)

Q, R = la.qr(A)
U, S, V = la.svd(A)
```

## NumPy Interop

```python
import numpy as np
from rmath import Vector, Array

arr = np.random.randn(10000)
v = Vector.from_numpy(arr)
result = v.to_numpy()

# Move the buffer into NumPy (consumes the Array; copies if the buffer is shared)
a = Array.rand(100, 100)
arr = a.to_numpy_zc()  # a is now empty

# Or share memory without consuming: read-only view, no copy
b = Array.rand(100, 100)
view = b.to_numpy(copy=False)
```
