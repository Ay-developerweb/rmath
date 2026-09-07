# rmath.linalg

Linear algebra via faer.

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

## Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `inv` | `(matrix) -> Array` | Matrix inverse |
| `det` | `(matrix) -> float` | Determinant |
| `solve` | `(A, b) -> Array` | Solve Ax = b |
| `rank` | `(matrix) -> int` | Numerical rank |
| `transpose` | `(matrix) -> Array` | Transpose |
| `qr` | `(matrix) -> (Q, R)` | QR decomposition |
| `svd` | `(matrix) -> (U, S, V)` | Singular value decomposition |
| `eigh` | `(matrix) -> (values, vectors)` | Eigenvalue decomposition (symmetric) |
| `cholesky` | `(matrix) -> Array` | Cholesky decomposition |
| `pseudo_inv` | `(matrix) -> Array` | Moore-Penrose pseudo-inverse |
