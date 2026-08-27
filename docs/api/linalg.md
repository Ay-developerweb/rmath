# rmath.linalg

Linear algebra — 10 functions via [faer](https://github.com/sarah-ek/faer-rs).

```python
import rmath.linalg as la
from rmath import Array
```

## Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `solve` | `(A, b) -> Array` | Solve Ax = b |
| `inv` | `(A) -> Array` | Matrix inverse |
| `pseudo_inv` | `(A) -> Array` | Moore-Penrose pseudoinverse |
| `det` | `(A) -> float` | Determinant |
| `qr` | `(A) -> (Q, R)` | QR decomposition |
| `svd` | `(A) -> (U, S, V)` | Singular value decomposition |
| `eigh` | `(A) -> (values, vectors)` | Eigenvalues/eigenvectors (symmetric) |
| `cholesky` | `(A) -> L` | Cholesky decomposition (A = LL^T) |
| `transpose` | `(A) -> Array` | Matrix transpose |
| `rank` | `(A) -> int` | Matrix rank |

## Usage

```python
import rmath.linalg as la
from rmath import Array

A = Array([[4.0, 2.0], [1.0, 3.0]])
b = Array([[1.0], [2.0]])

# Solve linear system
x = la.solve(A, b)

# Inverse
inv_A = la.inv(A)

# Determinant
d = la.det(A)

# QR decomposition
Q, R = la.qr(A)

# SVD
U, S, V = la.svd(A)

# Eigen decomposition (symmetric matrix)
M = Array([[2.0, 1.0], [1.0, 2.0]])
values, vectors = la.eigh(M)

# Cholesky (positive definite)
L = la.cholesky(M)
```

## Notes

- All functions accept `Array` input.
- Decompositions return tuples of `Array`.
- Uses [faer](https://github.com/sarah-ek/faer-rs) for numerically stable implementations.
