# rmath.linalg

Linear algebra via faer (pure Rust backend).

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

## Namespace

| Category | Names |
|----------|-------|
| **Basic** | `det`, `inv`, `pseudo_inv`, `rank`, `transpose` |
| **Solve** | `solve` |
| **Decompositions** | `qr`, `svd`, `eigh`, `cholesky` |

## Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `det` | `(matrix) -> float` | Determinant |
| `inv` | `(matrix) -> Array` | Matrix inverse |
| `pseudo_inv` | `(matrix) -> Array` | Moore-Penrose pseudo-inverse |
| `rank` | `(matrix) -> int` | Numerical rank |
| `transpose` | `(matrix) -> Array` | Transpose |
| `solve` | `(A, b) -> Array` | Solve Ax = b |
| `qr` | `(matrix) -> (Q, R)` | QR decomposition |
| `svd` | `(matrix) -> (U, S, V)` | Singular value decomposition |
| `eigh` | `(matrix) -> (values, vectors)` | Eigenvalue decomposition (symmetric) |
| `cholesky` | `(matrix) -> Array` | Cholesky decomposition |

---

## Basic Operations

### det

```python
la.det(matrix) -> float
```

Determinant of a square matrix.

- **Args:**
    - `matrix` (Array): 2D square matrix.

- **Returns:**
    - `float`: Determinant value.

- **Example:**

```python
import rmath as rm
import rmath.linalg as la

A = rm.Array([[2.0, 1.0], [1.0, 3.0]])
la.det(A)
# 5.0
```

### inv

```python
la.inv(matrix) -> Array
```

Matrix inverse. Input must be square and non-singular.

- **Args:**
    - `matrix` (Array): 2D square matrix.

- **Returns:**
    - `Array`: Inverse matrix.

- **Example:**

```python
import rmath as rm
import rmath.linalg as la

A = rm.Array([[2.0, 1.0], [1.0, 3.0]])
la.inv(A)
# Array([[ 0.6000, -0.2000],
#        [-0.2000,  0.4000]])
```

### pseudo_inv

```python
la.pseudo_inv(matrix) -> Array
```

Moore-Penrose pseudo-inverse. Works for non-square and rank-deficient matrices.

- **Args:**
    - `matrix` (Array): 2D matrix (any shape).

- **Returns:**
    - `Array`: Pseudo-inverse matrix.

- **Example:**

```python
import rmath as rm
import rmath.linalg as la

B = rm.Array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
la.pseudo_inv(B)
# Array([[-0.3333, -0.1333,  0.0667],
#        [ 0.2667,  0.0667, -0.1333]])
```

### rank

```python
la.rank(matrix) -> int
```

Numerical rank (count of singular values above threshold).

- **Args:**
    - `matrix` (Array): 2D matrix.

- **Returns:**
    - `int`: Numerical rank.

- **Example:**

```python
import rmath as rm
import rmath.linalg as la

A = rm.Array([[2.0, 1.0], [1.0, 3.0]])
la.rank(A)
# 2
```

### transpose

```python
la.transpose(matrix) -> Array
```

Matrix transpose.

- **Args:**
    - `matrix` (Array): 2D matrix.

- **Returns:**
    - `Array`: Transposed matrix.

- **Example:**

```python
import rmath as rm
import rmath.linalg as la

A = rm.Array([[2.0, 1.0], [1.0, 3.0]])
la.transpose(A)
# Array([[2.0, 1.0],
#        [1.0, 3.0]])
```

---

## Solve

### solve

```python
la.solve(A, b) -> Array
```

Solve the linear system Ax = b. Both A and b must be 2D Arrays.

- **Args:**
    - `A` (Array): 2D coefficient matrix.
    - `b` (Array): 2D right-hand side (column vector).

- **Returns:**
    - `Array`: Solution vector x (2D column vector).

- **Example:**

```python
import rmath as rm
import rmath.linalg as la

A = rm.Array([[2.0, 1.0], [1.0, 3.0]])
b = rm.Array([[5.0], [7.0]])
la.solve(A, b)
# Array([[1.6000],
#        [1.8000]])
```

---

## Decompositions

### qr

```python
la.qr(matrix) -> (Q, R)
```

QR decomposition. Returns (Q orthogonal, R upper-triangular).

- **Args:**
    - `matrix` (Array): 2D matrix.

- **Returns:**
    - `tuple`: (Q, R) where Q is orthogonal and R is upper-triangular.

- **Example:**

```python
import rmath as rm
import rmath.linalg as la

A = rm.Array([[2.0, 1.0], [1.0, 3.0]])
Q, R = la.qr(A)
# Q: Array([[-0.3162, -0.9487],
#           [-0.9487,  0.3162]])
# R: Array([[-1.5811, -3.1623],
#           [ 0.0000,  0.0000]])
```

### svd

```python
la.svd(matrix) -> (U, S, V)
```

Singular value decomposition. Returns (U, S, V) where S is a Vector of singular values.

- **Args:**
    - `matrix` (Array): 2D matrix.

- **Returns:**
    - `tuple`: (U, S, V) where U and V are orthogonal matrices and S is a Vector of singular values.

- **Example:**

```python
import rmath as rm
import rmath.linalg as la

A = rm.Array([[2.0, 1.0], [1.0, 3.0]])
U, S, V = la.svd(A)
# U: Array([[0.5257, 0.8507],
#           [0.8507, -0.5257]])
# S: Vector([3.6180, 1.3820])
# V: Array([[0.5257, 0.8507],
#           [0.8507, -0.5257]])
```

### eigh

```python
la.eigh(matrix) -> (values, vectors)
```

Eigenvalue decomposition for symmetric/Hermitian matrices. Returns (eigenvalues as Vector, eigenvectors as Array).

- **Args:**
    - `matrix` (Array): 2D symmetric matrix.

- **Returns:**
    - `tuple`: (eigenvalues, eigenvectors) where eigenvalues is a Vector and eigenvectors is an Array.

- **Example:**

```python
import rmath as rm
import rmath.linalg as la

A = rm.Array([[2.0, 1.0], [1.0, 3.0]])
vals, vecs = la.eigh(A)
# vals: Vector([1.3820, 3.6180])
# vecs: Array([[ 0.8507, 0.5257],
#              [-0.5257, 0.8507]])
```

### cholesky

```python
la.cholesky(matrix) -> Array
```

Cholesky decomposition (L such that A = L @ L.T). Input must be positive-definite symmetric.

- **Args:**
    - `matrix` (Array): 2D positive-definite symmetric matrix.

- **Returns:**
    - `Array`: Lower-triangular Cholesky factor.

- **Example:**

```python
import rmath as rm
import rmath.linalg as la

A = rm.Array([[2.0, 1.0], [1.0, 3.0]])
la.cholesky(A)
# Array([[1.4142, 0.0000],
#        [0.7071, 1.5811]])
```

---

## Notes

- All functions accept `rmath.Array` (2D only)
- `solve(A, b)` requires both A and b to be 2D (use `Array([[5.0], [7.0]])` not `Array([5.0, 7.0])`)
- Backend is faer -- pure Rust, no LAPACK/OpenBLAS needed
- For GPU acceleration, see `rmath.linalg` with CUDA support (planned)
