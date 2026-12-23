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

## Inputs

Every function accepts an `Array`, a `Tensor`, a NumPy array or a nested list of numbers.
`solve(a, b)` takes the same types for `b` (and `Vector`); a NumPy or list right-hand
side returns an `Array`.

`rank(a, tol=None)` counts singular values above `tol`; the default is
`eps * max(M, N) * sigma_max`, as in `numpy.linalg.matrix_rank`.

## Namespace

| Category | Names |
|----------|-------|
| **Basic** | `det`, `slogdet`, `inv`, `pseudo_inv`, `rank`, `transpose` |
| **Solve** | `solve` |
| **Decompositions** | `qr`, `svd`, `eigh`, `cholesky` |

## Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `det` | `(a) -> float` | Determinant |
| `slogdet` | `(a) -> (sign, logabsdet)` | Sign + log of |determinant| |
| `inv` | `(a) -> Array` | Matrix inverse |
| `pseudo_inv` | `(a, rcond=None) -> Array` | Moore-Penrose pseudo-inverse |
| `rank` | `(a, tol=None) -> int` | Numerical rank |
| `transpose` | `(a) -> Array` | Transpose |
| `solve` | `(a, b) -> Array` | Solve Ax = b |
| `qr` | `(a, mode='reduced') -> (Q, R)` | QR decomposition |
| `svd` | `(a, full_matrices=False, compute_uv=True) -> (U, S, V)` | Singular value decomposition |
| `eigh` | `(a) -> (values, vectors)` | Eigenvalue decomposition (symmetric) |
| `cholesky` | `(a) -> Array` | Cholesky decomposition |

---

## Basic Operations

### det

```text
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

### slogdet

```text
la.slogdet(matrix) -> tuple
```

Sign and log-absolute-value of the determinant, returned as
`(sign, logabsdet)`.

Use this instead of `det` for large matrices — the determinant itself
overflows or underflows to `0.0`/`inf` long before the log does. The value is
reconstructed as `sign * exp(logabsdet)`.

- **Args:**
    - `matrix` (Array): 2D square matrix.

- **Returns:**
    - `tuple`: `(sign, logabsdet)` where `sign` is `-1.0`, `0.0` or `1.0`.

- **Example:**

```python
import rmath.array as ra
import rmath.linalg as la

A = ra.Array([[4.0, 7.0], [2.0, 6.0]])
r = la.slogdet(A)
print('type  ', type(r).__name__)
print('value ', r)
```

```
type   tuple
value  (1.0, 2.302585092994046)
```

Here `det = 4*6 - 7*2 = 10`, so `sign` is `+1.0` and `logabsdet` is
`log(10)`. A negative determinant flips only the sign — for
`[[1, 2], [3, 4]]` the determinant is `-2`, so `logabsdet` is `log(2)`:

```python
import rmath.array as ra
import rmath.linalg as la

B = ra.Array([[1.0, 2.0], [3.0, 4.0]])
print(la.slogdet(B))
```

```
(-1.0, 0.6931471805599455)
```

### inv

```text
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
print(la.inv(A))
```

```
Array([
       [0.6, -0.2],
       [-0.2, 0.4]], dtype=float64)
```

### pseudo_inv

```text
la.pseudo_inv(matrix, rcond=None) -> Array
```

Moore-Penrose pseudo-inverse. Works for non-square and rank-deficient matrices.
Singular values at or below `rcond * sigma_max` are treated as zero; the default is
`eps * max(M, N)`, the same as `numpy.linalg.pinv`.

- **Args:**
    - `matrix` (Array): 2D matrix (any shape).
    - `rcond` (float, optional): relative cutoff.

- **Returns:**
    - `Array`: Pseudo-inverse matrix.

- **Example:**

```python
import rmath as rm
import rmath.linalg as la

B = rm.Array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
print(la.pseudo_inv(B))
```

```
Array([
       [-1.333333, -0.333333, 0.666667],
       [1.083333, 0.333333, -0.416667]], dtype=float64)
```

### rank

```text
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

```text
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
print(la.transpose(A))
```

```
Array([
       [2.0, 1.0],
       [1.0, 3.0]], dtype=float64)
```

---

## Solve

### solve

```text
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
print(la.solve(A, b))
```

```
Array([
       [1.6],
       [1.8]], dtype=float64)
```

---

## Decompositions

### qr

```text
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
print("Q:", Q)
print("R:", R)
```

```
Q: Array([
       [0.894427, -0.447214],
       [0.447214, 0.894427]], dtype=float64)
R: Array([
       [2.236068, 2.236068],
       [0.0, 2.236068]], dtype=float64)
```

`Q @ R` reproduces the input exactly, and `R` is upper-triangular.

### svd

```text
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

```text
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

```text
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
print(la.cholesky(A))
```

```
Array([
       [1.414214, 0.0],
       [0.707107, 1.581139]], dtype=float64)
```

---

## Notes

- All functions accept `rmath.Array` (2D only)
- `solve(A, b)` requires both A and b to be 2D (use `Array([[5.0], [7.0]])` not `Array([5.0, 7.0])`)
- Backend is faer -- pure Rust, no LAPACK/OpenBLAS needed
- For GPU acceleration, see `rmath.linalg` with CUDA support (planned)
