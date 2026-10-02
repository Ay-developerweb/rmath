"""
rmath.linalg — BLAS-Accelerated Linear Algebra.

Provides highly optimized matrix operations including:
    - Inversion and Determinants.
    - Solving Linear Systems (Ax = B).
    - Decompositions (QR, SVD, Cholesky, Eigh).
    - Norms and Rank calculations.
"""
from typing import Union, Tuple, List
from .array import Array
from .vector import Vector

def inv(matrix: Array) -> Array:
    """Compute the inverse of a square matrix."""
    ...

def det(matrix: Array) -> float:
    """Compute the determinant of a square matrix."""
    ...

def solve(a: Array, b: Union[Array, Vector]) -> Union[Array, Vector]:
    """Solve the linear system Ax = b for x.

    b may be an Array (n, k) or a Vector of length n; the return type
    matches b.
    """
    ...

def qr(matrix: Array, mode: str = "reduced") -> Tuple[Array, Array]:
    """Perform QR decomposition.

    mode is "reduced" (default) or "complete"; the diagonal of R is
    nonnegative.
    """
    ...

def svd(matrix: Array) -> Tuple[Array, Vector, Array]:
    """Perform Singular Value Decomposition."""
    ...

def eigh(matrix: Array) -> Tuple[Vector, Array]:
    """Eigenvalues and eigenvectors of a symmetric matrix.
    
    Returns:
        tuple (vals, vecs)
    """
    ...

def cholesky(matrix: Array) -> Array:
    """Cholesky decomposition of a PD matrix."""
    ...

def transpose(matrix: Array) -> Array:
    """Return the transpose of a matrix."""
    ...
def rank(matrix: Array) -> int:
    """Compute the numerical rank of a matrix."""
    ...
def pseudo_inv(matrix: Array) -> Array:
    """Compute the Moore-Penrose pseudo-inverse."""
    ...
