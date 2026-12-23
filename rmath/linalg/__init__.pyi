"""
rmath.linalg — BLAS-Accelerated Linear Algebra.

Provides highly optimized matrix operations including:
    - Inversion and Determinants.
    - Solving Linear Systems (Ax = B).
    - Decompositions (QR, SVD, Cholesky, Eigh).
    - Norms and Rank calculations.
"""
from typing import Optional, Union, Tuple, List
from .array import Array
from .vector import Vector

def inv(a: Any) -> Array:
    """Compute the inverse of a square matrix."""
    ...

def det(a: Any) -> float:
    """Compute the determinant of a square matrix."""
    ...

def solve(a: Array, b: Union[Array, Vector]) -> Union[Array, Vector]:
    """Solve the linear system Ax = b for x.

    b may be an Array (n, k) or a Vector of length n; the return type
    matches b.
    """
    ...

def qr(a: Any, mode: str = "reduced") -> Tuple[Array, Array]:
    """Perform QR decomposition.

    mode is "reduced" (default) or "complete"; the diagonal of R is
    nonnegative.
    """
    ...

def svd(a: Any, full_matrices: bool = False, compute_uv: bool = True) -> Tuple[Array, Vector, Array]:
    """Perform Singular Value Decomposition."""
    ...

def eigh(a: Any) -> Tuple[Vector, Array]:
    """Eigenvalues and eigenvectors of a symmetric matrix.
    
    Returns:
        tuple (vals, vecs)
    """
    ...

def cholesky(a: Any) -> Array:
    """Cholesky decomposition of a PD matrix."""
    ...

def transpose(a: Any) -> Array:
    """Reverse all axes of an array (NumPy rule). For batches use ``Array.swapaxes(-1, -2)``."""
    ...
def rank(a: Any, tol: Optional[float] = None) -> int:
    """Numerical rank. Singular values <= tol count as zero (default eps * max(M, N) * sigma_max, as in NumPy)."""
    ...
def pseudo_inv(a: Any, rcond: Optional[float] = None) -> Array:
    """Compute the Moore-Penrose pseudo-inverse."""
    ...

def slogdet(a: Any) -> Any: ...