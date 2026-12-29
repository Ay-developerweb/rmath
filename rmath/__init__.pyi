"""
RMath — High-Performance Numerical Toolkit for Python (Rust-backed).

A professional-grade suite for vectorized math, statistical analysis,
linear algebra, and automatic differentiation. Powered by a multi-tiered
Rust engine and parallelized with Rayon for zero-GIL performance.

Modules:
    - array: N-dimensional parallel arrays (Tensor-like).
    - vector: High-speed 1D signal processing and reducers.
    - linalg: BLAS-accelerated linear algebra solvers.
    - stats: Descriptive and inferential statistical engines.
    - calculus: Automatic differentiation (AD) and integration.
    - nn: Neural network layers, losses, and optimizers.
"""
__version__: str

from . import scalar as scalar
from . import stats as stats
from . import vector as vector
from . import array as array
from . import constants as constants
from . import linalg as linalg
from . import calculus as calculus
from . import nn as nn
from . import geometry as geometry
from . import special as special
from . import signal as signal
from . import diagnostics as diagnostics

# Explicitly re-export classes for root access
from .vector import Vector as Vector
from .vector import Vector32 as Vector32
from .vector import Float32Vector as Float32Vector
from .vector import VectorInt as VectorInt
from .vector import IntVector as IntVector
from .array import Array as Array, Tensor as Tensor, LazyArray as LazyArray
from .array import SGD as SGD, Adam as Adam
from .scalar import Scalar as Scalar
from .calculus import Dual as Dual

# Re-export loss functions for convenience
from .nn import mse_loss as mse_loss
from .nn import cross_entropy_loss as cross_entropy_loss

from typing import Union, Sequence, List, Callable, Optional, Any

# --- Scalar free functions ---
def sum(v: Union[Vector, Sequence[float]]) -> float: ...
def mean(v: Union[Vector, Sequence[float]]) -> float: ...
def min(v: Union[Vector, Sequence[float]]) -> float: ...
def max(v: Union[Vector, Sequence[float]]) -> float: ...
def loop_range(start: float, stop: Optional[float] = None, step: float = 1.0) -> 'scalar.LazyPipeline': ...

# --- Diagnostics ---
def profile(arr: Any) -> Any: ...
def memory_usage(arr: Any) -> int: ...
def benchmark(arr: Any, op: str) -> float: ...

# --- Autograd control ---
def is_grad_enabled() -> bool: ...
def set_grad_enabled(enabled: bool) -> None: ...

class no_grad:
    """Context-manager / decorator that disables gradient calculation.

    Example (context manager):
        >>> with rmath.no_grad():
        ...     out = model(x)

    Example (decorator):
        >>> @rmath.no_grad()
        ... def predict(x):
        ...     return model(x)
    """
    def __init__(self) -> None: ...
    def __enter__(self) -> 'no_grad': ...
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None: ...
    def __call__(self, func: Callable) -> Callable: ...

# --- Root-level loss functions ---
# `mse_loss` / `cross_entropy_loss` are re-exported from `.nn` above (see the
# "Re-export loss functions" block).  They must NOT be re-declared here: a
# second binding would shadow the correct signature with a stale one.

__all__ = [
    # Submodules
    "scalar", "stats", "vector", "array", "constants", "linalg", "calculus",
    "nn", "geometry", "special", "signal", "diagnostics",
    # Core classes
    "Vector", "Vector32", "Float32Vector", "VectorInt", "IntVector",
    "Array", "Tensor", "LazyArray", "Scalar", "Dual",
    # Optimizers
    "SGD", "Adam",
    # Loss functions
    "mse_loss", "cross_entropy_loss",
    # Autograd
    "no_grad", "is_grad_enabled", "set_grad_enabled",
    # Reducers
    "sum", "mean", "min", "max", "loop_range",
    # Diagnostics
    "profile", "memory_usage", "benchmark",
]

from .vector import Int32Vector as Int32Vector
from .vector import VectorBool as VectorBool
from .vector import VectorInt32 as VectorInt32