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
import os as _os
import threading as _threading
import warnings as _warnings

from ._rmath import (
    loop_range, sum, mean, min, max,
    profile, memory_usage, benchmark,
    is_grad_enabled, set_grad_enabled
)

class no_grad:
    """Context-manager / decorator that disables gradient calculation.

    Disabling gradient calculation is useful for inference or parameter updates,
    when you will not call Tensor.backward(). It eliminates computation graph
    node allocation overhead (achieving O(0) graph memory complexity).

    Example (context manager):
        >>> import rmath as rm
        >>> with rm.no_grad():
        ...     out = model(x)

    Example (decorator):
        >>> @rm.no_grad()
        ... def predict(x):
        ...     return model(x)
    """
    def __init__(self):
        self.prev = True

    def __enter__(self):
        self.prev = is_grad_enabled()
        set_grad_enabled(False)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        set_grad_enabled(self.prev)

    def __call__(self, func):
        def wrapper(*args, **kwargs):
            with self:
                return func(*args, **kwargs)
        return wrapper

# Import our new package-modules (for hovers/docs)
from .vector import Vector, Vector32, Float32Vector, VectorInt, IntVector, VectorInt32, Int32Vector, VectorBool
from .array import Array
from .array import Tensor, LazyArray
from .array import SGD, Adam
from .scalar import Scalar
from .calculus import Dual
from .nn import mse_loss, cross_entropy_loss

from . import vector
from . import array
from . import stats
from . import linalg
from . import calculus
from . import scalar
from . import nn
from . import geometry
from . import special
from . import signal
from . import constants
from . import diagnostics
from . import _results  # adds result types to rmath.stats

# Standard __all__ for clean exports
__all__ = [
    "Array", "Vector", "Vector32", "Float32Vector", "VectorInt", "IntVector",
    "VectorInt32", "Int32Vector", "VectorBool",
    "Scalar", "Tensor", "LazyArray", "no_grad",
    "SGD", "Adam",
    "mse_loss", "cross_entropy_loss",
    "is_grad_enabled", "set_grad_enabled",
    "scalar", "stats", "vector", "array", "constants",
    "geometry", "linalg", "nn", "special", "signal",
    "calculus", "diagnostics", "loop_range", "sum", "mean", "min", "max",
    "profile", "memory_usage", "benchmark"
]

# Cleanup: Remove modules that might have been imported during initialization
# to keep the root namespace pristine.
import sys as _sys
_this_mod = _sys.modules[__name__]
if hasattr(_this_mod, "rmath"):
    delattr(_this_mod, "rmath")
if hasattr(_this_mod, "_sys"):
    delattr(_this_mod, "_sys")
if hasattr(_this_mod, "_this_mod"):
    delattr(_this_mod, "_this_mod")


def _warn_before_fork():
    # Rayon's worker threads do not exist in a forked child, so a large
    # operation there waits for them forever. Native threads are the sign
    # that a pool may be running (Linux only; elsewhere fork is not the default).
    try:
        native = len(_os.listdir("/proc/self/task")) - _threading.active_count()
    except OSError:
        return
    if native > 0:
        _warnings.warn(
            "rmath: forking a process with running worker threads. If it has already "
            "run a parallel rmath operation, large operations in the child will hang. "
            "Use multiprocessing.get_context('spawn') or 'forkserver'.",
            RuntimeWarning,
            stacklevel=2,
        )


if hasattr(_os, "register_at_fork"):
    _os.register_at_fork(before=_warn_before_fork)
