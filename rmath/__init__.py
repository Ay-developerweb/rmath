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

from ._rmath import (
    __version__,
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
from . import _pickle  # lets Array and Vector be pickled and copied
from ._compile import compile as _compile, where as _where

# `rmath.scalar` is the compiled submodule, so the Python helper is attached here.
scalar.compile = _compile
scalar.where = _where
del _compile, _where

from . import synth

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
    "calculus", "diagnostics", "synth", "loop_range", "sum", "mean", "min", "max",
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


def _after_fork_in_child():
    # The parent's worker threads do not exist here. Each thread that runs
    # rmath code gets a one-thread pool of its own instead.
    from ._rmath import _use_current_thread_pool

    _use_current_thread_pool()
    bootstrap = getattr(_threading.Thread, "_bootstrap_inner", None)
    if bootstrap is None or getattr(bootstrap, "_rmath", False):
        return

    def bootstrap_with_pool(thread):
        _use_current_thread_pool()
        bootstrap(thread)

    bootstrap_with_pool._rmath = True
    _threading.Thread._bootstrap_inner = bootstrap_with_pool


if hasattr(_os, "register_at_fork"):
    _os.register_at_fork(after_in_child=_after_fork_in_child)
