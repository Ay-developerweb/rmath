"""
scaling/backend.py
======================
Abstract base + concrete backends for rmath, NumPy, Python list.
Each backend wraps a 1-D numeric dataset and exposes a uniform operation interface.
"""

from __future__ import annotations
import abc
import math
import sys
import time
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Import rmath (may not be installed – handled gracefully)
# ---------------------------------------------------------------------------
try:
    import rmath.vector as rv
    import rmath.array as ra
    HAS_RMATH = True
except ImportError:
    HAS_RMATH = False


# ======================= Abstract Base =====================================
class Backend(abc.ABC):
    """Polymorphic interface every backend must satisfy."""

    name: str  # Human label shown in reports

    # -- construction --------------------------------------------------------
    @abc.abstractmethod
    def from_values(self, values: Sequence[float]) -> Any:
        """Create a backend instance from a Python sequence of floats."""

    @abc.abstractmethod
    def to_values(self) -> List[float]:
        """Extract raw Python floats (ground truth for correctness)."""

    # -- identity operations (copy / size) -----------------------------------
    @abc.abstractmethod
    def copy(self) -> Any:
        """Deep-ish copy so in-place ops don't alias."""

    @abc.abstractmethod
    def size(self) -> int:
        """Element count."""

    # -- element-wise math (return NEW object) -------------------------------
    def op_add(self, other: Any) -> Any:       return self._noop()
    def op_sub(self, other: Any) -> Any:       return self._noop()
    def op_mul(self, other: Any) -> Any:       return self._noop()
    def op_div(self, other: Any) -> Any:       return self._noop()
    def op_neg(self) -> Any:                   return self._noop()
    def op_abs(self) -> Any:                   return self._noop()
    def op_pow(self, e: float) -> Any:         return self._noop()
    def op_sqrt(self) -> Any:                  return self._noop()
    def op_exp(self) -> Any:                   return self._noop()
    def op_log(self) -> Any:                   return self._noop()
    def op_sin(self) -> Any:                   return self._noop()
    def op_cos(self) -> Any:                   return self._noop()
    def op_tan(self) -> Any:                   return self._noop()
    def op_tanh(self) -> Any:                  return self._noop()
    def op_sigmoid(self) -> Any:               return self._noop()
    def op_floor(self) -> Any:                 return self._noop()
    def op_ceil(self) -> Any:                  return self._noop()
    def op_round(self) -> Any:                 return self._noop()
    def op_signum(self) -> Any:                return self._noop()
    def op_recip(self) -> Any:                 return self._noop()
    def op_exp2(self) -> Any:                  return self._noop()
    def op_log2(self) -> Any:                  return self._noop()
    def op_log10(self) -> Any:                 return self._noop()
    def op_log1p(self) -> Any:                 return self._noop()
    def op_expm1(self) -> Any:                 return self._noop()
    def op_cbrt(self) -> Any:                  return self._noop()
    def op_sinh(self) -> Any:                  return self._noop()
    def op_cosh(self) -> Any:                  return self._noop()
    def op_acos(self) -> Any:                  return self._noop()
    def op_asin(self) -> Any:                  return self._noop()
    def op_atan(self) -> Any:                  return self._noop()
    def op_fract(self) -> Any:                 return self._noop()
    def op_clamp(self, lo: float, hi: float) -> Any:  return self._noop()
    def op_lerp(self, other: Any, t: float) -> Any:   return self._noop()

    # -- reductions ----------------------------------------------------------
    def op_sum(self) -> float:                 raise NotImplementedError
    def op_mean(self) -> float:                raise NotImplementedError
    def op_min(self) -> float:                 raise NotImplementedError
    def op_max(self) -> float:                 raise NotImplementedError
    def op_std(self) -> float:                 raise NotImplementedError
    def op_var(self) -> float:                 raise NotImplementedError
    def op_argmin(self) -> int:                raise NotImplementedError
    def op_argmax(self) -> int:                raise NotImplementedError
    def op_norm(self) -> float:                raise NotImplementedError
    def op_prod(self) -> float:                raise NotImplementedError
    def op_median(self) -> float:              raise NotImplementedError
    def op_sort(self) -> Any:                  return self._noop()

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def _noop():
        raise NotImplementedError("Operation not implemented for this backend")


# ======================= NumPy Backend =====================================
class NumPyBackend(Backend):
    name = "NumPy"

    def __init__(self, arr: Optional[np.ndarray] = None):
        self._arr = arr

    def from_values(self, values):
        self._arr = np.array(values, dtype=np.float64)
        return self

    def to_values(self):
        return self._arr.tolist()

    def copy(self):
        return NumPyBackend(self._arr.copy())

    def size(self):
        return len(self._arr)

    # element-wise
    def op_add(self, other):  return NumPyBackend(self._arr + other._arr)
    def op_sub(self, other):  return NumPyBackend(self._arr - other._arr)
    def op_mul(self, other):  return NumPyBackend(self._arr * other._arr)
    def op_div(self, other):  return NumPyBackend(self._arr / other._arr)
    def op_neg(self):         return NumPyBackend(-self._arr)
    def op_abs(self):         return NumPyBackend(np.abs(self._arr))
    def op_pow(self, e):      return NumPyBackend(self._arr ** e)
    def op_sqrt(self):        return NumPyBackend(np.sqrt(self._arr))
    def op_exp(self):         return NumPyBackend(np.exp(self._arr))
    def op_log(self):         return NumPyBackend(np.log(self._arr))
    def op_sin(self):         return NumPyBackend(np.sin(self._arr))
    def op_cos(self):         return NumPyBackend(np.cos(self._arr))
    def op_tan(self):         return NumPyBackend(np.tan(self._arr))
    def op_tanh(self):        return NumPyBackend(np.tanh(self._arr))
    def op_sigmoid(self):     return NumPyBackend(1.0 / (1.0 + np.exp(-self._arr)))
    def op_floor(self):       return NumPyBackend(np.floor(self._arr))
    def op_ceil(self):        return NumPyBackend(np.ceil(self._arr))
    def op_round(self):       return NumPyBackend(np.round(self._arr))
    def op_signum(self):      return NumPyBackend(np.sign(self._arr))
    def op_recip(self):       return NumPyBackend(1.0 / self._arr)
    def op_exp2(self):        return NumPyBackend(2.0 ** self._arr)
    def op_log2(self):        return NumPyBackend(np.log2(self._arr))
    def op_log10(self):       return NumPyBackend(np.log10(self._arr))
    def op_log1p(self):       return NumPyBackend(np.log1p(self._arr))
    def op_expm1(self):       return NumPyBackend(np.expm1(self._arr))
    def op_cbrt(self):        return NumPyBackend(np.cbrt(self._arr))
    def op_sinh(self):        return NumPyBackend(np.sinh(self._arr))
    def op_cosh(self):        return NumPyBackend(np.cosh(self._arr))
    def op_acos(self):        return NumPyBackend(np.arccos(self._arr))
    def op_asin(self):        return NumPyBackend(np.arcsin(self._arr))
    def op_atan(self):        return NumPyBackend(np.arctan(self._arr))
    def op_fract(self):       return NumPyBackend(self._arr - np.floor(self._arr))
    def op_clamp(self, lo, hi): return NumPyBackend(np.clip(self._arr, lo, hi))
    def op_lerp(self, other, t): return NumPyBackend(self._arr + t * (other._arr - self._arr))

    # reductions
    def op_sum(self):   return float(np.sum(self._arr))
    def op_mean(self):  return float(np.mean(self._arr))
    def op_min(self):   return float(np.min(self._arr))
    def op_max(self):   return float(np.max(self._arr))
    def op_std(self):   return float(np.std(self._arr, ddof=1))
    def op_var(self):   return float(np.var(self._arr, ddof=1))
    def op_argmin(self): return int(np.argmin(self._arr))
    def op_argmax(self): return int(np.argmax(self._arr))
    def op_norm(self):  return float(np.linalg.norm(self._arr))
    def op_prod(self):  return float(np.prod(self._arr))
    def op_median(self): return float(np.median(self._arr))
    def op_sort(self):  return NumPyBackend(np.sort(self._arr))


# ======================= Python List Backend ===============================
class ListBackend(Backend):
    name = "Python list"

    def __init__(self, lst: Optional[List[float]] = None):
        self._lst = lst or []

    def from_values(self, values):
        self._lst = list(values)
        return self

    def to_values(self):
        return list(self._lst)

    def copy(self):
        return ListBackend(list(self._lst))

    def size(self):
        return len(self._lst)

    # element-wise (pure Python loops)
    def op_add(self, other):  return ListBackend([a + b for a, b in zip(self._lst, other._lst)])
    def op_sub(self, other):  return ListBackend([a - b for a, b in zip(self._lst, other._lst)])
    def op_mul(self, other):  return ListBackend([a * b for a, b in zip(self._lst, other._lst)])
    def op_div(self, other):  return ListBackend([a / b for a, b in zip(self._lst, other._lst)])
    def op_neg(self):         return ListBackend([-x for x in self._lst])
    def op_abs(self):         return ListBackend([abs(x) for x in self._lst])
    def op_pow(self, e):      return ListBackend([x ** e for x in self._lst])
    def op_sqrt(self):        return ListBackend([math.sqrt(x) for x in self._lst])
    def op_exp(self):         return ListBackend([math.exp(x) for x in self._lst])
    def op_log(self):         return ListBackend([math.log(x) for x in self._lst])
    def op_sin(self):         return ListBackend([math.sin(x) for x in self._lst])
    def op_cos(self):         return ListBackend([math.cos(x) for x in self._lst])
    def op_tan(self):         return ListBackend([math.tan(x) for x in self._lst])
    def op_tanh(self):        return ListBackend([math.tanh(x) for x in self._lst])
    def op_sigmoid(self):     return ListBackend([1.0 / (1.0 + math.exp(-x)) for x in self._lst])
    def op_floor(self):       return ListBackend([math.floor(x) for x in self._lst])
    def op_ceil(self):        return ListBackend([math.ceil(x) for x in self._lst])
    def op_round(self):       return ListBackend([round(x) for x in self._lst])
    def op_signum(self):      return ListBackend([math.copysign(1.0, x) if x != 0 else 0.0 for x in self._lst])
    def op_recip(self):       return ListBackend([1.0 / x for x in self._lst])
    def op_exp2(self):        return ListBackend([2.0 ** x for x in self._lst])
    def op_log2(self):        return ListBackend([math.log2(x) for x in self._lst])
    def op_log10(self):       return ListBackend([math.log10(x) for x in self._lst])
    def op_log1p(self):       return ListBackend([math.log1p(x) for x in self._lst])
    def op_expm1(self):       return ListBackend([math.expm1(x) for x in self._lst])
    def op_cbrt(self):        return ListBackend([math.copysign(abs(x) ** (1/3), x) for x in self._lst])
    def op_sinh(self):        return ListBackend([math.sinh(x) for x in self._lst])
    def op_cosh(self):        return ListBackend([math.cosh(x) for x in self._lst])
    def op_acos(self):        return ListBackend([math.acos(x) for x in self._lst])
    def op_asin(self):        return ListBackend([math.asin(x) for x in self._lst])
    def op_atan(self):        return ListBackend([math.atan(x) for x in self._lst])
    def op_clamp(self, lo, hi): return ListBackend([min(max(x, lo), hi) for x in self._lst])

    # reductions
    def op_sum(self):   return sum(self._lst)
    def op_mean(self):  return sum(self._lst) / len(self._lst)
    def op_min(self):   return min(self._lst)
    def op_max(self):   return max(self._lst)
    def op_argmin(self): return self._lst.index(min(self._lst))
    def op_argmax(self): return self._lst.index(max(self._lst))
    def op_norm(self):  return math.sqrt(sum(x * x for x in self._lst))
    def op_prod(self):
        result = 1.0
        for x in self._lst:
            result *= x
        return result
    def op_median(self):
        s = sorted(self._lst)
        n = len(s)
        if n % 2 == 1:
            return s[n // 2]
        return (s[n // 2 - 1] + s[n // 2]) / 2.0
    def op_sort(self):  return ListBackend(sorted(self._lst))


# ======================= rmath Vector Backend ==============================
if HAS_RMATH:
    class RmathVectorBackend(Backend):
        name = "rmath.Vector"

        def __init__(self, vec=None):
            self._vec = vec

        def from_values(self, values):
            self._vec = rv.Vector(list(values))
            return self

        def to_values(self):
            return self._vec.to_list()

        def copy(self):
            return RmathVectorBackend(self._vec.copy())

        def size(self):
            return self._vec.size

        # element-wise
        def op_add(self, other):  return RmathVectorBackend(self._vec + other._vec)
        def op_sub(self, other):  return RmathVectorBackend(self._vec - other._vec)
        def op_mul(self, other):  return RmathVectorBackend(self._vec * other._vec)
        def op_div(self, other):  return RmathVectorBackend(self._vec / other._vec)
        def op_neg(self):         return RmathVectorBackend(-self._vec)
        def op_abs(self):         return RmathVectorBackend(self._vec.abs())
        def op_pow(self, e):      return RmathVectorBackend(self._vec.pow(e))
        def op_sqrt(self):        return RmathVectorBackend(self._vec.sqrt())
        def op_exp(self):         return RmathVectorBackend(self._vec.exp())
        def op_log(self):         return RmathVectorBackend(self._vec.log())
        def op_sin(self):         return RmathVectorBackend(self._vec.sin())
        def op_cos(self):         return RmathVectorBackend(self._vec.cos())
        def op_tan(self):         return RmathVectorBackend(self._vec.tan())
        def op_tanh(self):        return RmathVectorBackend(self._vec.tanh())
        def op_sigmoid(self):     return RmathVectorBackend(self._vec.sigmoid())
        def op_floor(self):       return RmathVectorBackend(self._vec.floor())
        def op_ceil(self):        return RmathVectorBackend(self._vec.ceil())
        def op_round(self):       return RmathVectorBackend(self._vec.round())
        def op_signum(self):      return RmathVectorBackend(self._vec.signum())
        def op_recip(self):       return RmathVectorBackend(self._vec.recip())
        def op_exp2(self):        return RmathVectorBackend(self._vec.exp2())
        def op_log2(self):        return RmathVectorBackend(self._vec.log2())
        def op_log10(self):       return RmathVectorBackend(self._vec.log10())
        def op_log1p(self):       return RmathVectorBackend(self._vec.log1p())
        def op_expm1(self):       return RmathVectorBackend(self._vec.expm1())
        def op_cbrt(self):        return RmathVectorBackend(self._vec.cbrt())
        def op_sinh(self):        return RmathVectorBackend(self._vec.sinh())
        def op_cosh(self):        return RmathVectorBackend(self._vec.cosh())
        def op_acos(self):        return RmathVectorBackend(self._vec.acos())
        def op_asin(self):        return RmathVectorBackend(self._vec.asin())
        def op_atan(self):        return RmathVectorBackend(self._vec.atan())
        def op_clamp(self, lo, hi): return RmathVectorBackend(self._vec.clamp(lo, hi))
        def op_lerp(self, other, t): return RmathVectorBackend(self._vec.lerp_scalar(other._vec, t))

        # reductions
        def op_sum(self):    return self._vec.sum()
        def op_mean(self):   return self._vec.mean()
        def op_min(self):    return self._vec.min()
        def op_max(self):    return self._vec.max()
        def op_std(self):    return self._vec.std_dev()
        def op_var(self):    return self._vec.variance()
        def op_argmin(self): return self._vec.argmin()
        def op_argmax(self): return self._vec.argmax()
        def op_norm(self):   return self._vec.norm()
        def op_prod(self):   return self._vec.prod()
        def op_median(self): return self._vec.median()
        def op_sort(self):   return RmathVectorBackend(self._vec.sort())


# ======================= rmath Array 1-D Backend ===========================
if HAS_RMATH:
    class RmathArrayBackend(Backend):
        name = "rmath.Array"

        def __init__(self, arr=None):
            self._arr = arr

        def from_values(self, values):
            self._arr = ra.Array(list(values))
            return self

        def to_values(self):
            return self._arr.to_flat_list()

        def copy(self):
            return RmathArrayBackend(self._arr.copy())

        def size(self):
            return self._arr.size

        # element-wise
        def op_add(self, other):  return RmathArrayBackend(self._arr + other._arr)
        def op_sub(self, other):  return RmathArrayBackend(self._arr - other._arr)
        def op_mul(self, other):  return RmathArrayBackend(self._arr * other._arr)
        def op_div(self, other):  return RmathArrayBackend(self._arr / other._arr)
        def op_neg(self):         return RmathArrayBackend(-self._arr)
        def op_abs(self):         return RmathArrayBackend(self._arr.abs())
        def op_pow(self, e):      return RmathArrayBackend(self._arr ** e)
        def op_sqrt(self):        return RmathArrayBackend(self._arr.sqrt())
        def op_exp(self):         return RmathArrayBackend(self._arr.exp())
        def op_log(self):         return RmathArrayBackend(self._arr.log())
        def op_sin(self):         return RmathArrayBackend(self._arr.sin())
        def op_cos(self):         return RmathArrayBackend(self._arr.cos())
        def op_tan(self):         return RmathArrayBackend(self._arr.tan())
        def op_tanh(self):        return RmathArrayBackend(self._arr.tanh())
        def op_sigmoid(self):     return RmathArrayBackend(self._arr.sigmoid())
        def op_floor(self):       return RmathArrayBackend(self._arr.floor())
        def op_ceil(self):        return RmathArrayBackend(self._arr.ceil())
        def op_round(self):       return RmathArrayBackend(self._arr.round())
        def op_signum(self):      return RmathArrayBackend(self._arr.signum())
        def op_recip(self):       return RmathArrayBackend(self._arr.recip())
        def op_exp2(self):        return RmathArrayBackend(self._arr.exp2())
        def op_log2(self):        return RmathArrayBackend(self._arr.log2())
        def op_log10(self):       return RmathArrayBackend(self._arr.log10())
        def op_log1p(self):       return RmathArrayBackend(self._arr.log1p())
        def op_expm1(self):       return RmathArrayBackend(self._arr.expm1())
        def op_cbrt(self):        return RmathArrayBackend(self._arr.cbrt())
        def op_sinh(self):        return RmathArrayBackend(self._arr.sinh())
        def op_cosh(self):        return RmathArrayBackend(self._arr.cosh())
        def op_acos(self):        return RmathArrayBackend(self._arr.acos())
        def op_asin(self):        return RmathArrayBackend(self._arr.asin())
        def op_atan(self):        return RmathArrayBackend(self._arr.atan())
        def op_clamp(self, lo, hi): return RmathArrayBackend(self._arr.clamp(lo, hi))
        def op_lerp(self, other, t): return RmathArrayBackend(self._arr.lerp_scalar(other._arr, t))

        # reductions
        def op_sum(self):    return self._arr.sum()
        def op_mean(self):   return self._arr.mean()
        def op_min(self):    return self._arr.min()
        def op_max(self):    return self._arr.max()
        def op_std(self):    return self._arr.std()
        def op_var(self):    return self._arr.variance()
        def op_argmin(self): return self._arr.argmin()
        def op_argmax(self): return self._arr.argmax()
        def op_norm(self):   return self._arr.norm_frobenius()
        def op_prod(self):   return self._arr.prod()
        def op_median(self): return self._arr.median()
        def op_sort(self):   return RmathArrayBackend(self._arr.sort())


def get_all_backends() -> List[Backend]:
    """Return instances of every available backend."""
    backends: List[Backend] = [NumPyBackend(), ListBackend()]
    if HAS_RMATH:
        backends.insert(0, RmathArrayBackend())
        backends.insert(0, RmathVectorBackend())
    return backends
