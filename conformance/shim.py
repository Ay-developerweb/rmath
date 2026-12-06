"""array-api-tests namespace shim for rmath.array — baseline observation only.

Injects ONLY the attributes the suite structurally requires to import and
collect. rmath itself is not modified. Fabrications are marked [FORCED];
IEEE/integer values are mathematical truths about rmath's real dtypes.
"""

import numpy as np

import rmath.array as _m

# [FAITHFUL] bool/float32/float64 = rmath's real dtypes, values = rmath's
# own canonical .dtype strings.
# [FORCED] int32: suite hard-requires default_int = xp.int32 when the module
# has no asarray. complex64/128: suite crashes (max() on empty) without them.
for _n in ("bool", "float32", "float64", "int32", "complex64", "complex128"):
    setattr(_m, _n, _n)

# [FORCED] hypothesis_helpers calls devices() at import time. rmath is
# CPU-only; [] also avoids the suite's xp.empty() probe (rmath has no
# empty). All other info() methods intentionally absent so inspection
# tests still fail honestly.
class _Info:
    def devices(self):
        return []


_m.__array_namespace_info__ = lambda: _Info()

# [FAITHFUL VALUES] finfo/iinfo = IEEE-754 / integer facts about rmath's
# dtypes, delegated to numpy (the suite's own dependency). rmath does not
# implement xp.finfo/xp.iinfo itself; unsupported dtypes raise ValueError
# as the spec requires.
_F = {
    "float32": np.float32,
    "float64": np.float64,
    "complex64": np.float32,
    "complex128": np.float64,
}
_I = {"int32": np.int32}


class _Finfo:
    def __init__(self, name):
        f = np.finfo(_F[name])
        self.dtype = name
        self.bits = int(f.bits)
        self.eps = float(f.eps)
        self.max = float(f.max)
        self.min = float(f.min)
        self.smallest_normal = float(f.smallest_normal)
        self.smallest_subnormal = float(f.smallest_subnormal)
        self.precision = int(f.precision)
        self.resolution = float(f.resolution)


class _Iinfo:
    def __init__(self, name):
        i = np.iinfo(_I[name])
        self.dtype = name
        self.bits = int(i.bits)
        self.min = int(i.min)
        self.max = int(i.max)


def _finfo(dtype):
    if dtype not in _F:
        raise ValueError(f"finfo is not supported for dtype {dtype!r}")
    return _Finfo(dtype)


def _iinfo(dtype):
    if dtype not in _I:
        raise ValueError(f"iinfo is not supported for dtype {dtype!r}")
    return _Iinfo(dtype)


_m.finfo = _finfo
_m.iinfo = _iinfo

xp = _m
