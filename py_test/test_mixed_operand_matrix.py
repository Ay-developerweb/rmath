"""Ordered-pair operand matrix: every class pair x op must work in both orders."""

import itertools
import math

import numpy as np
import pytest

from rmath.vector import Vector, Vector32, VectorInt, VectorInt32

CLS = {
    "V64": (Vector, np.float64),
    "V32": (Vector32, np.float32),
    "I64": (VectorInt, np.int64),
    "I32": (VectorInt32, np.int32),
}
A = [7, -5, 3, -11, 13, -2, 9, -4]
B = [3, -2, -5, 4, 13, 7, -2, 9]
NPF = {
    "+": "add",
    "-": "subtract",
    "*": "multiply",
    "/": "true_divide",
    "//": "floor_divide",
    "%": "mod",
}
OPS = list(NPF)


@pytest.mark.parametrize("lhs,rhs,op", list(itertools.product(CLS, CLS, OPS)))
def test_ordered_pair_matrix(lhs, rhs, op):
    cls_a, dt_a = CLS[lhs]
    cls_b, dt_b = CLS[rhs]
    va, vb = cls_a(A), cls_b(B)
    na, nb = np.array(A, dt_a), np.array(B, dt_b)
    with np.errstate(all="ignore"):
        want = getattr(np, NPF[op])(na, nb)
    got = eval(f"va {op} vb")  # must not raise
    got_l, want_l = got.tolist(), want.tolist()
    assert len(got_l) == len(want_l)
    for i, (g, w) in enumerate(zip(got_l, want_l)):
        assert math.isclose(float(g), float(w), rel_tol=1e-5, abs_tol=1e-9), (
            f"{lhs} {op} {rhs} at [{i}]: got {g!r}, numpy {w!r}"
        )


POW_PAIRS = [
    (Vector, Vector32),
    (Vector, VectorInt),
    (Vector, VectorInt32),
    (Vector32, Vector),
    (Vector32, VectorInt),
    (Vector32, VectorInt32),
]


@pytest.mark.parametrize("l,r", POW_PAIRS)
def test_pow_float_left_mixed(l, r):
    va, vb = l(A), r(B)
    base_dt = np.float64 if l is Vector else np.float32
    exp_dt = {Vector: np.float64, Vector32: np.float32, VectorInt: np.int64, VectorInt32: np.int32}[r]
    with np.errstate(all="ignore"):
        want = np.power(np.array(A, base_dt), np.array(B, exp_dt))
    got = (va ** vb).tolist()  # must not raise
    for g, w in zip(got, want.tolist()):
        assert math.isclose(float(g), float(w), rel_tol=1e-5, abs_tol=1e-9), (
            f"{l.__name__} ** {r.__name__}: got {g!r}, numpy {w!r}"
        )
