"""Regression tests: // and % must match Python/NumPy floor semantics."""

import math

import numpy as np
import pytest

from rmath import Scalar
from rmath.vector import Vector, Vector32, VectorInt, VectorInt32

P = [-3, 3, -2, 2, 7, -7, 5, -5, 0]
D = [2, -2, -3, 3, -3, 3, -1, -1, 1]


@pytest.mark.parametrize("cls,dt", [(VectorInt32, np.int32), (VectorInt, np.int64)])
def test_int_floordiv_mod_matches_numpy(cls, dt):
    v, d = cls(P), cls(D)
    a, b = np.array(P, dt), np.array(D, dt)
    assert (v // d).tolist() == np.floor_divide(a, b).tolist()
    assert (v % d).tolist() == np.mod(a, b).tolist()


@pytest.mark.parametrize("cls,dt", [(VectorInt32, np.int32), (VectorInt, np.int64)])
def test_int_scalar_ops_match_python(cls, dt):
    v = cls(P)
    a = np.array(P, dt)
    assert (v // 3).tolist() == [x // 3 for x in P]
    assert (v % -3).tolist() == [x % -3 for x in P]
    assert (v // -3).tolist() == np.floor_divide(a, -3).tolist()
    assert (7 // v).tolist() == [7 // x if x else 0 for x in P]
    assert (-7 // v).tolist() == [-7 // x if x else 0 for x in P]
    assert (7 % v).tolist() == [7 % x if x else 0 for x in P]


def test_int_zero_divisor_guards():
    z = VectorInt32([0, 2])
    assert (5 // z).tolist() == [0, 2]
    assert (5 % z).tolist() == [0, 1]
    z64 = VectorInt([0, 2])
    assert (5 // z64).tolist() == [0, 2]
    assert (5 % z64).tolist() == [0, 1]
    with pytest.raises(ZeroDivisionError):
        VectorInt32([1, 2]) // 0
    with pytest.raises(ZeroDivisionError):
        VectorInt32([1, 2]) % 0


def test_int_divmod_identity():
    v, d = VectorInt32(P), VectorInt32(D)
    q, r = v // d, v % d
    assert (q * d + r).tolist() == P
    v64, d64 = VectorInt(P), VectorInt(D)
    assert (v64 // d64 * d64 + v64 % d64).tolist() == P


@pytest.mark.parametrize("cls,dt", [(Vector, np.float64), (Vector32, np.float32)])
def test_float_mod_floored_matches_python(cls, dt):
    v, d = cls(P), cls(D)
    a, b = np.array(P, dt), np.array(D, dt)
    want_mod = [x % y for x, y in zip(P, D)]
    want_div = [x // y for x, y in zip(P, D)]
    got_mod = (v % d).tolist()
    got_div = (v // d).tolist()
    for g, w in zip(got_mod, want_mod):
        assert math.isclose(g, w, rel_tol=1e-6, abs_tol=1e-6)
    for g, w in zip(got_div, want_div):
        assert math.isclose(g, w, rel_tol=1e-6, abs_tol=1e-6)
    np.testing.assert_allclose(np.mod(a, b), want_mod, rtol=1e-6)


@pytest.mark.parametrize("cls", [Vector, Vector32])
def test_float_divmod_identity(cls):
    v, d = cls(P), cls(D)
    rec = (v // d * d + v % d).tolist()
    for x, y in zip(rec, [float(p) for p in P]):
        assert math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9)


@pytest.mark.parametrize("cls", [Vector, Vector32])
def test_reflected_float_scalar_ops(cls):
    v = cls([-3.0, 2.0])
    assert (5 // v).tolist() == [-2.0, 2.0]
    assert (5 % v).tolist() == [-1.0, 1.0]
    assert (5.0 // v).tolist() == [-2.0, 2.0]
    assert (5.0 % v).tolist() == [-1.0, 1.0]


def test_scalar_mod_matches_python():
    for x, y in [(-3.0, 2.0), (3.0, -2.0), (-3.0, -2.0), (7.0, -3.0), (10.0, 3.0)]:
        assert float(Scalar(x) % y) == pytest.approx(x % y)
        assert float(y % Scalar(x)) == pytest.approx(y % x)
        assert float(Scalar(x) // y) == pytest.approx(x // y)
        assert float(y // Scalar(x)) == pytest.approx(y // x)


def test_mixed_int_promotion_floor():
    v32, v64 = VectorInt32(P), VectorInt(P)
    a32, a64 = np.array(P, np.int32), np.array(P, np.int64)
    d32 = VectorInt32(D)
    d64 = VectorInt(D)
    assert (v32 // d64).tolist() == np.floor_divide(a32, np.array(D, np.int64)).tolist()
    assert (v64 // d32).tolist() == np.floor_divide(a64, np.array(D, np.int64)).tolist()
    assert (v32 % d64).tolist() == np.mod(a32, np.array(D, np.int64)).tolist()
    assert (v64 % d32).tolist() == np.mod(a64, np.array(D, np.int64)).tolist()
