"""
py_test/test_nan_semantics.py
==============================
NumPy-parity NaN semantics for comparison-based reductions.

NumPy rules locked in here:
  * max/min (and axis variants) PROPAGATE NaN: any NaN input => NaN result.
  * argmax/argmin return the index of the FIRST NaN when NaN is present.
  * sum/mean propagate NaN through IEEE arithmetic (guard against regressions).

Covers Array, Tensor, Vector, Vector32; f64 and f32; the serial path
(< 524_288 elements) and the parallel path (>= 524_288); both axis branches;
and the f32 axis=0 path that previously aborted the interpreter.
"""

import math
import warnings

import numpy as np
import pytest

import rmath.array as ra
from rmath.vector import Vector, Vector32

PAR_SIZE = 600_000  # above Array's 524_288 parallel threshold


def _vec(v):
    return np.array(v.tolist())


# ---------------------------------------------------------------- Array: max/min

@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("pos", ["first", "mid", "last", "all"])
def test_array_max_min_nan_small(dtype, pos):
    x = np.array([1.0, 3.0, 2.0, -1.0])
    if pos == "first":
        x[0] = np.nan
    elif pos == "mid":
        x[2] = np.nan
    elif pos == "last":
        x[3] = np.nan
    else:
        x[:] = np.nan
    x = x.astype(dtype)
    a = ra.Array.from_numpy(x)
    assert math.isnan(np.max(x))  # NumPy reference agrees
    assert math.isnan(a.max())
    assert math.isnan(a.min())


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_array_max_min_nan_parallel_path(dtype):
    for pos in (10, 590_000):
        x = np.random.randn(PAR_SIZE).astype(dtype)
        x[pos] = np.nan
        a = ra.Array.from_numpy(x)
        assert math.isnan(np.max(x))
        assert math.isnan(a.max()), f"nan@{pos} {dtype} max"
        assert math.isnan(a.min()), f"nan@{pos} {dtype} min"


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_array_max_min_no_nan(dtype):
    x = np.random.randn(10_003).astype(dtype)
    a = ra.Array.from_numpy(x)
    assert a.max() == pytest.approx(np.max(x))
    assert a.min() == pytest.approx(np.min(x))
    big = np.random.randn(PAR_SIZE).astype(dtype)
    ab = ra.Array.from_numpy(big)
    assert ab.max() == pytest.approx(np.max(big))
    assert ab.min() == pytest.approx(np.min(big))


# ------------------------------------------------------- Array: argmax / argmin

@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_array_arg_nan_first_index(dtype):
    cases = [
        [1.0, 3.0, np.nan, 2.0],   # NaN mid
        [np.nan, 5.0, 0.0],        # NaN first
        [1.0, 3.0, 2.0, np.nan],   # NaN last
        [np.nan, np.nan, np.nan],  # all NaN
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for c in cases:
            x = np.array(c, dtype=dtype)
            a = ra.Array.from_numpy(x)
            assert int(a.argmax()) == np.argmax(x), f"argmax {c}"
            assert int(a.argmin()) == np.argmin(x), f"argmin {c}"


def test_array_arg_nan_first_of_many_parallel():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for dtype in (np.float64, np.float32):
            x = np.random.randn(PAR_SIZE).astype(dtype)
            x[10] = np.nan
            x[590_000] = np.nan  # later NaN must NOT win
            a = ra.Array.from_numpy(x)
            assert int(a.argmax()) == 10, f"{dtype} argmax"
            assert int(a.argmin()) == 10, f"{dtype} argmin"


def test_array_arg_no_nan_ties_and_parallel():
    x = np.array([5.0, 5.0, 1.0])  # first-max tie
    a = ra.Array.from_numpy(x)
    assert int(a.argmax()) == np.argmax(x)
    big = np.random.randn(PAR_SIZE)
    ab = ra.Array.from_numpy(big)
    assert int(ab.argmax()) == int(np.argmax(big))
    assert int(ab.argmin()) == int(np.argmin(big))


# ------------------------------------------------------------- Array: axis variants

@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_array_max_min_axis_nan(dtype):
    x = np.random.randn(6, 7).astype(dtype)
    x[3, 2] = np.nan  # column 2 (axis=0) and row 3 (axis=1) contain NaN
    a = ra.Array.from_numpy(x)
    np.testing.assert_array_equal(_vec(a.max(0)), np.max(x, axis=0))
    np.testing.assert_array_equal(_vec(a.min(0)), np.min(x, axis=0))
    np.testing.assert_array_equal(_vec(a.max(1)), np.max(x, axis=1))
    np.testing.assert_array_equal(_vec(a.min(1)), np.min(x, axis=1))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_array_axis_no_nan(dtype):
    x = np.random.randn(9, 11).astype(dtype)
    a = ra.Array.from_numpy(x)
    np.testing.assert_allclose(_vec(a.max(0)), np.max(x, axis=0), rtol=1e-6)
    np.testing.assert_allclose(_vec(a.min(0)), np.min(x, axis=0), rtol=1e-6)
    np.testing.assert_allclose(_vec(a.max(1)), np.max(x, axis=1), rtol=1e-6)
    np.testing.assert_allclose(_vec(a.min(1)), np.min(x, axis=1), rtol=1e-6)


def test_array_arg_axis_nan_first_index():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x = np.random.randn(8, 9)
        x[4, 1] = np.nan
        x[6, 7] = np.nan
        a = ra.Array.from_numpy(x)
        assert int(a.argmax(0).tolist()[1]) == 4  # column 1 -> first NaN row
        assert int(a.argmax(1).tolist()[4]) == 1  # row 4 -> first NaN col
        assert int(a.argmin(0).tolist()[1]) == 4
        assert int(a.argmin(1).tolist()[4]) == 1
        np.testing.assert_array_equal(_vec(a.argmax(0)), np.argmax(x, axis=0))
        np.testing.assert_array_equal(_vec(a.argmax(1)), np.argmax(x, axis=1))


def test_array_arg_axis_no_nan():
    x = np.random.randn(10, 12)
    a = ra.Array.from_numpy(x)
    np.testing.assert_array_equal(_vec(a.argmax(0)), np.argmax(x, axis=0))
    np.testing.assert_array_equal(_vec(a.argmax(1)), np.argmax(x, axis=1))
    np.testing.assert_array_equal(_vec(a.argmin(0)), np.argmin(x, axis=0))
    np.testing.assert_array_equal(_vec(a.argmin(1)), np.argmin(x, axis=1))


def test_array_f32_axis0_used_to_abort():
    # Regression: contiguous f32 + max/min(axis=0) aborted the interpreter
    # (data() panics on f32 storage).
    for dtype in (np.float32, np.float64):
        x = np.random.randn(5, 6).astype(dtype)
        a = ra.Array.from_numpy(x)
        np.testing.assert_array_equal(_vec(a.max(0)), np.max(x, axis=0))
        np.testing.assert_array_equal(_vec(a.min(0)), np.min(x, axis=0))


# -------------------------------------------------------------------- Tensor

@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_tensor_max_min_arg_nan(dtype):
    x = np.array([1.0, 3.0, np.nan, 2.0], dtype=dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = ra.Tensor(ra.Array.from_numpy(x))
        assert math.isnan(float(t.max()))
        assert math.isnan(float(t.min()))
        assert int(float(t.argmax())) == np.argmax(x)
        assert int(float(t.argmin())) == np.argmin(x)
        clean = np.array([1.0, 3.0, 0.0, 2.0], dtype=dtype)
        tc = ra.Tensor(ra.Array.from_numpy(clean))
        assert float(tc.max()) == pytest.approx(np.max(clean))
        assert int(float(tc.argmax())) == np.argmax(clean)


# -------------------------------------------------------------------- Vector

def test_vector_max_min_nan():
    v = Vector([1.0, math.nan, 3.0])
    assert math.isnan(v.max())
    assert math.isnan(v.min())
    np_x = np.array([1.0, np.nan, 3.0])
    assert v.argmax() == np.argmax(np_x)
    assert v.argmin() == np.argmin(np_x)
    clean = Vector([1.0, 5.0, 3.0])
    assert clean.max() == 5.0
    assert clean.argmin() == 0


def test_vector_nan_parallel_path():
    big = np.random.randn(400_000)
    big[390_000] = np.nan
    v = Vector(big.tolist())
    assert math.isnan(v.max())
    assert math.isnan(v.min())
    assert v.argmax() == 390_000
    assert v.argmin() == 390_000


# ----------------------------------------------------------------- Vector32

def test_vector32_max_min_nan():
    v = Vector32([1.0, math.nan, 3.0])
    assert math.isnan(v.max())
    assert math.isnan(v.min())
    np_x = np.array([1.0, np.nan, 3.0], dtype=np.float32)
    assert v.argmax() == np.argmax(np_x)
    assert v.argmin() == np.argmin(np_x)
    clean = Vector32([1.0, 5.0, 3.0])
    assert clean.max() == 5.0
    assert clean.min() == 1.0
    assert clean.argmax() == 1
    assert clean.argmin() == 0


# ------------------------------------------------------ sum / mean propagation

@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_sum_mean_propagate_nan(dtype):
    x = np.array([1.0, np.nan, 3.0], dtype=dtype)
    a = ra.Array.from_numpy(x)
    assert math.isnan(a.sum())
    assert math.isnan(a.mean())
    assert math.isnan(float(ra.Tensor(ra.Array.from_numpy(x)).sum()))
