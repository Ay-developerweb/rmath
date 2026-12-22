"""Regression tests for direct GEMM on validated strided 2-D views."""

import numpy as np
import pytest

from rmath.array import Array


def _array(values, dtype):
    result = Array.from_numpy(np.asarray(values))
    return result.astype("float32") if dtype == "float32" else result


def _assert_matches_numpy_and_contiguous(a, b, lhs, rhs, dtype, rtol):
    # float32 accumulation error grows with the inner dimension, and NumPy's own float32 result
    # carries it too, so compare against a float64 reference and let the float32 tolerance grow
    # with the inner dimension (it stays at `rtol` for short ones).
    expected = lhs.astype("float64") @ rhs.astype("float64")
    if dtype == "float32":
        rtol = rtol * max(1.0, lhs.shape[1] / 50)
    got = a.matmul(b).to_numpy()

    contiguous_a = _array(a.to_numpy().copy(), dtype)
    contiguous_b = _array(b.to_numpy().copy(), dtype)
    contiguous_result = contiguous_a.matmul(contiguous_b).to_numpy()

    assert got.shape == expected.shape
    assert got.dtype == np.dtype(dtype)
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=rtol)
    np.testing.assert_allclose(got, contiguous_result, rtol=rtol, atol=rtol)


@pytest.mark.parametrize("dtype,rtol", [("float64", 1e-12), ("float32", 1e-5)])
def test_large_transposed_lhs_ols_shape(dtype, rtol):
    rng = np.random.default_rng(410)
    lhs_base = rng.standard_normal((5_000, 40)).astype(dtype)
    rhs = rng.standard_normal((5_000, 1)).astype(dtype)

    lhs_view = _array(lhs_base, dtype).transpose()
    rhs_array = _array(rhs, dtype)

    _assert_matches_numpy_and_contiguous(
        lhs_view, rhs_array, lhs_base.T, rhs, dtype, rtol
    )


@pytest.mark.parametrize("dtype,rtol", [("float64", 1e-12), ("float32", 1e-5)])
def test_small_transposed_lhs(dtype, rtol):
    rng = np.random.default_rng(411)
    lhs_base = rng.standard_normal((3, 7)).astype(dtype)
    rhs = rng.standard_normal((3, 5)).astype(dtype)

    lhs_view = _array(lhs_base, dtype).transpose()
    rhs_array = _array(rhs, dtype)

    _assert_matches_numpy_and_contiguous(
        lhs_view, rhs_array, lhs_base.T, rhs, dtype, rtol
    )


@pytest.mark.parametrize("dtype,rtol", [("float64", 1e-12), ("float32", 1e-5)])
def test_transposed_rhs(dtype, rtol):
    rng = np.random.default_rng(412)
    lhs = rng.standard_normal((4, 3)).astype(dtype)
    rhs_base = rng.standard_normal((5, 3)).astype(dtype)

    lhs_array = _array(lhs, dtype)
    rhs_view = _array(rhs_base, dtype).transpose()

    _assert_matches_numpy_and_contiguous(
        lhs_array, rhs_view, lhs, rhs_base.T, dtype, rtol
    )


@pytest.mark.parametrize("dtype,rtol", [("float64", 1e-12), ("float32", 1e-5)])
def test_both_operands_transposed(dtype, rtol):
    rng = np.random.default_rng(413)
    lhs_base = rng.standard_normal((3, 7)).astype(dtype)
    rhs_base = rng.standard_normal((5, 3)).astype(dtype)

    lhs_view = _array(lhs_base, dtype).transpose()
    rhs_view = _array(rhs_base, dtype).transpose()

    _assert_matches_numpy_and_contiguous(
        lhs_view, rhs_view, lhs_base.T, rhs_base.T, dtype, rtol
    )


@pytest.mark.parametrize("dtype,rtol", [("float64", 1e-12), ("float32", 1e-5)])
def test_sliced_views_with_nonzero_offsets(dtype, rtol):
    rng = np.random.default_rng(414)
    lhs_base = rng.standard_normal((30, 8)).astype(dtype)
    rhs_base = rng.standard_normal((8, 7)).astype(dtype)

    lhs_view = _array(lhs_base, dtype)[10:20]
    rhs_view = _array(rhs_base, dtype)[:, 2:5]

    _assert_matches_numpy_and_contiguous(
        lhs_view, rhs_view, lhs_base[10:20], rhs_base[:, 2:5], dtype, rtol
    )
