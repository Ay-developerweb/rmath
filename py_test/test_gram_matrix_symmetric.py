"""Regression tests for the symmetric blocked Gram-matrix path."""

import numpy as np
import pytest

from rmath.array import Array


def _array(values, dtype):
    result = Array.from_numpy(np.asarray(values, dtype=dtype))
    return result.astype("float32") if dtype == "float32" else result


@pytest.mark.parametrize("dtype,rtol", [("float64", 1e-12), ("float32", 1e-5)])
@pytest.mark.parametrize(
    "shape",
    [
        (5_000, 40),
        (7, 3),
        (3, 7),
        (1, 1),
        (100, 100),
        (1_000, 1),
    ],
)
def test_gram_matrix_is_symmetric_and_matches_numpy_and_matmul(dtype, rtol, shape):
    rng = np.random.default_rng(910 + shape[0] + shape[1])
    values = rng.standard_normal(shape).astype(dtype)
    a = _array(values, dtype)

    got = a.gram_matrix().to_numpy()
    expected = values.T @ values
    matmul_result = a.transpose().matmul(a).to_numpy()

    assert got.shape == (shape[1], shape[1])
    assert got.dtype == np.dtype(dtype)
    assert np.array_equal(got, got.T)
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=rtol)
    np.testing.assert_allclose(got, matmul_result, rtol=rtol, atol=rtol)
