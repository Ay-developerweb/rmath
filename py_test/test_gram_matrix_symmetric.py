"""Regression tests for the symmetric blocked Gram-matrix path."""

import numpy as np
import pytest

from rmath.array import Array


def _array(values, dtype):
    result = Array.from_numpy(np.asarray(values, dtype=dtype))
    return result.astype("float32") if dtype == "float32" else result


@pytest.mark.parametrize("dtype", ["float64", "float32"])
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
def test_gram_matrix_is_symmetric_and_matches_numpy_and_matmul(dtype, shape):
    rng = np.random.default_rng(910 + shape[0] + shape[1])
    values = rng.standard_normal(shape).astype(dtype)
    a = _array(values, dtype)

    got = a.gram_matrix().to_numpy()
    matmul_result = a.transpose().matmul(a).to_numpy()
    ref = values.astype(np.float64).T @ values.astype(np.float64)

    tol = (
        1e-12 * max(1.0, np.abs(ref).max())
        if dtype == "float64"
        else 2e-6 * np.abs(ref).max()
    )

    assert got.shape == (shape[1], shape[1])
    assert got.dtype == np.dtype(dtype)
    assert np.array_equal(got, got.T)
    assert np.abs(got - ref).max() <= tol
    assert np.abs(got - matmul_result).max() <= tol
