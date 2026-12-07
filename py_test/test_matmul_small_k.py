"""Regression tests for tiny-inner-dimension matrix multiplication."""

import numpy as np
import pytest

from rmath.array import Array


def _array(values, dtype):
    result = Array.from_numpy(values)
    return result.astype("float32") if dtype == "float32" else result


def _exact_values(shape, seed):
    # Binary fractions keep the reference products exactly representable,
    # allowing a strict comparison for both f32 and f64.
    rng = np.random.default_rng(seed)
    return rng.integers(-8, 9, size=shape).astype(np.float64) / 8.0


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "m,k,n",
    [
        (1, 1, 1),
        (5, 3, 3),
        (100_000, 3, 3),
        (100_000, 4, 2),
        (17, 8, 8),
        (17, 9, 8),  # k=9 is just outside the small-k fast path
    ],
)
def test_small_dimension_matmul_matches_numpy(dtype, m, k, n):
    lhs = _exact_values((m, k), seed=10 + k)
    rhs = _exact_values((k, n), seed=20 + n)

    a = _array(lhs, dtype)
    b = _array(rhs, dtype)
    got = a.matmul(b).to_numpy()
    expected = lhs.astype(dtype) @ rhs.astype(dtype)

    assert got.dtype == np.dtype(dtype)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_small_dimension_matmul_transposed_inputs(dtype):
    m, k, n = 31, 3, 2
    lhs = _exact_values((m, k), seed=31)
    rhs = _exact_values((k, n), seed=32)

    # Construct non-contiguous Array views by transposing owned base arrays.
    a = _array(lhs.T.copy(), dtype).transpose()
    b = _array(rhs.T.copy(), dtype).transpose()

    got = a.matmul(b).to_numpy()
    expected = lhs.astype(dtype) @ rhs.astype(dtype)

    assert got.dtype == np.dtype(dtype)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype,rtol", [("float64", 1e-12), ("float32", 1e-5)])
@pytest.mark.parametrize("m,k,n", [(100_000, 3, 3), (1_000, 8, 8)])
def test_small_dimension_matmul_random_normal(dtype, rtol, m, k, n):
    rng = np.random.default_rng(2026 + k)
    lhs = rng.standard_normal((m, k)).astype(dtype)
    rhs = rng.standard_normal((k, n)).astype(dtype)

    got = _array(lhs, dtype).matmul(_array(rhs, dtype)).to_numpy()
    expected = lhs @ rhs

    assert got.shape == (m, n)
    assert got.dtype == np.dtype(dtype)
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=rtol)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_small_dimension_matmul_empty_rows(dtype):
    lhs = np.empty((0, 3), dtype=dtype)
    rhs = np.ones((3, 2), dtype=dtype)

    got = _array(lhs, dtype).matmul(_array(rhs, dtype)).to_numpy()

    assert got.shape == (0, 2)
    assert got.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(got, np.empty((0, 2), dtype=dtype))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_small_dimension_matmul_zero_inner_dimension(dtype):
    lhs = np.empty((4, 0), dtype=dtype)
    rhs = np.empty((0, 3), dtype=dtype)

    got = _array(lhs, dtype).matmul(_array(rhs, dtype)).to_numpy()

    assert got.shape == (4, 3)
    assert got.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(got, np.zeros((4, 3), dtype=dtype))
