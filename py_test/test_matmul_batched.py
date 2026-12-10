"""Batched matmul: results, broadcasting, dtypes and shape errors."""
import numpy as np
import pytest

from rmath.array import Array


def _mm(a, b):
    return np.asarray(Array(a).matmul(Array(b)).to_numpy())


@pytest.mark.parametrize(
    "sa, sb",
    [
        ((8, 100, 100), (8, 100, 100)),      # small: parallel across the batch
        ((16, 256, 256), (16, 256, 256)),    # at the parallel/serial boundary
        ((3, 300, 300), (3, 300, 300)),      # large: one multi-threaded GEMM per matrix
        ((8, 40, 30), (1, 30, 20)),          # broadcast right operand
        ((1, 40, 30), (8, 30, 20)),          # broadcast left operand
        ((8, 40, 30), (30, 20)),             # 2-D right operand
        ((20, 30), (8, 30, 20)),             # 2-D left operand
        ((2, 1, 17, 9), (1, 5, 9, 13)),      # 4-D with broadcasting on both sides
        ((5, 7, 1), (5, 1, 3)),              # k == 1
        ((10, 3, 5), (10, 5, 1)),            # n == 1
        ((4, 1, 6), (4, 6, 8)),              # m == 1
    ],
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_batched_matmul_matches_numpy(sa, sb, dtype):
    rng = np.random.default_rng(sum(sa) * 31 + sum(sb))
    a = rng.normal(size=sa).astype(dtype)
    b = rng.normal(size=sb).astype(dtype)
    got = _mm(a, b)
    want = np.matmul(a.astype(np.float64), b.astype(np.float64))
    assert got.shape == want.shape
    scale = max(1.0, float(np.max(np.abs(want))))
    rtol = 2e-4 if dtype is np.float32 else 1e-10
    np.testing.assert_allclose(got, want, rtol=rtol, atol=rtol * scale)


def test_batched_matmul_mixed_dtypes():
    rng = np.random.default_rng(5)
    a = rng.normal(size=(8, 20, 30)).astype(np.float32)
    b = rng.normal(size=(8, 30, 10))
    got = _mm(a, b)
    want = np.matmul(a.astype(np.float64), b)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("sa, sb", [((4, 5, 6), (4, 7, 3)), ((4, 5, 6), (7, 3))])
def test_batched_matmul_inner_dimension_mismatch_raises(sa, sb):
    with pytest.raises(ValueError):
        Array(np.ones(sa)).matmul(Array(np.ones(sb)))


def test_batched_matmul_incompatible_batch_dims_raises():
    with pytest.raises(ValueError):
        Array(np.ones((3, 4, 4))).matmul(Array(np.ones((5, 4, 4))))
