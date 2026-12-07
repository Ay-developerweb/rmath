"""Tests for rmath.stats.correlation_matrix.

The implementation standardizes the rows once and multiplies them with the
blocked gemm kernel, so these tests pin both correctness (including constant,
NaN and non-contiguous inputs) and the dtype behavior.
"""

import numpy as np
import pytest

import rmath as rm
import rmath.stats as rs


def _corr(a):
    return np.asarray(rs.correlation_matrix(a))


def test_matches_numpy_small():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((6, 257))
    got = _corr(rm.Array(x.tolist()))
    want = np.corrcoef(x)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def test_matches_numpy_above_parallel_threshold():
    # 3 x 9000 = 27k elements, above the 8192-element Rayon crossover.
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 9000))
    got = _corr(rm.Array(x.tolist()))
    want = np.corrcoef(x)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def test_output_is_exactly_symmetric_and_unit_diagonal():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((8, 37))
    got = _corr(rm.Array(x.tolist()))
    assert np.array_equal(got, got.T)
    assert np.array_equal(np.diag(got), np.ones(8))


def test_single_variable():
    got = _corr(rm.Array([[1.0, 2.0, 4.0, 8.0]]))
    assert got.shape == (1, 1)
    assert got[0, 0] == 1.0


def test_zero_variables():
    got = _corr(rm.Array.zeros(0, 5))
    assert got.shape == (0, 0)


def test_constant_rows_have_zero_off_diagonal():
    x = np.array(
        [
            [5.0, 5.0, 5.0, 5.0],
            [1.0, 2.0, 3.0, 4.0],
            [-2.0, -2.0, -2.0, -2.0],
            [2.0, 4.0, 6.0, 8.0],
        ]
    )
    got = _corr(rm.Array(x.tolist()))
    # Constant rows keep a unit diagonal but correlate 0 with everything else.
    assert np.array_equal(np.diag(got), np.ones(4))
    assert got[0, 1] == 0.0
    assert got[0, 2] == 0.0
    assert got[0, 3] == 0.0
    assert got[2, 1] == 0.0
    assert got[2, 3] == 0.0
    # The two perfectly correlated non-constant rows.
    assert got[1, 3] == pytest.approx(1.0)
    assert got[3, 1] == pytest.approx(1.0)


def test_nan_row_propagates_but_diagonal_stays_one():
    got = _corr(
        rm.Array(
            [
                [1.0, 2.0, float("nan"), 4.0],
                [1.0, 2.0, 3.0, 4.0],
                [2.0, 4.0, 6.0, 8.0],
            ]
        )
    )
    assert got[0, 0] == 1.0
    assert np.isnan(got[0, 1])
    assert np.isnan(got[0, 2])
    assert np.isnan(got[1, 0])
    assert got[1, 2] == pytest.approx(1.0)


def test_non_contiguous_transposed_view_matches_contiguous():
    rng = np.random.default_rng(3)
    base = rng.standard_normal((300, 5))  # observations x variables
    view = rm.Array(base.tolist()).T      # 5 x 300, swapped strides
    got = _corr(view)
    want = np.corrcoef(base.T)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def test_f32_input_preserves_dtype_and_matches_f64():
    rng = np.random.default_rng(4)
    x = rng.standard_normal((4, 100)).astype(np.float32)
    a32 = rm.Array(x.tolist()).astype("float32")
    got = rs.correlation_matrix(a32)
    assert got.dtype == "float32"
    want = np.corrcoef(x.astype(np.float64))
    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-5, atol=1e-5)


def test_rejects_non_2d():
    with pytest.raises(ValueError):
        rs.correlation_matrix(rm.Array([1.0, 2.0, 3.0]))


def test_rejects_single_observation():
    with pytest.raises(ValueError):
        rs.correlation_matrix(rm.Array([[1.0], [2.0]]))
