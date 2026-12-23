import math

import numpy as np
import pytest

import rmath as rm


def test_det_and_slogdet_share_sign_and_log_magnitude_for_ill_conditioned_matrix():
    rng = np.random.default_rng(11)
    matrix = rng.standard_normal((12, 4)) @ rng.standard_normal((4, 12))
    array = rm.Array(matrix.tolist())

    determinant = rm.linalg.det(array)
    sign, logabsdet = rm.linalg.slogdet(array)

    # This matrix is mathematically rank-deficient. Its computed nonzero
    # determinant is roundoff-sensitive, so compare the two rmath APIs rather
    # than requiring agreement with a different LU implementation.
    assert determinant != 0.0
    assert math.copysign(1.0, determinant) == sign
    assert math.log(abs(determinant)) == pytest.approx(logabsdet, abs=1e-12)


def test_det_and_slogdet_remain_consistent_for_regular_and_negative_matrices():
    for values in (
        [[4.0, 1.0], [2.0, 3.0]],
        [[1.0, 0.0], [0.0, -2.0]],
        [[1.0, 2.0], [3.0, 4.0]],
    ):
        array = rm.Array(values)
        determinant = array.det()
        sign, logabsdet = array.slogdet()

        assert math.copysign(1.0, determinant) == sign
        assert math.log(abs(determinant)) == pytest.approx(logabsdet, abs=1e-12)


def test_det_and_slogdet_agree_for_exactly_singular_matrix():
    array = rm.Array([[1.0, 2.0], [2.0, 4.0]])

    assert array.det() == 0.0
    sign, logabsdet = array.slogdet()
    assert sign == 0.0
    assert logabsdet == -math.inf
