import math

import pytest

import rmath as rm
import rmath.stats as rs


@pytest.mark.parametrize("data, g2", [([1, 2, 3, 4, 5], -1.2), ([1, 2, 3, 4, 10], 3.152)])
def test_kurtosis_is_bias_corrected(data, g2):
    assert rs.kurtosis(data) == pytest.approx(g2)
    assert rs.describe(data)["kurtosis"] == pytest.approx(g2)


def test_too_few_values():
    with pytest.raises(ValueError, match="at least four"):
        rs.kurtosis([1.0, 2.0, 3.0])
    summary = rs.describe([1.0, 2.0])
    assert math.isnan(summary["skewness"]) and math.isnan(summary["kurtosis"])


def test_constant_input_correlation_is_nan():
    assert math.isnan(rs.correlation([1.0, 1.0, 1.0], [2.0, 3.0, 4.0]))
    assert math.isnan(rs.spearman_correlation([1.0, 1.0, 1.0], [2.0, 3.0, 4.0]))


def test_empty_sum_is_positive_zero():
    assert math.copysign(1.0, rs.sum([])) == 1.0


@pytest.mark.parametrize("x", [i / 10 for i in range(-40, 41)])
def test_erf_matches_math(x):
    assert rm.special.erf(x) == pytest.approx(math.erf(x), rel=1e-15, abs=1e-15)
