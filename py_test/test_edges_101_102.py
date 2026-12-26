import math

import pytest

import rmath as rm
import rmath.stats as rs


@pytest.mark.parametrize("x", [0.0, -1.0, -2.0, -3.0, -10.0])
def test_gamma_poles_are_infinite(x):
    assert rm.special.gamma(x) == math.inf
    assert rm.special.ln_gamma(x) == math.inf


@pytest.mark.parametrize("x", [0.5, -0.5, -1.5, 5.0])
def test_gamma_away_from_poles_is_unchanged(x):
    assert rm.special.gamma(x) == pytest.approx(math.gamma(x))


def test_nan_data_gives_nan_shape_statistics():
    data = [1.0, float("nan"), 3.0, 4.0]  # kurtosis needs four values
    summary = rs.describe(data)
    for key in ("mean", "variance", "std", "skewness", "kurtosis"):
        assert math.isnan(summary[key]), key
    assert math.isnan(rs.skewness(data))
    assert math.isnan(rs.kurtosis(data))
