import math

import pytest

from rmath import stats as rs


@pytest.mark.parametrize(
    "df,q,expected",
    [
        (1.0, 1e-10, -3183098861.8379064),
        (1e6, 0.975, 1.9599663568141072),
        (1e8, 0.975, 1.9599640082627667),
        (2.0, 0.975, 4.302652729749464),
        (10.0, 0.975, 2.2281388519649385),
        (10.0, 0.025, -2.2281388519649385),
    ],
)
def test_student_t_ppf(df, q, expected):
    assert rs.StudentT(0.0, 1.0, df).ppf(q) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("df", [0.5, 1.0, 7.0, 1e5, 1e8, 1e12])
@pytest.mark.parametrize("q", [1e-6, 0.2, 0.5, 0.9])
def test_student_t_ppf_inverts_cdf(df, q):
    dist = rs.StudentT(1.0, 2.0, df)
    assert dist.cdf(dist.ppf(q)) == pytest.approx(q, rel=1e-9)


@pytest.mark.parametrize(
    "dist", [rs.Normal(0.0, 1.0), rs.StudentT(0.0, 1.0, 3.0), rs.Exponential(2.0)]
)
def test_ppf_rejects_bad_probability(dist):
    for q in (-1.0, 1.5):
        with pytest.raises(ValueError):
            dist.ppf(q)


def test_exponential_ppf():
    assert rs.Exponential(2.0).ppf(0.5) == pytest.approx(math.log(2) / 2, rel=1e-15)


def test_poisson_cdf_negative():
    assert rs.Poisson(3.0).cdf(-1) == 0.0


def test_regression_length_mismatch():
    with pytest.raises(ValueError):
        rs.linear_regression([1.0, 2.0, 3.0], [1.0, 2.0])


def test_nan_propagates():
    data = [1.0, float("nan"), 3.0, 4.0]
    assert math.isnan(rs.mad(data))
    assert math.isnan(rs.spearman_correlation(data, [1.0, 2.0, 3.0, 4.0]))


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_shape_statistics_are_scale_invariant(scale):
    data = [1.0, 2.0, 3.0, 4.0, 10.0]
    scaled = [x * scale for x in data]
    for f in (rs.skewness, rs.kurtosis):
        assert f(scaled) == pytest.approx(f(data), rel=1e-12)
    assert rs.describe(scaled)["std"] == pytest.approx(rs.describe(data)["std"] * scale, rel=1e-12)
