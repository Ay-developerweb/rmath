import math
import pickle

import pytest

import rmath.stats as rs


@pytest.mark.parametrize("a, b, t, p", [
    ([2.1, 3.5, 4.0, 5.2, 6.1], [3.0, 3.9, 4.4, 5.0], 0.12960411692693663, 0.900877335636),
    ([20, 22, 19, 24, 25], [30, 29, 35, 32, 31], -6.118878816098721, 0.000295527243845),
])
def test_t_test_p_value(a, b, t, p):
    got_t, got_p = rs.t_test(a, b)
    assert got_t == pytest.approx(t, rel=1e-9)
    assert got_p == pytest.approx(p, rel=1e-8)


def test_t_test_undefined_inputs_are_nan():
    assert math.isnan(rs.t_test([1.0], [2.0, 3.0])[1])
    assert math.isnan(rs.t_test([1.0, 1.0], [1.0, 1.0])[1])


@pytest.mark.parametrize("groups, f, p, df", [
    ([[1, 2, 3, 4, 5], [2, 4, 5, 4, 5]], 1.25, 0.295999304916, (1, 8)),
    ([[1, 2, 3], [4, 5, 6], [7, 9, 11]], 18.5, 0.00271674192209, (2, 6)),
])
def test_anova_p_value(groups, f, p, df):
    result = rs.anova_oneway(groups)
    assert result.statistic == pytest.approx(f)
    assert result.pvalue == pytest.approx(p, rel=1e-8)
    assert (result.df_between, result.df_within) == df

    statistic, df_between, df_within = result
    assert (statistic, df_between, df_within) == result == (result.statistic, *df)

    copy = pickle.loads(pickle.dumps(result))
    assert copy == result and copy.pvalue == result.pvalue
