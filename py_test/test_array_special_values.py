import numpy as np
import pytest
from rmath.array import Array

VALUES = [np.nan, np.inf, -np.inf, 1e20, -1e20, 3e9, -3e9, 2.5, -2.5, 0.5, -0.5,
          0.49999999999999994, 0.0]


def round_half_away(x):
    whole = np.trunc(x)
    with np.errstate(invalid="ignore"):
        return whole + np.where(np.abs(x - whole) >= 0.5, np.sign(x), 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("name,ref", [
    ("floor", np.floor), ("ceil", np.ceil), ("trunc", np.trunc), ("round", round_half_away),
])
def test_rounding_keeps_nan_infinity_and_large_values(name, ref, dtype):
    x = np.array(VALUES, dtype=dtype)
    np.testing.assert_array_equal(getattr(Array(x), name)().to_numpy(), ref(x))


@pytest.mark.parametrize("data", [[np.nan, 1, 3], [1, np.nan, 3], [1, 3, np.nan], [np.nan, 1]])
def test_order_statistics_propagate_nan(data):
    a = Array([float(v) for v in data])
    assert np.isnan(a.median())
    assert np.isnan(a.ptp())
    assert np.isnan(a.percentile(50))


@pytest.mark.parametrize("q", [-1, 101, 150, float("nan")])
def test_percentile_rejects_q_outside_range(q):
    with pytest.raises(ValueError, match="between 0 and 100"):
        Array([1.0, 2.0, 3.0]).percentile(q)


def test_percentile_bounds_still_work():
    a = Array([3.0, 1.0, 2.0])
    assert (a.percentile(0), a.percentile(50), a.percentile(100)) == (1.0, 2.0, 3.0)
