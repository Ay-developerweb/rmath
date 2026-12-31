"""Column views read in place give the same answers as a copy."""
import math

import pytest

import rmath.array as ra


@pytest.mark.parametrize("rows", [1, 63, 64, 65, 300_001])
def test_column_view_matches_copy(rows):
    a = ra.Array.arange(0, rows * 3, 1).reshape([rows, 3])
    view = a[:, 1]
    values = [3.0 * i + 1 for i in range(rows)]
    assert view.copy().flatten().to_list() == values
    assert view.gt(rows).tolist() == [v > rows for v in values]
    assert (view <= 4).tolist() == [v <= 4 for v in values]
    assert view.isnan().sum() == 0
    assert view.isfinite().sum() == rows


def test_nan_and_inf_in_a_view():
    a = ra.Array([[1, math.nan], [math.inf, 2], [3, 4]])
    assert a[:, 0].isinf().tolist() == [False, True, False]
    assert a[:, 1].isnan().tolist() == [True, False, False]
    assert (a[:, 1] != 2).tolist() == [True, False, True]
