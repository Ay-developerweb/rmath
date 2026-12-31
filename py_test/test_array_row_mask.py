"""Keeping rows of a matrix with a boolean mask."""
import pytest

import rmath.array as ra
from rmath.vector import Vector

nan = float("nan")
ROWS = [[1, 10], [2, nan], [3, 30]]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_row_mask(dtype):
    a = ra.Array(ROWS).astype(dtype)
    kept = a[a[:, 0].gt(1)]
    assert kept.shape == (2, 2)
    assert kept[:, 0].to_list() == [2.0, 3.0]
    assert kept.dtype == dtype
    assert a[~a.isnan().any(axis=1)].to_list() == [[1.0, 10.0], [3.0, 30.0]]


def test_vector_bool_mask():
    a = ra.Array(ROWS)
    assert a[Vector([5, 0, 5]) > 1].shape == (2, 2)
    assert ra.Array([1, 2, 3])[Vector([5, 0, 5]) > 1].to_list() == [1.0, 3.0]
    with pytest.raises(ValueError):
        a[Vector([5, 0]) > 1]


def test_single_column_and_view():
    a = ra.Array([[1], [2], [3]])
    assert a[a[:, 0].gt(1)].to_list() == [[2.0], [3.0]]
    t = ra.Array([[1, 2, 3], [4, 5, 6]]).t()
    assert t[t[:, 0].gt(1)].to_list() == [[2.0, 5.0], [3.0, 6.0]]


def test_nothing_and_everything():
    a = ra.Array(ROWS)
    assert a[a[:, 0].gt(9)].shape == (0, 2)
    assert a[a[:, 0].gt(0)].shape == (3, 2)


def test_two_dimensional_mask_still_selects_values():
    a = ra.Array([[1, 2], [3, 4]])
    assert a[a.gt(2)].to_list() == [3.0, 4.0]


def test_large_matrix():
    a = ra.Array.arange(0, 60_000, 1).reshape([20_000, 3])
    kept = a[a[:, 0].ge(30_000)]
    assert kept.shape == (10_000, 3)
    assert kept[0].to_list() == [30_000.0, 30_001.0, 30_002.0]
    assert kept[9_999].to_list() == [59_997.0, 59_998.0, 59_999.0]


def test_any_all_axis():
    m = ra.Array([[1, 0, 0], [0, 0, 0], [1, 1, 1]]).gt(0)
    assert m.any(axis=1).tolist() == [True, False, True]
    assert m.all(axis=1).tolist() == [False, False, True]
    assert m.any(axis=0).tolist() == [True, True, True]
    assert m.all(axis=-2).tolist() == [False, False, False]
    assert m.any() is True and m.all() is False
    with pytest.raises(ValueError):
        ra.Array([1, 2]).gt(0).any(axis=1)
