"""len(), iteration, shape and NumPy export of ArrayBool follow Array."""
import pytest

from rmath import array as ra

ROWS = [[False, False], [True, True], [True, True]]


def mask():
    return ra.Array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]) > 2


def test_len_and_shape_match_array():
    a = ra.Array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    m = mask()
    assert len(m) == len(a) == 3
    assert m.shape == a.shape == (3, 2)
    assert (m.ndim, m.size) == (a.ndim, a.size) == (2, 6)


def test_iteration_yields_rows():
    m = mask()
    assert [row.tolist() for row in m] == ROWS
    assert [m[i].tolist() for i in range(len(m))] == ROWS


def test_rows_wider_than_a_word():
    a = ra.Array([[float(i * 100 + j) for j in range(100)] for i in range(3)])
    rows = list(a > 150)
    assert [r.shape for r in rows] == [(100,)] * 3
    assert [r.size - sum(r.tolist()) for r in rows] == [100, 51, 0]


def test_one_dimensional_mask_is_unchanged():
    m = ra.Array([1.0, 0.0, 1.0]) > 0
    assert len(m) == 3
    assert m.shape == (3,)
    assert list(m) == [True, False, True]


def test_empty_and_ambiguous():
    m = mask()
    assert len(m[3:]) == 0
    assert list(m[3:]) == []
    with pytest.raises(ValueError):
        bool(m)


def test_numpy_export():
    np = pytest.importorskip("numpy")
    got = np.asarray(mask())
    assert got.dtype == bool
    assert got.tolist() == ROWS
    assert np.asarray(mask(), dtype=np.float64).tolist() == [[0, 0], [1, 1], [1, 1]]
