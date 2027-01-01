"""A 2-D boolean mask indexes by row and column, as NumPy does."""
import numpy as np
import pytest

import rmath.array as ra

X = np.arange(12).reshape(4, 3) % 5 > 1
KEYS = [0, -1, slice(1, None), slice(None, None, -2), slice(2, 2), (1, 2),
        (slice(None), 0), (2, slice(None)), (slice(1, 3), slice(0, 2))]


def mask():
    return ra.Array(X.astype(float)).gt(0)


@pytest.mark.parametrize("key", KEYS, ids=repr)
def test_matches_numpy(key):
    got = mask()[key]
    want = X[key]
    if want.ndim == 0:
        assert got is bool(want)
    else:
        assert tuple(got.shape) == want.shape
        assert got.to_numpy().reshape(want.shape).tolist() == want.tolist()


def test_set_a_row():
    m = mask()
    m[1] = True
    want = X.copy()
    want[1] = True
    assert m.to_numpy().tolist() == want.tolist()


def test_bad_index():
    for key in (4, (0, 3), (0, 0, 0)):
        with pytest.raises(IndexError):
            mask()[key]
