"""Integer and slice keys give views with NumPy's values and shapes."""
import numpy as np
import pytest

import rmath.array as ra

KEYS = [
    (slice(None), 0), (slice(None), -1), (1, slice(None)), (slice(1, None), slice(0, 2)),
    (slice(0, None, 2), 1), (slice(None, None, 2), slice(None, None, 3)),
    (slice(None, None, -1), 0), (slice(2, 2), 0), (slice(None), slice(None)),
    2, slice(1, 4), slice(None, None, 2),
]


@pytest.mark.parametrize("key", KEYS, ids=repr)
def test_matches_numpy(key):
    x = np.arange(30.0).reshape(6, 5)
    got = ra.Array(x)[key]
    assert got.shape == x[key].shape
    assert got.to_numpy().reshape(got.shape).tolist() == x[key].tolist()


def test_three_dimensions():
    x = np.arange(60.0).reshape(3, 4, 5)
    a = ra.Array(x)
    for key in [(1,), (slice(None), 2), (2, slice(None), 4), (slice(1, None), 0, slice(0, 5, 2))]:
        assert a[key].shape == x[key].shape
        assert a[key].to_numpy().tolist() == x[key].tolist()


def test_bad_index_still_raises():
    a = ra.Array([[1, 2], [3, 4]])
    for key in [(slice(None), 2), (2, slice(None))]:
        with pytest.raises(IndexError):
            a[key]
