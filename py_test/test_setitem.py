import numpy as np
import pytest

from rmath.array import Array

CASES = [
    ((5,), 0, 99.0),
    ((5,), -1, 99.0),
    ((5,), slice(1, 4), 0.0),
    ((5,), slice(None, None, -1), [1.0, 2.0, 3.0, 4.0, 5.0]),
    ((5,), slice(9, None), 7.0),
    ((3, 4), 1, 0.0),
    ((3, 4), 0, [1.0, 2.0, 3.0, 4.0]),
    ((3, 4), slice(1, None), [1.0, 2.0, 3.0, 4.0]),
    ((3, 4), (slice(None), -1), [1.0, 2.0, 3.0]),
    ((3, 4), (2, 3), 5.0),
    ((2, 3, 4), (1, slice(None, None, 2)), 5.0),
]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("shape,key,value", CASES)
def test_assignment_matches_numpy(shape, key, value, dtype):
    expected = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
    array = Array.from_numpy(expected.copy())
    array[key] = value
    expected[key] = value
    np.testing.assert_array_equal(array.to_numpy(), expected)


@pytest.mark.parametrize("key", [5, -6, (0, 4), (3, 0)])
def test_assignment_out_of_range(key):
    array = Array([0.0] * 5) if isinstance(key, int) else Array([[0.0] * 4] * 3)
    with pytest.raises(IndexError):
        array[key] = 1.0


def test_assignment_does_not_change_a_copy():
    a = Array([1.0, 2.0, 3.0])
    b = a[0:2]
    b[0] = 99.0
    assert a.to_list() == [1.0, 2.0, 3.0]
