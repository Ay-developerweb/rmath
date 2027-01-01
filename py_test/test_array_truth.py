"""bool(Array) is only defined for one element."""
import pytest

from rmath import array as ra


def test_one_element():
    assert bool(ra.Array([2.0])) is True
    assert bool(ra.Array([0.0])) is False
    assert bool(ra.Array([[0.0]])) is False
    assert bool(ra.Array([float("nan")])) is True
    assert bool(ra.Array([[1.0, 0.0]])[:, 1:]) is False


@pytest.mark.parametrize("data", [[], [1.0, 1.0], [0.0, 0.0], [[1.0], [2.0]]])
def test_other_sizes_raise(data):
    with pytest.raises(ValueError, match="ambiguous"):
        bool(ra.Array(data))
