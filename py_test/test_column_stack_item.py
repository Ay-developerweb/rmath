"""column_stack, Array.item, and any-shape zeros and ones."""
import pytest

import rmath.array as ra
from rmath.vector import Vector


def test_column_stack_promotes_1d():
    out = ra.column_stack([ra.ones(2), ra.Array([[1, 2], [3, 4]]), Vector([5, 6])])
    assert out.to_list() == [[1.0, 1.0, 2.0, 5.0], [1.0, 3.0, 4.0, 6.0]]


def test_column_stack_views_and_dtype():
    a = ra.Array([[1, 2], [3, 4]]).astype("float32")
    out = ra.column_stack([a[:, 1], a.t()])
    assert out.dtype == "float32"
    assert out.to_list() == [[2.0, 1.0, 3.0], [4.0, 2.0, 4.0]]
    assert ra.column_stack([a, ra.ones(2)]).dtype == "float64"


def test_column_stack_rejects_bad_input():
    for bad in ([], [ra.ones(2), ra.ones(3)], [ra.ones(2, 2, 2)]):
        with pytest.raises(ValueError):
            ra.column_stack(bad)
    with pytest.raises(TypeError):
        ra.column_stack([[1, 2]])


def test_item():
    value = ra.Array([[7]]).item()
    assert value == 7.0 and type(value) is float
    assert ra.Array([1, 2])[1:].astype("float32").item() == 2.0
    for bad in (ra.ones(5), ra.zeros(0)):
        with pytest.raises(ValueError):
            bad.item()


def test_shapes():
    assert ra.zeros(3).shape == (3,)
    assert ra.ones(2, 3).shape == (2, 3)
    assert ra.ones(2, 2, 2).shape == (2, 2, 2)
    with pytest.raises(TypeError):
        ra.ones()
