import pytest

from rmath.array import Array
from rmath.vector import Vector


def test_eigh_rejects_a_non_symmetric_matrix():
    with pytest.raises(ValueError):
        Array([[2.0, 4.0], [2.0, -2.0]]).eigh()


def test_eigh_accepts_rounding_noise():
    values, _ = Array([[2.0, 1.0], [1.0 + 1e-12, 2.0]]).eigh()
    assert values.to_list() == pytest.approx([1.0, 3.0])


def test_argmax_argmin_are_ints():
    a = Array([3.0, 9.0, 1.0])
    assert type(a.argmax()) is int and a.argmax() == 1
    assert type(a.argmin()) is int and a.argmin() == 2


def test_vector_matmul():
    assert Vector([1.0, 2.0]) @ Vector([3.0, 4.0]) == 11.0
    with pytest.raises(TypeError):
        Vector([1.0]) @ 2.0
