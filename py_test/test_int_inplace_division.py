"""In-place division on integer vectors floors, like `//` (issue #153)."""
import pytest

from rmath.vector import VectorInt, VectorInt32

A = [-7, -3, -1, 0, 1, 3, 7]
B = [2, -2, 3, -3, 2, -2, 3]
CLASSES = [VectorInt, VectorInt32]


def itruediv(v, x):
    v /= x
    return v


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("divide", [lambda v, x: v.div_(x), itruediv])
def test_scalar_and_vector_divisors_floor(cls, divide):
    for d in (2, -2, 3):
        assert divide(cls(A), d).to_list() == [a // d for a in A]
    assert divide(cls(A), cls(B)).to_list() == [a // b for a, b in zip(A, B)]


@pytest.mark.parametrize("cls", CLASSES)
def test_div_scalar_floors(cls):
    assert cls(A).div_scalar_(2).to_list() == [a // 2 for a in A]


@pytest.mark.parametrize("cls", CLASSES)
def test_fractional_divisor_is_rejected(cls):
    with pytest.raises(TypeError):
        itruediv(cls(A), 2.5)
    assert itruediv(cls(A), 2.0).to_list() == [a // 2 for a in A]


def test_empty_constructors():
    from rmath.vector import Vector, VectorBool

    for cls in (Vector, VectorBool, VectorInt, VectorInt32):
        assert cls().to_list() == []
