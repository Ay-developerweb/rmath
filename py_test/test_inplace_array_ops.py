"""In-place operators (+=, -=, *=, /=) with an Array on the right-hand side."""
import numpy as np
import pytest

from rmath.array import Array

OPS = {
    "+=": lambda a, b: a + b,
    "-=": lambda a, b: a - b,
    "*=": lambda a, b: a * b,
    "/=": lambda a, b: a / b,
}


def _apply(sym, left, right):
    if sym == "+=":
        left += right
    elif sym == "-=":
        left -= right
    elif sym == "*=":
        left *= right
    else:
        left /= right
    return left


@pytest.mark.parametrize("sym", list(OPS))
@pytest.mark.parametrize(
    "ls, rs",
    [
        ((4, 5), (4, 5)),   # same shape
        ((4, 5), (5,)),     # row broadcast from 1-D
        ((4, 5), (1, 5)),   # row broadcast
        ((4, 5), (4, 1)),   # column broadcast
        ((2, 3, 4), (3, 4)),
        ((2, 3, 4), (2, 1, 4)),
        ((7,), (7,)),
    ],
)
def test_inplace_array_matches_numpy(sym, ls, rs):
    rng = np.random.default_rng(0)
    left = rng.uniform(1.0, 2.0, size=ls)
    right = rng.uniform(1.0, 2.0, size=rs)
    a = Array(left.copy())
    _apply(sym, a, Array(right))
    expected = OPS[sym](left, right)
    np.testing.assert_allclose(a.to_numpy(), expected, rtol=1e-12)


def test_inplace_keeps_the_same_object():
    a = Array(np.ones((3, 3)))
    alias = a
    a += Array(np.full((3, 3), 2.0))
    assert alias is a
    np.testing.assert_array_equal(alias.to_numpy(), np.full((3, 3), 3.0))


def test_inplace_with_itself():
    a = Array(np.arange(6, dtype=float).reshape(2, 3))
    a += a
    np.testing.assert_array_equal(a.to_numpy(), np.arange(6, dtype=float).reshape(2, 3) * 2)
    b = Array(np.arange(6, dtype=float).reshape(2, 3))
    b *= b
    np.testing.assert_array_equal(b.to_numpy(), np.arange(6, dtype=float).reshape(2, 3) ** 2)


def test_float32_left_operand_stays_float32():
    a = Array(np.ones((3, 4), dtype=np.float32))
    a += Array(np.full((3, 4), 0.5))  # float64 right-hand side
    out = a.to_numpy()
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, 1.5)


def test_float64_left_operand_with_float32_right():
    a = Array(np.ones((3, 4)))
    a += Array(np.full((3, 4), 0.5, dtype=np.float32))
    out = a.to_numpy()
    assert out.dtype == np.float64
    np.testing.assert_allclose(out, 1.5)


def test_left_operand_cannot_be_broadcast_up():
    a = Array(np.ones((3,)))
    with pytest.raises(ValueError):
        a += Array(np.ones((2, 3)))
    # the failed operation leaves the array untouched
    np.testing.assert_array_equal(a.to_numpy(), np.ones(3))


def test_incompatible_shapes_raise():
    a = Array(np.ones((3, 4)))
    with pytest.raises(ValueError):
        a += Array(np.ones((3, 5)))


def test_division_by_array_with_zero_gives_inf_like_numpy():
    a = Array(np.array([1.0, -1.0, 0.0]))
    a /= Array(np.array([0.0, 0.0, 0.0]))
    out = a.to_numpy()
    assert out[0] == np.inf and out[1] == -np.inf and np.isnan(out[2])


def test_scalar_and_zero_division_still_work():
    a = Array(np.full((2, 2), 4.0))
    a += 1.0
    a *= 2.0
    a -= 2.0
    a /= 4.0
    np.testing.assert_allclose(a.to_numpy(), 2.0)
    with pytest.raises(ZeroDivisionError):
        a /= 0.0


def test_works_on_a_transposed_view():
    base = np.arange(12, dtype=float).reshape(3, 4)
    a = Array(base).transpose()          # (4, 3) strided view
    a += Array(np.ones((4, 3)))
    np.testing.assert_array_equal(a.to_numpy(), base.T + 1)
