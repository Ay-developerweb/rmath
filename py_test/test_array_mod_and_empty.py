import numpy as np
import pytest
from rmath.array import Array, Tensor

X = np.array([[7.0, -7.0, 0.3], [1.0, -1.0, 0.0]])
DIVISORS = [2.0, -2.0, 0.1, np.inf, -np.inf]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("d", DIVISORS)
def test_mod_and_floordiv_match_numpy_for_scalars(d, dtype):
    x = X.astype(dtype)
    np.testing.assert_array_equal((Array(x) % d).to_numpy(), np.mod(x, dtype(d)))
    np.testing.assert_array_equal((Array(x) // d).to_numpy(), np.floor_divide(x, dtype(d)))


def test_mod_and_floordiv_broadcast_and_reflect():
    x = np.array([[7.0, -7.0, 0.3], [1.0, -1.0, 5.0]])
    row = np.array([2.0, -3.0, 0.25])
    np.testing.assert_array_equal((Array(x) % Array(row)).to_numpy(), x % row)
    np.testing.assert_array_equal((Array(x) // Array(row)).to_numpy(), x // row)
    np.testing.assert_array_equal((10.0 % Array(x)).to_numpy(), 10.0 % x)
    np.testing.assert_array_equal((10.0 // Array(x)).to_numpy(), 10.0 // x)


@pytest.mark.parametrize("op", [lambda a: a % 0.0, lambda a: a // 0.0])
def test_zero_scalar_divisor_raises(op):
    with pytest.raises(ZeroDivisionError):
        op(Array([1.0]))


@pytest.mark.parametrize("name", ["min", "max", "ptp", "argmin", "argmax",
                                  "min_no_axis", "max_no_axis", "argmin_no_axis", "argmax_no_axis"])
def test_reductions_of_an_empty_array_raise(name):
    with pytest.raises(ValueError, match="empty"):
        getattr(Array(np.zeros((0, 3))), name)()


@pytest.mark.parametrize("name", ["min", "max", "argmin", "argmax"])
def test_tensor_reductions_of_an_empty_array_raise(name):
    with pytest.raises(ValueError, match="empty"):
        getattr(Tensor(Array(np.zeros((0, 3)))), name)()
