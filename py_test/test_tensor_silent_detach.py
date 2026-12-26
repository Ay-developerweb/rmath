import numpy as np
import pytest
import rmath as rm
from rmath.array import Array, Tensor


def tracked():
    return Tensor(Array([[4.0, 1.0], [2.0, 3.0]]), requires_grad=True)


@pytest.mark.parametrize("name", ["cumsum", "prod", "log1p", "copy", "squeeze", "sum_all", "mean_axis0"])
def test_array_only_methods_refuse_to_drop_gradients(name):
    with pytest.raises(NotImplementedError, match="detach"):
        getattr(tracked(), name)


def test_array_only_methods_work_without_tracking():
    t = tracked()
    assert t.detach().prod() == 24.0
    with rm.no_grad():
        assert t.prod() == 24.0
    assert t.to_numpy().shape == (2, 2)


@pytest.mark.parametrize("name", ["inv", "det", "cholesky"])
def test_linalg_functions_refuse_to_drop_gradients(name):
    with pytest.raises(NotImplementedError, match="detach"):
        getattr(rm.array.linalg, name)(tracked())


def test_linalg_solve_refuses_a_tracked_right_hand_side():
    with pytest.raises(NotImplementedError, match="detach"):
        rm.array.linalg.solve(Array(np.eye(2)), tracked())


@pytest.mark.parametrize("scale", [1e-13, 1e-20, 1e-100])
def test_tiny_well_conditioned_matrix_is_not_singular(scale):
    a = np.array([[4.0, 1.0], [2.0, 3.0]]) * scale
    b = np.array([1.0, 2.0]) * scale
    np.testing.assert_allclose(Array(a).inv().to_numpy(), np.linalg.inv(a), rtol=1e-10)
    np.testing.assert_allclose(Array(a).solve(Array(b)).to_numpy(), np.linalg.solve(a, b), rtol=1e-10)


@pytest.mark.parametrize("scale", [1.0, 1e-20])
def test_singular_matrix_still_raises(scale):
    with pytest.raises(ValueError, match="ingular"):
        Array(np.array([[1.0, 2.0], [2.0, 4.0]]) * scale).inv()


def test_zero_matrix_still_raises():
    with pytest.raises(ValueError, match="ingular"):
        Array(np.zeros((2, 2))).inv()
