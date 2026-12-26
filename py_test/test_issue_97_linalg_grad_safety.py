import pytest
from rmath.array import Array, Tensor


@pytest.mark.parametrize("method,args", [
    ("trace", ()), ("norm", ()), ("norm_frobenius", ()),
    ("inv", ()), ("cholesky", ()), ("qr", ()), ("svd", ()),
    ("slogdet", ()), ("eigh", ()),
])
def test_linalg_rejects_silent_autograd_detachment(method, args):
    matrix = Tensor(Array([[4., 1.], [1., 3.]]), requires_grad=True)
    with pytest.raises(NotImplementedError, match="does not support autograd"):
        getattr(matrix, method)(*args)


def test_solve_rejects_silent_autograd_detachment():
    matrix = Tensor(Array([[4., 1.], [1., 3.]]), requires_grad=True)
    with pytest.raises(NotImplementedError, match="does not support autograd"):
        matrix.solve(Array([[1.], [2.]]))


def test_linalg_still_works_without_grad_tracking():
    matrix = Tensor(Array([[4., 1.], [1., 3.]]), requires_grad=False)
    assert matrix.trace() == pytest.approx(7.)
    assert matrix.norm() > 0.
    assert matrix.inv().shape == (2, 2)
