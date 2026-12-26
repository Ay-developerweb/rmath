import numpy as np
import pytest
from rmath.array import Array


@pytest.mark.parametrize("method,op", [
    ("gt", np.greater), ("lt", np.less), ("ge", np.greater_equal),
    ("le", np.less_equal), ("eq_scalar", np.equal), ("ne_scalar", np.not_equal),
])
def test_comparison_methods_accept_arrays_and_scalars(method, op):
    lhs = np.array([[1., 2.], [3., 4.]])
    rhs = np.array([[2., 2.], [2., 2.]])
    a, b = Array(lhs), Array(rhs)
    np.testing.assert_array_equal(getattr(a, method)(b).to_numpy(), op(lhs, rhs))
    np.testing.assert_array_equal(getattr(a, method)(2.).to_numpy(), op(lhs, 2.))


def test_where_bool_accepts_array_and_scalar():
    a = Array([[1., 2.], [3., 4.]])
    b = Array([[8., 8.], [8., 8.]])
    mask = a.gt(2.)
    np.testing.assert_array_equal(a.where_bool(mask, b).to_numpy(), [[8., 8.], [3., 4.]])
    np.testing.assert_array_equal(a.where_bool(mask, 0.).to_numpy(), [[0., 0.], [3., 4.]])


def test_where_bool_rejects_mismatched_shape():
    a = Array([[1., 2.], [3., 4.]])
    with pytest.raises(ValueError, match="same shape"):
        a.where_bool(a.gt(2.), Array([0., 0., 0., 0.]))
