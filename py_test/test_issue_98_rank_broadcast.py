import numpy as np
import pytest
from rmath.array import Array, Tensor


@pytest.mark.parametrize("left,right", [
    ([1., 2., 3.], [[1., 1., 1.]]),
    ([[1., 1., 1.]], [1., 2., 3.]),
    ([[1., 2., 3.], [4., 5., 6.]], [10., 20., 30.]),
])
def test_rank_mismatch_array_broadcast_matches_numpy(left, right):
    actual = Array(left) + Array(right)
    expected = np.asarray(left) + np.asarray(right)
    np.testing.assert_allclose(actual.to_numpy(), expected)
    assert tuple(actual.shape) == expected.shape


def test_rank_mismatch_tensor_forward_and_backward():
    a = Tensor(Array([1., 2., 3.]), requires_grad=True)
    b = Tensor(Array([[1., 1., 1.]]), requires_grad=True)
    loss = (a + b).sum()
    np.testing.assert_allclose(loss.item(), 9.)
    loss.backward()
    np.testing.assert_allclose(a.grad.to_numpy(), [1., 1., 1.])
    np.testing.assert_allclose(b.grad.to_numpy(), [[1., 1., 1.]])

def test_issue_98_exact_reported_reproduction():
    a = Array([1., 2., 3.])
    b = Array([[1., 1., 1.]])
    np.testing.assert_allclose((a + b).to_numpy(), [[2., 3., 4.]])
    ta = Tensor(a, requires_grad=True)
    tb = Tensor(b, requires_grad=True)
    np.testing.assert_allclose((ta + tb).data.to_numpy(), [[2., 3., 4.]])
