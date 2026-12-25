import pytest

import rmath as rm
from rmath.array import Array, Tensor


def leaf():
    return Tensor(Array([1.0, 2.0]), requires_grad=True)


@pytest.mark.parametrize("op", [
    lambda t: t * 2, lambda t: t + t, lambda t: -t, lambda t: t ** 2,
    lambda t: t.sum(), lambda t: t.exp(), lambda t: t.clone_tensor(),
])
def test_results_inside_no_grad_do_not_require_grad(op):
    t = leaf()
    with rm.no_grad():
        out = op(t)
        assert not out.requires_grad
        with pytest.raises(RuntimeError):
            out.sum().backward()
    assert t.grad is None
    assert op(t).requires_grad


def test_leaf_keeps_requires_grad_and_outer_graph_still_works():
    t = leaf()
    loss = (t * t).sum()
    with rm.no_grad():
        assert leaf().requires_grad
        loss.backward()
    assert t.grad.to_list() == [2.0, 4.0]
