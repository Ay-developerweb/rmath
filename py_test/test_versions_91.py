import pytest

from rmath.array import Array, Tensor
from rmath.nn.optim import SGD


def leaf(values=(1.0, 2.0)):
    return Tensor(Array(list(values)), requires_grad=True)


@pytest.mark.parametrize("mutate", [
    lambda t: t.add_(Tensor(Array([1.0, 1.0]))),
    lambda t: t.sub_(Tensor(Array([1.0, 1.0]))),
    lambda t: t.mul_(Tensor(Array([2.0, 2.0]))),
    lambda t: t.div_(Tensor(Array([2.0, 2.0]))),
    lambda t: t.update_data(Array([5.0, 6.0])),
])
def test_backward_after_mutation_raises(mutate):
    t = leaf()
    loss = (t * t).sum()
    mutate(t)
    with pytest.raises(RuntimeError, match="modified in place"):
        loss.backward()
    assert t.grad is None


def test_backward_after_optimizer_step_raises():
    t = leaf()
    opt = SGD([t], lr=0.1)
    first = (t * t).sum()
    second = (t * t).sum()
    first.backward()
    opt.step()
    with pytest.raises(RuntimeError, match="modified in place"):
        second.backward()


def test_mutation_before_the_graph_is_fine():
    t = leaf()
    t.add_(Tensor(Array([1.0, 1.0])))
    (t * t).sum().backward()
    assert t.grad.to_list() == [4.0, 6.0]


def test_training_loop_still_works():
    t = leaf()
    opt = SGD([t], lr=0.1)
    for _ in range(3):
        opt.zero_grad()
        (t * t).sum().backward()
        opt.step()
    assert t.data.to_list() == pytest.approx([0.512, 1.024])
