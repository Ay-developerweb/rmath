import numpy as np
import pytest
from rmath.array import Array, Tensor

RNG = np.random.default_rng(0)


def tensor(x):
    return Tensor(Array(np.ascontiguousarray(x)), requires_grad=True)


def check(f, *xs, h=1e-6):
    """Compare autograd gradients of a weighted sum against central differences."""
    inputs = [tensor(x) for x in xs]
    out = f(*inputs)
    w = RNG.standard_normal(out.data.to_numpy().shape)
    (out * Tensor(Array(np.ascontiguousarray(w)))).sum().backward()

    def value(values):
        return float((f(*[tensor(v) for v in values]).data.to_numpy() * w).sum())

    for k, x in enumerate(xs):
        numeric = np.zeros(x.shape)
        for i in np.ndindex(x.shape):
            plus = [v.copy() for v in xs]
            minus = [v.copy() for v in xs]
            plus[k][i] += h
            minus[k][i] -= h
            numeric[i] = (value(plus) - value(minus)) / (2 * h)
        assert inputs[k].grad is not None
        np.testing.assert_allclose(inputs[k].grad.to_numpy(), numeric, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("name", ["softmax", "log_softmax"])
def test_axis0_softmax_has_gradients(name):
    check(lambda a: getattr(a, name)(0), RNG.standard_normal((3, 4)))


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("name", ["mse_loss", "mae_loss", "huber_loss",
                                  "binary_cross_entropy", "binary_cross_entropy_with_logits",
                                  "kl_div"])
def test_loss_target_gradients(name, reduction):
    pred = RNG.uniform(0.1, 0.9, (3, 4))
    target = RNG.uniform(0.1, 0.9, (3, 4))
    check(lambda a, b: getattr(a, name)(b, reduction=reduction), pred, target)


def test_broadcast_loss_target_gradient():
    check(lambda a, b: a.mse_loss(b), RNG.standard_normal((3, 4)), RNG.standard_normal(4))


def test_soft_cross_entropy_target_gradient():
    target = RNG.random((3, 4))
    target /= target.sum(1, keepdims=True)
    check(lambda a, b: a.cross_entropy_loss(b), RNG.standard_normal((3, 4)), target)


@pytest.mark.parametrize("exponent_shape", [(3, 4), (4,), (1,)])
def test_tensor_exponent_gradients(exponent_shape):
    check(lambda a, b: a ** b, RNG.uniform(0.5, 1.5, (3, 4)), RNG.uniform(0.5, 1.5, exponent_shape))


def test_array_exponent_and_base_keep_gradients():
    other = Array(np.ascontiguousarray(RNG.uniform(0.5, 1.5, (3, 4))))
    check(lambda a: a ** other, RNG.uniform(0.5, 1.5, (3, 4)))
    check(lambda a: other ** a, RNG.uniform(0.5, 1.5, (3, 4)))
