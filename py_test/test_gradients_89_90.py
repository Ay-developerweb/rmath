import numpy as np
import pytest

from rmath.array import Array, Tensor


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("n", [3, 20000])
def test_one_element_broadcasts_over_1d(n, dtype):
    values = np.arange(1, n + 1, dtype=dtype)
    many = Array(values.tolist()).astype(dtype)
    one = Array([2.0]).astype(dtype)
    np.testing.assert_array_equal((one * many).to_numpy(), 2 * values)
    np.testing.assert_array_equal((many * one).to_numpy(), values * 2)
    np.testing.assert_array_equal((one - many).to_numpy(), 2 - values)


def finite_difference(loss, x, eps=1e-6):
    grad = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        up, down = x.copy(), x.copy()
        up[index] += eps
        down[index] -= eps
        grad[index] = (loss(up) - loss(down)) / (2 * eps)
    return grad


def check_gradient(build, x):
    def value(data):
        return float(build(Tensor(Array(data.tolist()))).data.to_numpy().ravel()[0])

    leaf = Tensor(Array(x.tolist()), requires_grad=True)
    build(leaf).backward()
    np.testing.assert_allclose(leaf.grad.to_numpy(), finite_difference(value, x), atol=1e-6)


LOSSES = ["mse_loss", "mae_loss", "huber_loss", "binary_cross_entropy_with_logits"]


@pytest.mark.parametrize("shape", [(3,), (3, 1), (2, 3)])
@pytest.mark.parametrize("loss", LOSSES)
def test_loss_gradients(loss, shape):
    size = int(np.prod(shape))
    x = np.linspace(-1.3, 2.1, size).reshape(shape)
    target = np.linspace(0.9, 0.1, size).reshape(shape)
    check_gradient(lambda t: getattr(t, loss)(Array(target.tolist())), x)


@pytest.mark.parametrize("shape", [(3,), (2, 4), (2, 3, 4)])
@pytest.mark.parametrize("op", ["softmax", "log_softmax"])
def test_softmax_gradients(op, shape):
    rng = np.random.default_rng(90)
    x = rng.standard_normal(shape)
    # Unequal weights: with plain sum() the softmax gradient is zero everywhere.
    weights = Array(rng.standard_normal(shape).tolist())
    check_gradient(lambda t: (getattr(t, op)() * Tensor(weights)).sum(), x)


@pytest.mark.parametrize("shape", [(50_000,), (2, 40_000), (20_000, 3)])
@pytest.mark.parametrize("op", ["softmax", "log_softmax"])
def test_large_softmax_gradients(op, shape):
    rng = np.random.default_rng(0)
    x, w = rng.standard_normal(shape), rng.standard_normal(shape)
    t = Tensor(Array(x.tolist()), requires_grad=True)
    (getattr(t, op)() * Tensor(Array(w.tolist()))).sum().backward()
    p = np.exp(x - x.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    if op == "softmax":
        expected = p * (w - (w * p).sum(-1, keepdims=True))
    else:
        expected = w - p * w.sum(-1, keepdims=True)
    np.testing.assert_allclose(t.grad.to_numpy(), expected, rtol=1e-6, atol=1e-9)
