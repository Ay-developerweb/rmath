"""Tensor reductions: gradients flow through them, over any axis, and results keep the input dtype."""
import numpy as np
import pytest

from rmath.array import Tensor

REFERENCE = {
    "sum": lambda a, axis, keep: np.sum(a, axis=axis, keepdims=keep),
    "mean": lambda a, axis, keep: np.mean(a, axis=axis, keepdims=keep),
    "std": lambda a, axis, keep: np.std(a, axis=axis, ddof=1, keepdims=keep),
    "var": lambda a, axis, keep: np.var(a, axis=axis, ddof=1, keepdims=keep),
    "max": lambda a, axis, keep: np.max(a, axis=axis, keepdims=keep),
    "min": lambda a, axis, keep: np.min(a, axis=axis, keepdims=keep),
}


def numeric_gradient(f, x, eps=1e-6):
    grad = np.zeros_like(x)
    flat = x.reshape(-1)
    for i in range(flat.size):
        keep = flat[i]
        flat[i] = keep + eps
        up = f(x)
        flat[i] = keep - eps
        down = f(x)
        flat[i] = keep
        grad.reshape(-1)[i] = (up - down) / (2 * eps)
    return grad


CASES = [
    ((3, 4), None), ((3, 4), 0), ((3, 4), 1), ((3, 4), -1),
    ((2, 3, 4), 0), ((2, 3, 4), 1), ((2, 3, 4), 2), ((2, 3, 4), None),
    ((5,), 0),
]


@pytest.mark.parametrize("name", list(REFERENCE))
@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("shape, axis", CASES)
def test_reduction_gradient_matches_finite_differences(name, keepdims, shape, axis):
    rng = np.random.default_rng(1)
    x = rng.normal(size=shape)
    t = Tensor(x.copy(), requires_grad=True)
    out = getattr(t, name)(axis=axis, keepdims=keepdims)
    out_np = np.asarray(out.to_numpy())
    expected = REFERENCE[name](x, axis, keepdims)
    np.testing.assert_allclose(out_np.reshape(-1), np.asarray(expected).reshape(-1), rtol=1e-9)

    weights = rng.normal(size=out_np.shape)
    (out * Tensor(weights)).sum().backward()

    def objective(a):
        return float(np.sum(np.asarray(REFERENCE[name](a, axis, keepdims)).reshape(-1) * weights.reshape(-1)))

    expected_grad = numeric_gradient(objective, x.copy())
    np.testing.assert_allclose(np.asarray(t.grad.to_numpy()), expected_grad, rtol=1e-5, atol=1e-7)


def test_axis_reductions_compose_into_a_loss():
    x = np.random.default_rng(2).normal(size=(4, 3))
    t = Tensor(x, requires_grad=True)
    loss = (t - t.mean(axis=0, keepdims=True)).pow(2).sum(axis=1).mean()
    loss.backward()
    centred = x - x.mean(axis=0, keepdims=True)
    # d/dx of mean_i sum_j (x_ij - mean_j)^2 is 2 * centred / rows, since the centring terms cancel.
    np.testing.assert_allclose(np.asarray(t.grad.to_numpy()), 2 * centred / 4, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name", list(REFERENCE))
@pytest.mark.parametrize("axis", [None, 0, 1])
def test_reductions_keep_float32(name, axis):
    t = Tensor(np.random.default_rng(3).normal(size=(4, 5)).astype(np.float32), requires_grad=True)
    out = getattr(t, name)(axis=axis)
    assert np.asarray(out.to_numpy()).dtype == np.float32
    out.sum().backward()
    assert np.asarray(t.grad.to_numpy()).dtype == np.float32


def test_float32_losses_stay_float32():
    pred = Tensor(np.random.default_rng(4).normal(size=(6, 3)).astype(np.float32), requires_grad=True)
    target = Tensor(np.random.default_rng(5).normal(size=(6, 3)).astype(np.float32))
    for loss in (pred.mse_loss(target), pred.mae_loss(target), pred.huber_loss(target)):
        assert np.asarray(loss.to_numpy()).dtype == np.float32
    pred.mse_loss(target).backward()
    assert np.asarray(pred.grad.to_numpy()).dtype == np.float32


def test_backward_on_a_tensor_without_grad_raises():
    t = Tensor([1.0, 2.0, 3.0])
    with pytest.raises(RuntimeError):
        t.sum().backward()


def test_ties_share_the_gradient_for_max():
    t = Tensor([1.0, 3.0, 3.0, 2.0], requires_grad=True)
    t.max().backward()
    np.testing.assert_allclose(np.asarray(t.grad.to_numpy()), [0.0, 0.5, 0.5, 0.0])


@pytest.mark.parametrize("exponent", [2, 3, 0.5, -1])
def test_pow_propagates_gradient(exponent):
    x = np.array([1.0, 2.0, 3.5])
    t = Tensor(x, requires_grad=True)
    (t ** exponent).sum().backward()
    np.testing.assert_allclose(np.asarray(t.grad.to_numpy()), exponent * x ** (exponent - 1), rtol=1e-9)


def test_rpow_propagates_gradient():
    x = np.array([0.5, 1.0, 2.0])
    t = Tensor(x, requires_grad=True)
    (2.0 ** t).sum().backward()
    np.testing.assert_allclose(np.asarray(t.grad.to_numpy()), np.log(2.0) * 2.0 ** x, rtol=1e-9)
