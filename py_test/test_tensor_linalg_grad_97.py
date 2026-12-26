import numpy as np
import pytest
from rmath import no_grad
from rmath.array import Array, Tensor

A = np.array([[4.0, 1.0, 0.5], [2.0, 5.0, 1.0], [0.0, 1.0, 3.0]])
B = np.array([[1.0, 2.0], [0.0, 1.0], [3.0, -1.0]])
W = np.array([[1.0, -2.0, 0.5], [0.3, 1.0, 2.0], [-1.0, 0.7, 1.5]])


def numeric_grad(f, x, eps=1e-6):
    grad = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        step = np.zeros_like(x)
        step[i] = eps
        grad[i] = (f(x + step) - f(x - step)) / (2 * eps)
    return grad


def tensor(x, grad=True):
    return Tensor(Array(x), requires_grad=grad)


@pytest.mark.parametrize("name,ref", [
    ("trace", np.trace),
    ("det", np.linalg.det),
    ("norm", np.linalg.norm),
    ("norm_frobenius", np.linalg.norm),
])
def test_scalar_ops_value_and_grad(name, ref):
    a = tensor(A)
    out = getattr(a, name)()
    assert isinstance(out, Tensor)
    assert out.item() == pytest.approx(ref(A))
    out.backward()
    np.testing.assert_allclose(a.grad.to_numpy(), numeric_grad(ref, A), rtol=1e-5, atol=1e-7)


def test_slogdet_grad():
    a = tensor(A)
    sign, logdet = a.slogdet()
    assert sign == 1.0
    logdet.backward()
    np.testing.assert_allclose(a.grad.to_numpy(), np.linalg.inv(A).T, rtol=1e-10)


def test_inv_grad():
    a = tensor(A)
    (a.inv() * Array(W)).sum().backward()
    expected = numeric_grad(lambda x: (np.linalg.inv(x) * W).sum(), A)
    np.testing.assert_allclose(a.grad.to_numpy(), expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("rhs", [B, B[:, 0].copy()])
def test_solve_grad_for_both_inputs(rhs):
    weights = W[:, :2] if rhs.ndim == 2 else W[0]
    a, b = tensor(A), tensor(rhs)
    x = a.solve(b)
    np.testing.assert_allclose(x.to_numpy(), np.linalg.solve(A, rhs))
    (x * Array(weights)).sum().backward()

    loss = lambda m, v: (np.linalg.solve(m, v) * weights).sum()
    np.testing.assert_allclose(
        a.grad.to_numpy(), numeric_grad(lambda m: loss(m, rhs), A), rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(
        b.grad.to_numpy(), numeric_grad(lambda v: loss(A, v), rhs), rtol=1e-5, atol=1e-7)


def test_solve_tracks_b_alone():
    b = tensor(B)
    tensor(A, grad=False).solve(b).sum().backward()
    expected = numeric_grad(lambda v: np.linalg.solve(A, v).sum(), B)
    np.testing.assert_allclose(b.grad.to_numpy(), expected, rtol=1e-5, atol=1e-7)


def test_gradient_reaches_upstream_tensor():
    a = tensor(A)
    (a * 2.0).trace().backward()
    np.testing.assert_allclose(a.grad.to_numpy(), 2.0 * np.eye(3))


def test_singular_det_gradient_is_nan():
    a = tensor(np.array([[1.0, 2.0], [2.0, 4.0]]))
    out = a.det()
    out.backward()
    assert np.isnan(a.grad.to_numpy()).all()


@pytest.mark.parametrize("scale", [1.0, 1e-26])
def test_cholesky_value_and_grad(scale):
    spd = (A @ A.T) * scale
    weights = W * np.sqrt(1.0 / scale)

    def loss(x):
        return (np.linalg.cholesky((x + x.T) / 2) * weights).sum()

    a = tensor(spd)
    out = a.cholesky()
    np.testing.assert_allclose(out.to_numpy(), np.linalg.cholesky(spd), rtol=1e-10)
    (out * Array(weights)).sum().backward()
    expected = numeric_grad(loss, spd, eps=1e-6 * scale)
    np.testing.assert_allclose(a.grad.to_numpy(), expected, rtol=1e-5)


def test_plain_results_without_tracking():
    assert isinstance(tensor(A, grad=False).det(), float)
    assert isinstance(tensor(A, grad=False).inv(), Array)
    with no_grad():
        assert isinstance(tensor(A).trace(), float)
        assert isinstance(tensor(A).solve(Array(B)), Array)
