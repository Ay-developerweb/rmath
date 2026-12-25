import numpy as np
import pytest

from rmath.array import Array, Tensor

X = [0.5, 1.5, 2.5]


@pytest.mark.parametrize("op, grad", [
    (lambda t: t.neg(), lambda x: -np.ones_like(x)),
    (lambda t: t.rsqrt(), lambda x: -0.5 * x ** -1.5),
    (lambda t: t.sign(), np.zeros_like),
    (lambda t: t.fmod(1.0), np.ones_like),
    (lambda t: t.remainder(1.0), np.ones_like),
    (lambda t: t.clamp_min(1.0), lambda x: (x > 1.0).astype(float)),
    (lambda t: t.clamp_max(1.0), lambda x: (x < 1.0).astype(float)),
    (lambda t: t.reciprocal(), lambda x: -x ** -2),
    (lambda t: t.absolute(), np.sign),
    (lambda t: t.log2(), lambda x: 1 / (x * np.log(2))),
    (lambda t: t.clone_tensor(), np.ones_like),
    (lambda t: t.astype("float64"), np.ones_like),
    (lambda t: t.astype("float32"), np.ones_like),
])
def test_op_stays_in_graph(op, grad):
    t = Tensor(Array(X), requires_grad=True)
    out = op(t)
    assert out.requires_grad
    out.sum().backward()
    np.testing.assert_allclose(t.grad.to_numpy(), grad(np.array(X)), rtol=1e-6)


def test_full_transpose_of_3d_stays_in_graph():
    x = np.arange(24, dtype=float).reshape(2, 3, 4)
    w = np.arange(24, dtype=float).reshape(4, 3, 2)
    t = Tensor(Array(x.tolist()), requires_grad=True)
    (t.T * Tensor(Array(w.tolist()))).sum().backward()
    np.testing.assert_array_equal(t.grad.to_numpy(), w.T)
