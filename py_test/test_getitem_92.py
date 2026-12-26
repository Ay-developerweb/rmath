import numpy as np
import pytest

from rmath.array import Array, Tensor

M = np.arange(12, dtype=float).reshape(3, 4)


@pytest.mark.parametrize("key", [0, -1, slice(0, 2), (1, 2), (slice(None), 1), [0, 2, 0], ...])
def test_matrix_indexing_stays_in_graph(key):
    t = Tensor(Array(M.tolist()), requires_grad=True)
    out = t[key]
    assert isinstance(out, Tensor) and out.requires_grad
    np.testing.assert_array_equal(out.data.to_numpy().ravel(), np.ravel(M[key]))
    out.sum().backward()
    expected = np.zeros_like(M)
    np.add.at(expected, key, 1.0)
    np.testing.assert_array_equal(t.grad.to_numpy(), expected)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_element_of_vector(dtype):
    t = Tensor(Array([0.0, 2.5, 3.0]).astype(dtype), requires_grad=True)
    x = t[1]
    assert x.dtype == dtype
    assert float(x) == 2.5 and int(x) == 2 and f"{x:.2f}" == "2.50"
    assert x and not t[0]
    assert x > 1.0
    (x * x).backward()
    assert t.grad.to_list() == [0.0, 5.0, 0.0]


def test_iteration_and_no_grad_tensor():
    t = Tensor(Array([1.0, 2.0]))
    assert [float(v) for v in t] == [1.0, 2.0]
    assert not t[0].requires_grad
    with pytest.raises(IndexError):
        t[5]
