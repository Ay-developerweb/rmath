import numpy as np
import pytest
import rmath as rm
from rmath.array import Array, Tensor

M = np.arange(20.0).reshape(5, 4)
S = slice(None)
R = slice(None, None, -1)

KEYS_2D = [
    R, slice(3, None, -1), slice(None, None, -2), slice(4, 0, -2),
    (S, R), (R, R), (R, 1), (1, R), (slice(3, 0, -1), slice(None, None, 2)),
    (R, Ellipsis), (Ellipsis, R), (R, [0, 2]), (R, Ellipsis, 1), (R, Ellipsis, [1, 3]),
    slice(1, 1), (S, slice(2, 2)),
]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("key", KEYS_2D)
def test_array_slices_match_numpy(key, dtype):
    x = M.astype(dtype)
    got = Array(x)[key].to_numpy()
    assert got.shape == x[key].shape
    np.testing.assert_array_equal(got, x[key])


@pytest.mark.parametrize("key", [R, slice(2, None, -1), slice(None, None, -2), slice(1, 3), slice(3, 1)])
def test_one_dimensional_array(key):
    x = np.arange(6.0)
    np.testing.assert_array_equal(Array(x)[key].to_numpy(), x[key])


def test_reversed_slice_can_be_used_in_arithmetic():
    np.testing.assert_array_equal((Array(M)[::-1] * 2).to_numpy(), M[::-1] * 2)


def test_reversed_tensor_passes_gradients_back():
    t = Tensor(Array([1.0, 2.0, 3.0]), requires_grad=True)
    (t[::-1] * Array([1.0, 10.0, 100.0])).sum().backward()
    assert t.grad.to_numpy().tolist() == [100.0, 10.0, 1.0]


@pytest.mark.parametrize("name", ["Vector", "Vector32", "VectorInt", "VectorInt32"])
@pytest.mark.parametrize("key", [R, slice(2, None, -1), slice(None, None, -2), slice(None, None, 2), slice(3, 1)])
def test_vector_slices(name, key):
    data = [1, 2, 3, 4, 5]
    cls = getattr(rm, name, None) or getattr(rm.vector, name)
    assert cls(data)[key].tolist() == data[key]
