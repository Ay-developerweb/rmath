import numpy as np
import pytest

from rmath.array import Array, Tensor


def test_1d_list_indexing():
    a = Array([10.0, 20.0, 30.0])
    np.testing.assert_array_equal(np.asarray(a[[0, -1]]), [10.0, 30.0])
    np.testing.assert_array_equal(np.asarray(a[[False, True, True]]), [20.0, 30.0])
    with pytest.raises(IndexError):
        a[[3]]


def test_float32_tensor_keeps_float32_gradient():
    x = Tensor(Array([1.0, 2.0]).to_f32(), requires_grad=True)
    other = Tensor(Array([3.0, 4.0]))
    (x * other).sum().backward()
    grad = np.asarray(x.grad.to_numpy())
    assert grad.dtype == np.float32
    np.testing.assert_array_equal(grad, [3.0, 4.0])


def test_one_variance_rule():
    from rmath import loop_range

    values = [1.0, 2.0, float("nan"), 3.0, 4.0]
    assert loop_range(5).var() == 2.5
    assert loop_range(5).pop_var() == 2.0
    assert loop_range(1).pop_std() == 0.0
    assert np.isnan(loop_range(1).var())
    assert Array(values).nanvar() == pytest.approx(np.nanvar(values, ddof=1))
    assert loop_range(100_000).var() == pytest.approx(np.var(np.arange(100_000.0), ddof=1))
