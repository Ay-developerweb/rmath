import copy
import pickle

import numpy as np
import pytest

from rmath.array import Array, Tensor
from rmath.vector import Vector, Vector32, VectorInt, VectorInt32, linspace, randn, zeros

# Far beyond any machine's address space, so the request fails on every platform.
HUGE = 10**15


@pytest.mark.parametrize(
    "build",
    [
        lambda: Array.zeros(HUGE),
        lambda: Array.ones(10**8, 10**8),
        lambda: Array.full(HUGE, 1.0),
        lambda: Array.eye(10**8),
        lambda: Array.linspace(0.0, 1.0, HUGE),
        lambda: Array.arange(0.0, 1e15, 1.0),
        lambda: Array.randn(HUGE),
        lambda: Array.uniform(0.0, 1.0, HUGE),
        lambda: Array([1.0]).broadcast_to([HUGE]),
        lambda: Tensor.zeros(HUGE),
        lambda: Vector.zeros(HUGE),
        lambda: Vector.ones(HUGE),
        lambda: Vector.linspace(0.0, 1.0, HUGE),
        lambda: Vector.randn(HUGE),
        lambda: Vector32.zeros(HUGE),
        lambda: VectorInt.zeros(HUGE),
        lambda: VectorInt32.zeros(HUGE),
        lambda: zeros(HUGE),
        lambda: randn(HUGE),
        lambda: linspace(0.0, 1.0, HUGE),
    ],
)
def test_impossible_allocations_raise_memory_error(build):
    with pytest.raises(MemoryError):
        build()


def test_overflowing_shape_raises():
    with pytest.raises(ValueError):
        Array.zeros(2**32, 2**32)


def test_outer_product_too_large_raises():
    n = 3_000_000
    with pytest.raises(MemoryError):
        Array.zeros(n, 1).matmul(Array.zeros(1, n))


@pytest.mark.parametrize("axis", [0, 1, 2, -1])
def test_axis_reductions_match_numpy(axis):
    x = np.arange(1.0, 25.0).reshape(2, 3, 4)
    a = Array(x)
    np.testing.assert_allclose(a.cumsum(axis).to_numpy(), x.cumsum(axis))
    np.testing.assert_allclose(a.cumprod(axis).to_numpy(), x.cumprod(axis))
    for n in (1, 2, 5):
        got = a.diff(n, axis).to_numpy()
        want = np.diff(x, n, axis)
        assert got.shape == want.shape
        np.testing.assert_allclose(got, want)
    np.testing.assert_allclose(a.take([1, 0], axis).to_numpy(), np.take(x, [1, 0], axis))


def test_default_axis_keeps_the_flattened_result():
    x = np.arange(6.0).reshape(2, 3)
    np.testing.assert_allclose(Array(x).cumsum().to_numpy(), x.cumsum())
    np.testing.assert_allclose(Array(x).diff().to_numpy(), np.diff(x.ravel()))
    np.testing.assert_allclose(Array(x).take([1]).to_numpy(), x[[1]])


@pytest.mark.parametrize("method", ["cumsum", "cumprod"])
def test_bad_axis_raises(method):
    with pytest.raises(ValueError):
        getattr(Array([1.0, 2.0]), method)(1)


@pytest.mark.parametrize(
    "array",
    [
        Array([1.0, float("nan"), float("inf")]),
        Array([[1.0, 2.0], [3.0, 4.0]]),
        Array([[1.0, 2.0]]).to_f32(),
        Array.zeros(0, 3),
    ],
)
def test_array_round_trips(array):
    for clone in (pickle.loads(pickle.dumps(array)), copy.copy(array), copy.deepcopy(array)):
        assert tuple(clone.shape) == tuple(array.shape)
        assert clone.dtype == array.dtype
        np.testing.assert_array_equal(clone.to_numpy(), array.to_numpy())


@pytest.mark.parametrize(
    "vector",
    [
        Vector([1.0, 2.0]),
        Vector([]),
        Vector32([1.0, 2.0]),
        VectorInt([1, 2**40]),
        VectorInt32([1, -2]),
    ],
)
def test_vector_round_trips(vector):
    for clone in (pickle.loads(pickle.dumps(vector)), copy.deepcopy(vector)):
        assert type(clone) is type(vector)
        assert clone.to_list() == vector.to_list()
