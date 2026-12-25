import numpy as np
import pytest

from rmath.array import Array


def pooled(x, k, reduce):
    *lead, h, w = x.shape
    return reduce(x.reshape(*lead, h // k, k, w // k, k), axis=(-3, -1))


@pytest.mark.parametrize("shape", [(4, 6), (3, 4, 6), (2, 3, 4, 6), (2, 3, 128, 128)])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name, reduce", [("max_pool2d", np.max), ("avg_pool2d", np.mean)])
def test_pools_last_two_axes(name, reduce, dtype, shape):
    x = np.random.default_rng(0).standard_normal(shape).astype(dtype)
    out = getattr(Array(x.tolist()).astype(dtype), name)(2).to_numpy()
    assert out.dtype == x.dtype
    # rmath sums in float64, so build the reference that way and round once.
    expected = pooled(x.astype("float64"), 2, reduce).astype(dtype)
    np.testing.assert_allclose(out, expected, rtol=1e-6)


@pytest.mark.parametrize("name", ["max_pool2d", "avg_pool2d"])
@pytest.mark.parametrize("data, k", [([1.0, 2.0], 2), ([[1.0, 2.0], [3.0, 4.0]], 0),
                                     ([[1.0, 2.0, 3.0]], 2)])
def test_invalid_pooling_raises(name, data, k):
    with pytest.raises(ValueError):
        getattr(Array(data), name)(k)
