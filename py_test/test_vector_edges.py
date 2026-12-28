import numpy as np
import pytest

import rmath as rm


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError, match="same length"):
        rm.Vector32([1, 2]).dot(rm.Vector32([1, 2, 3]))
    for cls in (rm.VectorInt, rm.VectorInt32):
        with pytest.raises(ValueError, match="length mismatch"):
            cls([1, 2, 3]).zip_map(cls([1]), lambda a, b: a + b)


@pytest.mark.parametrize("cls", [rm.Vector, rm.Vector32])
def test_median_and_percentile_propagate_nan(cls):
    v = cls([np.nan, 1, 2])
    assert np.isnan(v.median())
    assert np.isnan(v.percentile(50))


def test_int32_sum_does_not_wrap():
    assert rm.VectorInt32([2**30] * 3).sum() == 3 * 2**30


def test_infinite_norm_orders():
    assert rm.Vector([3, -4]).norm_lp(float("inf")) == 4
    assert rm.Vector32([3, -4]).norm_lp(float("inf")) == 4
    assert rm.geometry.minkowski_distance([0, 0], [3, 4], float("inf")) == 4


@pytest.mark.parametrize("cls", [rm.VectorInt, rm.VectorInt32])
def test_diff_order_beyond_length_is_empty(cls):
    for n in (2, 3, 10):
        assert cls([3, 10]).diff(n).to_list() == []
    assert cls([3, 10]).diff(1).to_list() == [7]


@pytest.mark.parametrize("cls,dtype", [(rm.Vector32, np.float32), (rm.VectorInt, np.int64),
                                       (rm.VectorInt32, np.int32)])
def test_from_numpy_follows_strides_and_requires_1d(cls, dtype):
    x = np.arange(8, dtype=dtype)
    assert cls.from_numpy(x[::-1]).to_list() == x[::-1].tolist()
    assert cls.from_numpy(x[::3]).to_list() == x[::3].tolist()
    with pytest.raises(ValueError, match="1-D"):
        cls.from_numpy(x.reshape(2, 4))


def test_vector_int_rejects_unrepresentable_values():
    with pytest.raises(OverflowError):
        rm.VectorInt([2**70])
    with pytest.raises(ValueError):
        rm.VectorInt([float("nan")])
