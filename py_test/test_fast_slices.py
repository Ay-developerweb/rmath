"""Slices of vectors and masks give the same values as Python list slicing."""
import pytest

import rmath.array as ra
from rmath.vector import Vector, Vector32, VectorInt, VectorInt32

KEYS = [slice(None), slice(1, None), slice(3, 200), slice(63, 130), slice(64, 128),
        slice(-70, None), slice(None, None, 3), slice(None, None, -1), slice(5, 5),
        slice(-1, None, -7)]


@pytest.mark.parametrize("size", [5, 300, 300_001])
@pytest.mark.parametrize("key", KEYS, ids=repr)
def test_vectors_and_masks(key, size):
    ints = list(range(size))
    floats = [float(i) for i in ints]
    bits = [i % 3 == 0 for i in ints]
    assert Vector(floats)[key].to_list() == floats[key]
    assert Vector32(floats)[key].to_list() == floats[key]
    assert VectorInt(ints)[key].tolist() == ints[key]
    assert VectorInt32(ints)[key].tolist() == ints[key]
    flags = [1.0 if b else 0.0 for b in bits]
    assert (Vector(flags) > 0)[key].tolist() == bits[key]
    assert ra.Array(flags).gt(0)[key].tolist() == bits[key]


def test_a_slice_is_still_a_copy():
    v = Vector([1.0, 2.0, 3.0])
    part = v[1:]
    part[0] = 9.0
    assert v.to_list() == [1.0, 2.0, 3.0]


def test_lazy_range_slice():
    assert Vector.arange(10)[2:8:2].to_list() == [2.0, 4.0, 6.0]


@pytest.mark.parametrize("key", [1, -1, slice(1, None), slice(2, 2), slice(None, None, 2)], ids=repr)
def test_mask_rows_match_array_rows(key):
    a = ra.Array.arange(0, 35, 1).reshape([7, 5])
    mask = a.gt(11)
    got = mask[key]
    want = a[key].gt(11)
    assert tuple(got.shape) == tuple(want.shape)
    assert got.tolist() == want.tolist()
