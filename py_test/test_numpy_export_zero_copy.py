import gc

import numpy as np
import pytest

from rmath.array import Array


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_to_numpy_default_is_writable_independent_copy(dtype):
    source = np.arange(128, dtype=dtype)
    array = Array(source)

    exported = array.to_numpy()
    assert exported.flags.writeable
    np.testing.assert_array_equal(exported, source)

    exported[0] = dtype(999)
    assert array[0] == source[0]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_to_numpy_copy_false_is_read_only_shared_view(dtype):
    source = np.arange(128, dtype=dtype)
    array = Array(source)

    first = array.to_numpy(copy=False)
    second = array.to_numpy(copy=False)

    assert not first.flags.writeable
    assert first.base is not None
    np.testing.assert_array_equal(first, source)
    assert np.shares_memory(first, second)

    with pytest.raises(ValueError):
        first[0] = dtype(999)
    with pytest.raises(ValueError):
        first.setflags(write=True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_to_numpy_copy_false_view_outlives_array(dtype):
    source = np.arange(128, dtype=dtype)
    expected = source.copy()
    array = Array(source)

    exported = array.to_numpy(copy=False)
    del array
    gc.collect()

    np.testing.assert_array_equal(exported, expected)
    assert not exported.flags.writeable


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_to_numpy_copy_false_noncontiguous_falls_back_correctly(dtype):
    source = np.arange(12 * 17, dtype=dtype).reshape(12, 17)
    array = Array(source).transpose()

    exported = array.to_numpy(copy=False)

    np.testing.assert_array_equal(exported, source.T)
    assert exported.flags.writeable


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_to_numpy_zc_moves_unique_heap_buffer(dtype):
    source = np.arange(128, dtype=dtype)
    array = Array(source)

    exported = array.to_numpy_zc()

    np.testing.assert_array_equal(exported, source)
    assert not exported.flags.owndata
    assert array.shape == (0, 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_to_numpy_zc_shared_heap_buffer_copies_without_corrupting_sibling(dtype):
    source = np.arange(128, dtype=dtype)
    array = Array(source)
    sibling = array.reshape([16, 8])

    exported = array.to_numpy_zc()

    np.testing.assert_array_equal(exported, source)
    np.testing.assert_array_equal(sibling.to_numpy(), source.reshape(16, 8))
    assert array.shape == (0, 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_to_numpy_zc_noncontiguous_makes_one_contiguous_export(dtype):
    source = np.arange(12 * 17, dtype=dtype).reshape(12, 17)
    array = Array(source).transpose()

    exported = array.to_numpy_zc()

    np.testing.assert_array_equal(exported, source.T)
    assert not exported.flags.owndata
    assert array.shape == (0, 0)

@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_noncontiguous_and_offset_exports_match_numpy(dtype):
    source = np.arange(8 * 5, dtype=dtype).reshape(8, 5)

    transposed_zc = Array(source).transpose()
    np.testing.assert_array_equal(transposed_zc.to_numpy_zc(), source.T)

    transposed_copy_false = Array(source).transpose()
    np.testing.assert_array_equal(
        transposed_copy_false.to_numpy(copy=False), source.T
    )

    sliced_zc = Array(source)[2:6]
    np.testing.assert_array_equal(sliced_zc.to_numpy_zc(), source[2:6])

    sliced_copy_false = Array(source)[2:6]
    np.testing.assert_array_equal(
        sliced_copy_false.to_numpy(copy=False), source[2:6]
    )

