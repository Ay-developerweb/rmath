import numpy as np
import pytest

from rmath.array import Array


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(33, 65), (1, 1), (1, 67), (69, 1), (128, 96)])
def test_transposed_2d_to_numpy_matches_numpy(dtype, shape):
    source = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
    actual = Array(source).transpose().to_numpy()
    np.testing.assert_array_equal(actual, source.T)
    assert actual.dtype == np.dtype(dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_transposed_3d_to_numpy_matches_numpy(dtype):
    source = np.arange(2 * 5 * 7, dtype=dtype).reshape(2, 5, 7)
    actual = Array(source).transpose().to_numpy()
    actual_t = Array(source).t().to_numpy()
    np.testing.assert_array_equal(actual, source.transpose())
    np.testing.assert_array_equal(actual_t, actual)
    assert actual.shape == (7, 5, 2)
    assert actual.dtype == np.dtype(dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_transposed_3d_last_two_axes_to_numpy(dtype):
    source = np.arange(2 * 5 * 7, dtype=dtype).reshape(2, 5, 7)
    actual = Array(source).swapaxes(-1, -2).to_numpy()
    np.testing.assert_array_equal(actual, np.swapaxes(source, -1, -2))
    assert actual.shape == (2, 7, 5)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_offset_sliced_transposed_view_to_numpy(dtype):
    source = np.arange(9 * 11, dtype=dtype).reshape(9, 11)
    view = Array(source)[1:8, 2:10].transpose()
    np.testing.assert_array_equal(view.to_numpy(), source[1:8, 2:10].T)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_offset_sliced_3d_view_to_numpy(dtype):
    source = np.arange(4 * 6 * 8, dtype=dtype).reshape(4, 6, 8)
    view = Array(source)[1:4, 1:5, 2:8].transpose()
    np.testing.assert_array_equal(view.to_numpy(), source[1:4, 1:5, 2:8].transpose())
    assert view.shape == (6, 4, 3)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_empty_strided_array_to_numpy(dtype):
    source = np.empty((0, 5), dtype=dtype)
    actual = Array(source).transpose().to_numpy()
    assert actual.shape == (5, 0)
    assert actual.dtype == np.dtype(dtype)
    assert actual.size == 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_strided_copy_below_and_above_parallel_threshold(dtype):
    small = np.arange(31 * 17, dtype=dtype).reshape(31, 17)
    large = np.arange(129 * 97, dtype=dtype).reshape(129, 97)
    np.testing.assert_array_equal(Array(small).transpose().to_numpy(), small.T)
    np.testing.assert_array_equal(Array(large).transpose().to_numpy(), large.T)
