import numpy as np
import pytest

from rmath.array import Array


# NumPy returns float32 or float64 for float32 input depending on its version,
# so float32 results are compared to float32 precision; float64 stays exact.
def _rtol(dtype):
    return 1e-6 if dtype == np.float32 else 0.0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_percentile_and_median_empty_and_singleton(dtype):
    empty = Array.from_numpy(np.array([], dtype=dtype))
    assert np.isnan(empty.median())
    assert np.isnan(empty.percentile(50.0))

    singleton = Array.from_numpy(np.array([4.25], dtype=dtype))
    assert singleton.median() == float(np.float64(4.25))
    for q in (0.0, 50.0, 100.0):
        assert singleton.percentile(q) == float(np.float64(4.25))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_percentile_endpoints_and_median(dtype):
    source = np.array([9.0, 1.0, 7.0, 3.0], dtype=dtype)
    array = Array.from_numpy(source)

    assert array.percentile(0.0) == 1.0
    assert array.percentile(50.0) == 5.0
    assert array.percentile(100.0) == 9.0
    assert array.median() == 5.0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_percentile_and_median_preserve_nan_ordering(dtype):
    source = np.array([1.0, np.nan, 3.0], dtype=dtype)
    array = Array.from_numpy(source)

    # Existing sortable-key ordering places NaN after finite positive values.
    assert array.percentile(0.0) == 1.0
    assert array.percentile(50.0) == 3.0
    assert np.isnan(array.percentile(100.0))
    assert array.median() == 3.0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("size", [1024, 32769])
def test_percentile_and_median_below_and_above_parallel_threshold(dtype, size):
    source = np.arange(size, dtype=dtype)
    array = Array.from_numpy(source)

    assert array.median() == float(np.median(source))
    for q in (0.0, 50.0, 95.0, 100.0):
        np.testing.assert_allclose(
            array.percentile(q), float(np.percentile(source, q)), rtol=_rtol(dtype), atol=0.0
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_percentile_and_median_non_contiguous_input(dtype):
    source = np.arange(4 * 6, dtype=dtype).reshape(4, 6)
    expected = source.T
    array = Array.from_numpy(source).transpose()

    assert array.median() == float(np.median(expected))
    for q in (0.0, 50.0, 95.0, 100.0):
        np.testing.assert_allclose(
            array.percentile(q), float(np.percentile(expected, q)), rtol=_rtol(dtype), atol=0.0
        )
