import numpy as np
import pytest

from rmath.array import Array


SHAPES = {
    1: (7,),
    2: (3, 5),
    3: (2, 3, 5),
    4: (2, 3, 4, 5),
}


def _array_result(value):
    return value.to_numpy() if hasattr(value, "to_numpy") else np.asarray(value)


@pytest.mark.parametrize("ndim,shape", SHAPES.items())
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_all_axis_reductions_match_numpy(ndim, shape, dtype):
    rng = np.random.default_rng(100 + ndim)
    source = rng.normal(size=shape).astype(dtype)
    array = Array(source)

    reductions = [
        ("sum", lambda x, axis, keep: np.sum(x, axis=axis, keepdims=keep)),
        ("mean", lambda x, axis, keep: np.mean(x, axis=axis, keepdims=keep)),
        ("std", lambda x, axis, keep: np.std(x, axis=axis, ddof=1, keepdims=keep)),
        ("var", lambda x, axis, keep: np.var(x, axis=axis, ddof=1, keepdims=keep)),
        ("max", lambda x, axis, keep: np.max(x, axis=axis, keepdims=keep)),
        ("min", lambda x, axis, keep: np.min(x, axis=axis, keepdims=keep)),
        ("argmax", lambda x, axis, keep: np.argmax(x, axis=axis, keepdims=keep)),
        ("argmin", lambda x, axis, keep: np.argmin(x, axis=axis, keepdims=keep)),
    ]

    for axis in list(range(ndim)) + list(range(-ndim, 0)):
        for keepdims in (False, True):
            for name, expected_fn in reductions:
                actual = _array_result(getattr(array, name)(axis=axis, keepdims=keepdims))
                expected = expected_fn(source, axis, keepdims)
                if name in ("argmax", "argmin"):
                    np.testing.assert_array_equal(actual, expected)
                else:
                    # A 1-D reduction over its only axis is a Python scalar (no dtype).
                    if dtype is np.float32 and ndim != 2 and np.ndim(expected) > 0:
                        assert actual.dtype == np.dtype(np.float32)
                    rtol = 1e-5 if dtype is np.float32 else 1e-12
                    scale = max(1.0, float(np.nanmax(np.abs(expected))) if expected.size else 1.0)
                    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=rtol * scale)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_axis_reductions_accept_transposed_and_sliced_views(dtype):
    source = np.arange(4 * 5 * 6, dtype=dtype).reshape(4, 5, 6) / 7
    base = Array(source)
    transposed = base.transpose()
    sliced = base[1:4:2, 1:5:2, 1:6:2]
    cases = (
        (transposed, source.transpose(2, 1, 0)),
        (sliced, source[1:4:2, 1:5:2, 1:6:2]),
    )

    for array, view in cases:
        for axis in range(len(view.shape)):
            for name in ("sum", "mean", "std", "var", "max", "min"):
                ddof = 1 if name in ("std", "var") else 0
                expected = getattr(np, name)(view, axis=axis, ddof=ddof) if name in ("std", "var") else getattr(np, name)(view, axis=axis)
                np.testing.assert_allclose(
                    _array_result(getattr(array, name)(axis=axis)),
                    expected,
                    rtol=1e-5 if dtype is np.float32 else 1e-12,
                    atol=2e-8 if name == "std" and view.ndim == 2 else 1e-5 if dtype is np.float32 else 1e-12,
                )
            for name in ("argmax", "argmin"):
                np.testing.assert_array_equal(
                    _array_result(getattr(array, name)(axis=axis)),
                    getattr(np, name)(view, axis=axis),
                )


def test_axis_reductions_preserve_singleton_dimensions():
    source = np.arange(2 * 1 * 4, dtype=np.float64).reshape(2, 1, 4)
    array = Array(source)
    for axis in range(source.ndim):
        for keepdims in (False, True):
            for name in ("sum", "mean", "max", "min", "argmax", "argmin"):
                actual = _array_result(getattr(array, name)(axis=axis, keepdims=keepdims))
                expected = getattr(np, name)(source, axis=axis, keepdims=keepdims)
                if name in ("argmax", "argmin"):
                    np.testing.assert_array_equal(actual, expected)
                else:
                    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    with pytest.raises(ValueError, match="Need at least 2"):
        array.std(axis=1)
    with pytest.raises(ValueError, match="Need at least 2"):
        array.var(axis=1)


def test_axis_reductions_reject_out_of_range_axes():
    array = Array(np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4))
    with pytest.raises(ValueError, match=r"axis .* is out of bounds"):
        array.sum(axis=3)
    with pytest.raises(ValueError, match=r"axis .* is out of bounds"):
        array.mean(axis=-4)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_nd_axis_nan_and_tie_semantics(dtype):
    source = np.array(
        [[[4.0, 9.0], [4.0, 1.0]], [[2.0, np.nan], [8.0, 1.0]]],
        dtype=dtype,
    )
    array = Array(source)
    for axis in range(source.ndim):
        for name in ("max", "min"):
            actual = _array_result(getattr(array, name)(axis=axis))
            expected = getattr(np, name)(source, axis=axis)
            np.testing.assert_allclose(actual, expected, equal_nan=True)
        for name in ("argmax", "argmin"):
            actual = _array_result(getattr(array, name)(axis=axis))
            expected = getattr(np, name)(source, axis=axis)
            np.testing.assert_array_equal(actual, expected)

    tied = np.array([[[5.0, 5.0], [1.0, 1.0]], [[5.0, 2.0], [1.0, 1.0]]], dtype=dtype)
    tied_array = Array(tied)
    np.testing.assert_array_equal(tied_array.argmax(axis=0).to_numpy(), np.argmax(tied, axis=0))
    np.testing.assert_array_equal(tied_array.argmin(axis=0).to_numpy(), np.argmin(tied, axis=0))


def test_zero_sized_output_from_nonempty_reduction_axis():
    source = np.empty((0, 3, 4), dtype=np.float64)
    array = Array(source)
    for name in ("sum", "mean", "std", "var", "max", "min", "argmax", "argmin"):
        actual = _array_result(getattr(array, name)(axis=1))
        expected = getattr(np, name)(source, axis=1, ddof=1) if name in ("std", "var") else getattr(np, name)(source, axis=1)
        assert actual.shape == expected.shape == (0, 4)
        np.testing.assert_array_equal(actual, expected)


# --- streaming implementation: chunk boundaries, wide rows, NaN statistics -----------------

_REDUCERS = {
    "sum": lambda x, a: np.sum(x, axis=a),
    "mean": lambda x, a: np.mean(x, axis=a),
    "std": lambda x, a: np.std(x, axis=a, ddof=1),
    "var": lambda x, a: np.var(x, axis=a, ddof=1),
    "max": lambda x, a: np.max(x, axis=a),
    "min": lambda x, a: np.min(x, axis=a),
    "argmax": lambda x, a: np.argmax(x, axis=a),
    "argmin": lambda x, a: np.argmin(x, axis=a),
}


@pytest.mark.parametrize("shape", [(1, 40000, 3), (3, 5000, 7), (4097, 5, 3), (5, 3, 4097), (2, 4, 2049), (2, 4, 2048)])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_streaming_reductions_at_chunk_boundaries(shape, dtype):
    rng = np.random.default_rng(sum(shape))
    source = rng.normal(size=shape).astype(dtype)
    array = Array(source)
    for axis in range(3):
        for name, ref in _REDUCERS.items():
            if name in ("std", "var") and shape[axis] < 2:
                continue  # sample statistics need at least 2 elements (raises, as in 2-D)
            actual = np.asarray(_array_result(getattr(array, name)(axis=axis)))
            expected = ref(source.astype(np.float64), axis)
            if name in ("argmax", "argmin"):
                np.testing.assert_array_equal(actual, expected)
            else:
                scale = max(1.0, float(np.max(np.abs(expected))))
                rtol = 1e-4 if dtype is np.float32 else 1e-9
                np.testing.assert_allclose(actual, expected, rtol=rtol, atol=rtol * scale)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_nd_std_var_propagate_nan(axis):
    source = np.random.default_rng(3).normal(size=(4, 5, 6))
    source[1, 2, 3] = np.nan
    array = Array(source)
    for name in ("std", "var"):
        actual = np.asarray(_array_result(getattr(array, name)(axis=axis)))
        expected = _REDUCERS[name](source, axis)
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
        finite = ~np.isnan(expected)
        np.testing.assert_allclose(actual[finite], expected[finite], rtol=1e-9)


@pytest.mark.parametrize("axis", [0, 1])
def test_2d_std_var_propagate_nan(axis):
    source = np.random.default_rng(4).normal(size=(6, 7))
    source[2, 3] = np.nan
    array = Array(source)
    for name in ("std", "var"):
        actual = np.asarray(_array_result(getattr(array, name)(axis=axis)))
        expected = _REDUCERS[name](source, axis)
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
        finite = ~np.isnan(expected)
        np.testing.assert_allclose(actual[finite], expected[finite], rtol=1e-9)


@pytest.mark.parametrize("axis", [0, 1])
def test_2d_std_has_no_epsilon_offset(axis):
    # A constant slice has exactly zero standard deviation (an old +1e-8 offset made it 1e-8).
    source = np.ones((5, 6))
    actual = np.asarray(_array_result(Array(source).std(axis=axis)))
    assert np.all(actual == 0.0)
