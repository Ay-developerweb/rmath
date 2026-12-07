import numpy as np
import pytest

from rmath.signal import convolve, rfft
from rmath.vector import Vector


@pytest.mark.parametrize("values", [
    [3.5],
    [1.0, -2.0],
    [0.5, 2.0, -1.5],
    [1.0, 0.0, -1.0, 0.5],
    np.array([1.0, -2.0, 3.0], dtype=np.float64),
    np.array([1.0, -2.0, 3.0, 4.0], dtype=np.float64),
])
def test_rfft_matches_numpy_magnitudes(values):
    source = np.asarray(values, dtype=np.float64)
    actual = np.asarray(rfft(values), dtype=np.float64)
    expected = np.abs(np.fft.rfft(source))

    assert actual.shape == (len(source) // 2 + 1,)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)


def test_rfft_accepts_vector():
    source = np.array([0.25, -1.5, 2.0, 4.25, 0.5], dtype=np.float64)
    actual = np.asarray(rfft(Vector(source.tolist())), dtype=np.float64)
    np.testing.assert_allclose(
        actual, np.abs(np.fft.rfft(source)), rtol=1e-9, atol=1e-12
    )


def test_rfft_empty_input_keeps_existing_error():
    with pytest.raises(ValueError, match="Empty signal"):
        rfft([])


@pytest.mark.parametrize("signal_len,kernel_len", [
    (1, 1),
    (1, 5),
    (5, 1),
    (7, 3),
    (1000, 31),
    (4097, 65),
])
@pytest.mark.parametrize("mode", ["full", "same", "valid"])
def test_convolve_matches_numpy_where_mode_semantics_agree(
    signal_len, kernel_len, mode
):
    rng = np.random.default_rng(signal_len * 100 + kernel_len)
    signal = rng.normal(size=signal_len)
    kernel = rng.normal(size=kernel_len)

    actual = np.asarray(convolve(Vector(signal.tolist()), Vector(kernel.tolist()), mode))
    expected_full = np.convolve(signal, kernel, mode="full")

    if mode == "full":
        expected = expected_full
    elif signal_len >= kernel_len:
        expected = np.convolve(signal, kernel, mode=mode)
    else:
        # rmath intentionally preserves its established semantics here:
        # unlike NumPy, 'same' has len(signal) outputs and 'valid' is empty
        # when the signal is shorter than the kernel.
        if mode == "same":
            start = (kernel_len - 1) // 2
            expected = expected_full[start:start + signal_len]
        else:
            expected = np.array([], dtype=np.float64)

    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("mode", ["full", "same", "valid"])
def test_convolve_empty_input_returns_empty_vector(mode):
    assert len(convolve(Vector([]), Vector([1.0, 2.0]), mode)) == 0
    assert len(convolve(Vector([1.0, 2.0]), Vector([]), mode)) == 0


def test_convolve_invalid_mode_raises_value_error():
    with pytest.raises(ValueError, match="Invalid mode"):
        convolve(Vector([1.0, 2.0]), Vector([3.0]), "unknown")
