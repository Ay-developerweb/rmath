import numpy as np
import pytest

from rmath.signal import periodogram, rfftfreq, spectrogram, welch, window
from rmath.vector import Vector

NUMPY_WINDOWS = {"hann": np.hanning, "hamming": np.hamming, "blackman": np.blackman, "rect": np.ones}


def signal(n):
    return np.random.default_rng(59).standard_normal(n) + 0.5


def reference_psd(x, fs, win, step):
    n = len(win)
    rows = []
    for start in range(0, len(x) - n + 1, step):
        frame = x[start:start + n]
        rows.append(np.abs(np.fft.rfft((frame - frame.mean()) * win)) ** 2)
    out = np.mean(rows, axis=0) / (fs * np.sum(win ** 2))
    out[1:(-1 if n % 2 == 0 else None)] *= 2
    return out


def periodic(name, n):
    return np.ones(n) if n == 1 else NUMPY_WINDOWS[name](n + 1)[:-1]


@pytest.mark.parametrize("name", list(NUMPY_WINDOWS))
@pytest.mark.parametrize("n", [0, 1, 2, 5, 64, 1023])
def test_window(name, n):
    np.testing.assert_allclose(window(name, n).to_list(), NUMPY_WINDOWS[name](n), atol=1e-12)


@pytest.mark.parametrize("name", list(NUMPY_WINDOWS))
def test_periodic_window(name):
    np.testing.assert_allclose(window(name, 64, periodic=True).to_list(), periodic(name, 64), atol=1e-12)


@pytest.mark.parametrize("n", [1, 2, 7, 1024])
def test_rfftfreq(n):
    np.testing.assert_allclose(rfftfreq(n, 48000.0).to_list(), np.fft.rfftfreq(n, 1 / 48000.0))


# 40000 samples crosses the parallel threshold, 512 stays serial.
@pytest.mark.parametrize("length", [512, 40000])
@pytest.mark.parametrize("nfft,hop", [(64, 16), (255, 100), (512, 700)])
def test_spectrogram(length, nfft, hop):
    x = signal(length)
    win = periodic("hann", nfft)
    expected = [np.abs(np.fft.rfft(x[s:s + nfft] * win)) for s in range(0, length - nfft + 1, hop)]
    actual = spectrogram(Vector(x.tolist()), nfft=nfft, hop=hop)
    assert list(actual.shape) == [len(expected), nfft // 2 + 1]
    np.testing.assert_allclose(actual.to_numpy(), expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("n", [1, 2, 255, 1024])
@pytest.mark.parametrize("name", ["hann", "rect"])
def test_periodogram(n, name):
    x = signal(n)
    freqs, psd = periodogram(x.tolist(), fs=100.0, window=name)
    np.testing.assert_allclose(freqs.to_list(), np.fft.rfftfreq(n, 0.01))
    np.testing.assert_allclose(psd.to_list(), reference_psd(x, 100.0, periodic(name, n), n), atol=1e-12)


@pytest.mark.parametrize("length", [1000, 60000])
@pytest.mark.parametrize("nperseg,noverlap", [(256, None), (255, 0), (128, 100)])
def test_welch(length, nperseg, noverlap):
    x = signal(length)
    step = nperseg - (nperseg // 2 if noverlap is None else noverlap)
    freqs, psd = welch(x, fs=100.0, nperseg=nperseg, noverlap=noverlap)
    np.testing.assert_allclose(freqs.to_list(), np.fft.rfftfreq(nperseg, 0.01))
    np.testing.assert_allclose(
        psd.to_list(), reference_psd(x, 100.0, periodic("hann", nperseg), step), atol=1e-12
    )


@pytest.mark.parametrize("call", [
    lambda: window("kaiser", 8),
    lambda: rfftfreq(0),
    lambda: rfftfreq(8, 0.0),
    lambda: spectrogram([1.0] * 8, nfft=16),
    lambda: spectrogram([1.0] * 8, nfft=4, hop=0),
    lambda: periodogram([]),
    lambda: welch([1.0] * 8, nperseg=16),
    lambda: welch([1.0] * 8, nperseg=4, noverlap=4),
])
def test_invalid_arguments(call):
    with pytest.raises(ValueError):
        call()
