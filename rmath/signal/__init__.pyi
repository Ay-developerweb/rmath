"""
rmath.signal — High-performance Signal Processing (FFT and Convolution).
"""

from typing import Optional, Tuple, Union, Literal, Sequence
from rmath.array import Array
from rmath.vector import Vector, ComplexVector

def fft(signal: Union[Vector, Sequence[float]]) -> ComplexVector:
    """Compute the one-dimensional Fast Fourier Transform (FFT).
    
    Examples:
        >>> from rmath.signal import fft
        >>> res = fft([1, 0, 1, 0])
        >>> res.to_mags()
        Vector([2.0, 0.0, 2.0, 0.0])
    """
    ...

def ifft(cv: ComplexVector) -> Vector:
    """Compute the inverse Fast Fourier Transform (IFFT)."""
    ...

def fft_styled(signal: Union[Vector, Sequence[float]]) -> Tuple[Vector, Vector]:
    """Compute the FFT and return both (Magnitudes, Phases)."""
    ...

def rfft(signal: Union[Vector, Sequence[float]]) -> Vector:
    """Real-input FFT – returns ONLY magnitudes for positive frequencies."""
    ...

def convolve(
    signal: Vector,
    kernel: Vector,
    mode: Literal["full", "same", "valid"] = "full"
) -> Vector:
    """Perform 1D convolution using the FFT method (O(N log N)).
    
    Examples:
        >>> from rmath.signal import convolve
        >>> convolve([1, 2, 3], [0, 1, 0], mode='same')
        Vector([1.0, 2.0, 3.0])
    """
    ...

_Window = Literal["rect", "boxcar", "rectangular", "hann", "hamming", "blackman"]

def window(name: _Window, n: int, periodic: bool = False) -> Vector:
    """Window of length n. Symmetric unless periodic=True."""
    ...

def rfftfreq(n: int, fs: float = 1.0) -> Vector:
    """Frequencies of the one-sided FFT of length n at sampling rate fs."""
    ...

def spectrogram(
    signal: Union[Vector, Sequence[float]],
    nfft: int = 1024,
    hop: int = 256,
    window: _Window = "hann",
) -> Array:
    """Magnitude short-time spectrum, shape (frames, nfft // 2 + 1)."""
    ...

def periodogram(
    signal: Union[Vector, Sequence[float]],
    fs: float = 1.0,
    window: _Window = "hann",
) -> Tuple[Vector, Vector]:
    """One-sided power spectral density: (freqs, psd)."""
    ...

def welch(
    signal: Union[Vector, Sequence[float]],
    fs: float = 1.0,
    nperseg: int = 256,
    noverlap: Optional[int] = None,
    window: _Window = "hann",
) -> Tuple[Vector, Vector]:
    """Welch's averaged power spectral density: (freqs, psd)."""
    ...
