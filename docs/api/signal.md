# rmath.signal

Signal processing — 5 functions.

```python
import rmath.signal as sig
```

## Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `fft` | `(data) -> Array` | Fast Fourier transform |
| `ifft` | `(data) -> Array` | Inverse FFT |
| `rfft` | `(data) -> Array` | Real-valued FFT |
| `fft_styled` | `(data, style) -> Array` | FFT with display style |
| `convolve` | `(a, b, mode='full') -> Array` | Convolution |

## Usage

```python
import rmath.signal as sig
from rmath import Array

# FFT
signal = Array([1.0, 2.0, 3.0, 4.0])
freq = sig.fft(signal)
reconstructed = sig.ifft(freq)

# Convolution
a = Array([1.0, 2.0, 3.0])
b = Array([0.5, 0.5])
result = sig.convolve(a, b)
```

## Notes

- `fft` and `ifft` use [rustfft](https://crates.io/crates/rustfft) for efficient computation.
- `convolve` supports modes: `'full'`, `'same'`, `'valid'`.
