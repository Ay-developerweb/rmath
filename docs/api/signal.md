# rmath.signal

Signal processing: FFT and convolution.

```python
from rmath.signal import fft, ifft, convolve
from rmath import Vector

signal = Vector.random(1024)
spectrum = fft(signal)
reconstructed = ifft(spectrum)
```

## Functions

| Function | Description |
|----------|-------------|
| `fft(signal)` | Fast Fourier Transform |
| `ifft(spectrum)` | Inverse FFT |
| `fft_styled(signal)` | FFT with magnitude/phase output |
| `rfft(signal)` | Real-valued FFT |
| `convolve(a, b)` | Convolution |
