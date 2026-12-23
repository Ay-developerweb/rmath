# rmath.signal

FFT and convolution via rustfft.

```python
from rmath.signal import fft, ifft, convolve
from rmath import Vector

signal = Vector.random(1024)
spectrum = fft(signal)
reconstructed = ifft(spectrum)
```

## FFT

### fft(signal) -> ComplexVector

Fast Fourier Transform. Returns a `ComplexVector` with magnitude and phase accessors.

```python
from rmath.signal import fft
from rmath import Vector

signal = Vector([1.0, 2.0, 3.0, 4.0])
spectrum = fft(signal)

print(spectrum.to_mags().to_list())    # [10.0, 2.828, 2.0, 2.828]
print(spectrum.to_phases().to_list())  # [0.0, 2.356, 3.142, -2.356]
print(len(spectrum))                    # 4
```

### ifft(spectrum) -> Vector

Inverse FFT. Returns a real-valued `Vector`.

```python
from rmath.signal import fft, ifft
from rmath import Vector

x = Vector([1.0, 2.0, 3.0, 4.0])
x_back = ifft(fft(x))
print(x_back.to_list())  # [1.0, 2.0, 3.0, 4.0]
```

### rfft(signal) -> Vector

Real-valued FFT. Returns only the non-negative frequency components (length N/2 + 1).

```python
from rmath.signal import rfft
from rmath import Vector

signal = Vector([1.0, 2.0, 3.0, 4.0])
spectrum = rfft(signal)
print(spectrum.to_list())  # [10.0, 2.828, 2.0]
print(len(spectrum))        # 3
```

### fft_styled(signal) -> (mags, phases)

Convenience function returning magnitudes and phases as two separate `Vector` objects.

```python
from rmath.signal import fft_styled
from rmath import Vector

signal = Vector([1.0, 2.0, 3.0, 4.0])
mags, phases = fft_styled(signal)
print(mags.to_list())    # [10.0, 2.828, 2.0, 2.828]
print(phases.to_list())  # [0.0, 2.356, 3.142, -2.356]
```

---

## Convolution

### convolve(a, b, mode="full") -> Vector

Discrete convolution of two vectors. `mode` selects the output size:

- `"full"` — output length is `len(a) + len(b) - 1`
- `"same"` — output length matches `len(a)`
- `"valid"` — only positions where the two vectors fully overlap

```python
from rmath.signal import convolve
from rmath import Vector

a = Vector([1.0, 2.0, 3.0])
b = Vector([1.0, 1.0])

print(convolve(a, b, "full").to_list())   # [1.0, 3.0, 5.0, 3.0]
print(convolve(a, b, "same").to_list())   # [1.0, 3.0, 5.0]
print(convolve(a, b, "valid").to_list())  # [3.0, 5.0]
```

---

## Spectral analysis

```python
from rmath.signal import window, rfftfreq, spectrogram, periodogram, welch
from rmath import Vector

signal = Vector([1.0, 0.0, -1.0, 0.0] * 64)

window("hann", 5).to_list()          # [0.0, 0.5, 1.0, 0.5, 0.0]
rfftfreq(8, 8000.0).to_list()        # [0.0, 1000.0, 2000.0, 3000.0, 4000.0]
spectrogram(signal, nfft=64, hop=32).shape   # [7, 33]
freqs, psd = periodogram(signal, fs=8000.0)
freqs, psd = welch(signal, fs=8000.0, nperseg=64)
```

- `window(name, n, periodic=False)`: `rect`, `hann`, `hamming` or `blackman`. Symmetric by default; the functions below use the periodic form.
- `rfftfreq(n, fs=1.0)`: the second argument is the sampling rate. NumPy takes the sample spacing instead.
- `spectrogram(signal, nfft=1024, hop=256, window="hann")`: magnitudes, shape `(frames, nfft // 2 + 1)`. No padding or detrending; a trailing partial frame is dropped.
- `periodogram(signal, fs=1.0, window="hann")` and `welch(signal, fs=1.0, nperseg=256, noverlap=None, window="hann")`: one-sided power spectral density with each segment's mean removed, following SciPy. `periodogram` defaults to Hann here, not SciPy's boxcar. `welch` raises if `nperseg` exceeds the signal length.
