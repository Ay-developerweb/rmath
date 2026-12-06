import csv as csv_mod
import json
import sys

import rmath as rm


def _load_signal(filepath):
    vals = []
    with open(filepath, newline="") as f:
        reader = csv_mod.reader(f)
        for row in reader:
            try:
                vals.append(float(row[0].strip()))
            except (ValueError, IndexError, AttributeError):
                continue
    if not vals:
        sys.exit(f"Error: no numeric signal data in {filepath}")
    return rm.Vector(vals)


def fft_cmd(file, as_json):
    sig = _load_signal(file)
    fft_result = rm.signal.fft(sig)
    mags = fft_result.to_mags()
    n = len(mags)

    if as_json:
        result = [{"index": i, "magnitude": float(mags[i])} for i in range(n // 2)]
        print(json.dumps(result, indent=2))
        return

    print(f"FFT of {n} samples (first {min(20, n // 2)} bins):")
    print(f"{'Bin':>5} {'Magnitude':>12} {'Frequency':>12}")
    half = n // 2
    for i in range(min(20, half)):
        freq = i / n
        print(f"{i:5d} {mags[i]:12.6f} {freq:12.6f}")


def ifft_cmd(file, as_json):
    sig = _load_signal(file)
    fft_result = rm.signal.fft(sig)
    recovered = rm.signal.ifft(fft_result)

    if as_json:
        print(json.dumps({"recovered": [float(recovered[i]) for i in range(len(list(recovered)))]}, indent=2))
        return

    print("Inverse FFT (first 10 samples):")
    n = recovered.shape[0] if hasattr(recovered, 'shape') else len(recovered)
    for i in range(min(10, n)):
        print(f"  {i}: {recovered[i]:.6f}")


def spectrum(file):
    sig = _load_signal(file)
    fft_result = rm.signal.fft(sig)
    mags = fft_result.to_mags()

    print(f"Power Spectrum ({len(mags)} samples):")
    print(f"{'Freq Bin':>10} {'Power':>14}")
    half = len(mags) // 2
    for i in range(min(30, half)):
        power = (mags[i] / half) ** 2
        print(f"{i:10d} {power:14.6f}")
