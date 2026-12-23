//! Window functions, frequency axis and spectral estimators.
//! Conventions follow SciPy (`periodogram`, `welch`: one-sided PSD, mean removed).

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::f64::consts::PI;

use crate::array::core::Array;
use crate::signal::fft::get_real_forward;
use crate::vector::Vector;

/// Total samples (frames * nfft) above which frames are processed in parallel.
const PAR_SAMPLES: usize = 32_768;

fn samples(data: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(v) = data.extract::<PyRef<Vector>>() {
        return Ok(v.with_slice(|s| s.to_vec()));
    }
    data.extract()
}

fn check_fs(fs: f64) -> PyResult<()> {
    if fs.is_finite() && fs > 0.0 {
        Ok(())
    } else {
        Err(PyValueError::new_err("fs must be a positive finite number"))
    }
}

/// `periodic` drops the last point of an (n + 1)-point symmetric window.
fn window_values(name: &str, n: usize, periodic: bool) -> PyResult<Vec<f64>> {
    let (a0, a1, a2) = match name {
        "rect" | "boxcar" | "rectangular" => (1.0, 0.0, 0.0),
        "hann" => (0.5, 0.5, 0.0),
        "hamming" => (0.54, 0.46, 0.0),
        "blackman" => (0.42, 0.5, 0.08),
        _ => {
            return Err(PyValueError::new_err(format!(
                "Unknown window '{}'. Use: rect, hann, hamming, blackman",
                name
            )))
        }
    };
    if n <= 1 {
        return Ok(vec![1.0; n]);
    }
    let span = if periodic { n } else { n - 1 } as f64;
    Ok((0..n)
        .map(|i| {
            let x = 2.0 * PI * i as f64 / span;
            a0 - a1 * x.cos() + a2 * (2.0 * x).cos()
        })
        .collect())
}

fn freqs(n: usize, fs: f64) -> Vec<f64> {
    (0..n / 2 + 1).map(|k| k as f64 * fs / n as f64).collect()
}

/// One-sided spectrum of every frame, flattened to (frames, nfft / 2 + 1).
/// Each value is `|X|`, or `|X|^2` when `power` is set.
fn frame_spectra(
    sig: &[f64],
    win: &[f64],
    hop: usize,
    remove_mean: bool,
    power: bool,
) -> PyResult<(Vec<f64>, usize)> {
    let nfft = win.len();
    let bins = nfft / 2 + 1;
    let frames = (sig.len() - nfft) / hop + 1;
    let len = frames
        .checked_mul(bins)
        .ok_or_else(|| PyValueError::new_err("spectrogram is too large"))?;
    let mut out = vec![0.0; len];
    let plan = get_real_forward(nfft);

    let init = || (plan.make_input_vec(), plan.make_output_vec(), plan.make_scratch_vec());
    let run = |(input, spectrum, scratch): &mut (Vec<f64>, Vec<_>, Vec<_>),
               (i, row): (usize, &mut [f64])|
     -> PyResult<()> {
        let frame = &sig[i * hop..i * hop + nfft];
        let mean = if remove_mean { frame.iter().sum::<f64>() / nfft as f64 } else { 0.0 };
        for ((x, &s), &w) in input.iter_mut().zip(frame).zip(win) {
            *x = (s - mean) * w;
        }
        plan.process_with_scratch(input, spectrum, scratch)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        for (y, c) in row.iter_mut().zip(spectrum.iter()) {
            *y = if power { c.norm_sqr() } else { c.norm() };
        }
        Ok(())
    };

    if frames > 1 && frames.saturating_mul(nfft) >= PAR_SAMPLES {
        out.par_chunks_mut(bins).enumerate().try_for_each_init(init, run)?;
    } else {
        let mut state = init();
        for item in out.chunks_mut(bins).enumerate() {
            run(&mut state, item)?;
        }
    }
    Ok((out, frames))
}

/// Mean of the per-frame power spectral densities.
fn psd(sig: &[f64], win: &[f64], hop: usize, fs: f64) -> PyResult<Vec<f64>> {
    let nfft = win.len();
    let bins = nfft / 2 + 1;
    let (power, frames) = frame_spectra(sig, win, hop, true, true)?;
    let mut mean = vec![0.0; bins];
    for row in power.chunks(bins) {
        for (m, &p) in mean.iter_mut().zip(row) {
            *m += p;
        }
    }
    let scale = 1.0 / (fs * win.iter().map(|w| w * w).sum::<f64>() * frames as f64);
    for (k, m) in mean.iter_mut().enumerate() {
        // Fold in the negative frequencies; DC and Nyquist have no twin.
        let twin = k != 0 && !(nfft % 2 == 0 && k == nfft / 2);
        *m *= if twin { 2.0 * scale } else { scale };
    }
    Ok(mean)
}

/// Window of length `n`: "rect", "hann", "hamming" or "blackman".
///
/// Symmetric by default (filter design). Pass `periodic=True` for spectral analysis.
///
/// Examples:
///     >>> from rmath.signal import window
///     >>> window("hann", 5)
///     Vector([0.0, 0.5, 1.0, 0.5, 0.0])
#[pyfunction]
#[pyo3(signature = (name, n, periodic = false))]
pub fn window(name: &str, n: usize, periodic: bool) -> PyResult<Vector> {
    Ok(Vector::new(window_values(name, n, periodic)?))
}

/// Sample frequencies of the one-sided FFT of length `n` at sampling rate `fs`.
///
/// Note: the second argument is the sampling rate, not NumPy's sample spacing.
#[pyfunction]
#[pyo3(signature = (n, fs = 1.0))]
pub fn rfftfreq(n: usize, fs: f64) -> PyResult<Vector> {
    check_fs(fs)?;
    if n == 0 {
        return Err(PyValueError::new_err("n must be positive"));
    }
    Ok(Vector::new(freqs(n, fs)))
}

/// Magnitude short-time spectrum, shape (frames, nfft // 2 + 1).
///
/// Frames are not padded or detrended; a trailing partial frame is dropped.
#[pyfunction]
#[pyo3(signature = (signal, nfft = 1024, hop = 256, window = "hann"))]
pub fn spectrogram(
    py: Python<'_>,
    signal: &Bound<'_, PyAny>,
    nfft: usize,
    hop: usize,
    window: &str,
) -> PyResult<Array> {
    let sig = samples(signal)?;
    if nfft == 0 || hop == 0 {
        return Err(PyValueError::new_err("nfft and hop must be positive"));
    }
    if nfft > sig.len() {
        return Err(PyValueError::new_err("nfft must not exceed the signal length"));
    }
    let win = window_values(window, nfft, true)?;
    let (data, frames) = py.allow_threads(|| frame_spectra(&sig, &win, hop, false, false))?;
    Ok(Array::from_flat(data, vec![frames, nfft / 2 + 1]))
}

/// Power spectral density of the whole signal: returns (freqs, psd).
#[pyfunction]
#[pyo3(signature = (signal, fs = 1.0, window = "hann"))]
pub fn periodogram(
    py: Python<'_>,
    signal: &Bound<'_, PyAny>,
    fs: f64,
    window: &str,
) -> PyResult<(Vector, Vector)> {
    check_fs(fs)?;
    let sig = samples(signal)?;
    if sig.is_empty() {
        return Err(PyValueError::new_err("Empty signal"));
    }
    let n = sig.len();
    let win = window_values(window, n, true)?;
    let power = py.allow_threads(|| psd(&sig, &win, n, fs))?;
    Ok((Vector::new(freqs(n, fs)), Vector::new(power)))
}

/// Welch's averaged power spectral density: returns (freqs, psd).
///
/// `noverlap` defaults to `nperseg // 2`.
#[pyfunction]
#[pyo3(signature = (signal, fs = 1.0, nperseg = 256, noverlap = None, window = "hann"))]
pub fn welch(
    py: Python<'_>,
    signal: &Bound<'_, PyAny>,
    fs: f64,
    nperseg: usize,
    noverlap: Option<usize>,
    window: &str,
) -> PyResult<(Vector, Vector)> {
    check_fs(fs)?;
    let sig = samples(signal)?;
    if nperseg == 0 || nperseg > sig.len() {
        return Err(PyValueError::new_err(
            "nperseg must be between 1 and the signal length",
        ));
    }
    let noverlap = noverlap.unwrap_or(nperseg / 2);
    if noverlap >= nperseg {
        return Err(PyValueError::new_err("noverlap must be smaller than nperseg"));
    }
    let win = window_values(window, nperseg, true)?;
    let power = py.allow_threads(|| psd(&sig, &win, nperseg - noverlap, fs))?;
    Ok((Vector::new(freqs(nperseg, fs)), Vector::new(power)))
}
