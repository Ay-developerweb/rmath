use pyo3::prelude::*;
use crate::vector::{Vector, complex::ComplexVector};
use num_complex::Complex64;
use rustfft::{FftPlanner, Fft};
use realfft::{RealFftPlanner, RealToComplex, ComplexToReal};
use std::sync::{Arc, Mutex, OnceLock};
use std::collections::HashMap;

type FftCache = Mutex<HashMap<(usize, bool), Arc<dyn Fft<f64>>>>;
static PLANNER: OnceLock<Mutex<FftPlanner<f64>>> = OnceLock::new();
static CACHE: OnceLock<FftCache> = OnceLock::new();
static REAL_PLANNER: OnceLock<Mutex<RealFftPlanner<f64>>> = OnceLock::new();

fn get_fft(n: usize, inverse: bool) -> Arc<dyn Fft<f64>> {
    let mut cache = CACHE.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap();
    if let Some(fft) = cache.get(&(n, inverse)) {
        return Arc::clone(fft);
    }
    let mut planner = PLANNER.get_or_init(|| Mutex::new(FftPlanner::new())).lock().unwrap();
    let fft = if inverse { planner.plan_fft_inverse(n) } else { planner.plan_fft_forward(n) };
    cache.insert((n, inverse), Arc::clone(&fft));
    fft
}

pub(crate) fn get_real_forward(n: usize) -> Arc<dyn RealToComplex<f64>> {
    REAL_PLANNER.get_or_init(|| Mutex::new(RealFftPlanner::new())).lock().unwrap().plan_fft_forward(n)
}

pub(crate) fn get_real_inverse(n: usize) -> Arc<dyn ComplexToReal<f64>> {
    REAL_PLANNER.get_or_init(|| Mutex::new(RealFftPlanner::new())).lock().unwrap().plan_fft_inverse(n)
}

/// Internal FFT kernel – zero FFI overhead
pub fn fft_internal(data: &[f64], n_fft: usize) -> Vec<Complex64> {
    let mut buffer = vec![Complex64::new(0.0, 0.0); n_fft];
    for (i, &x) in data.iter().enumerate() {
        buffer[i] = Complex64::new(x, 0.0);
    }
    let fft = get_fft(n_fft, false);
    fft.process(&mut buffer);
    buffer
}

/// Internal IFFT kernel – zero FFI overhead
pub fn ifft_internal(mut data: Vec<Complex64>) -> Vec<f64> {
    let n = data.len();
    let fft = get_fft(n, true);
    fft.process(&mut data);
    data.iter().map(|c| c.re / n as f64).collect()
}

/// Compute the one-dimensional Fast Fourier Transform (FFT).
///
/// Returns a `ComplexVector` containing the frequency domain representation.
/// Uses a cached global planner for maximum performance.
///
/// Examples:
///     >>> from rmath.vector import Vector
///     >>> from rmath.signal import fft
///     >>> sig = Vector([1, 0, 1, 0])
///     >>> res = fft(sig)
///     >>> len(res)
///     4
#[pyfunction]
pub fn fft(data_any: Bound<'_, PyAny>) -> PyResult<ComplexVector> {
    let v = if let Ok(v_ref) = data_any.extract::<PyRef<Vector>>() { v_ref.clone() }
    else { let list: Vec<f64> = data_any.extract()?; Vector::new(list) };

    let n = v.len_internal();
    if n == 0 { return Err(pyo3::exceptions::PyValueError::new_err("Empty signal")); }

    let buffer = v.with_slice(|slice| fft_internal(slice, n));
    Ok(ComplexVector { data: buffer })
}

/// Compute the inverse Fast Fourier Transform (IFFT).
///
/// Returns a real-valued `Vector` representing the time-domain signal.
///
/// Examples:
///     >>> from rmath.signal import fft, ifft
///     >>> sig = [1.0, 0.0, 1.0, 0.0]
///     >>> ifft(fft(sig))
///     Vector([1.0, 0.0, 1.0, 0.0])
#[pyfunction]
pub fn ifft(cv: &ComplexVector) -> PyResult<Vector> {
    let res = ifft_internal(cv.data.clone());
    Ok(Vector::new(res))
}

/// Compute the FFT and return both magnitude and phase components.
///
/// Returns a tuple of (Magnitudes, Phases) as real-valued Vectors.
///
/// Examples:
///     >>> from rmath.signal import fft_styled
///     >>> mags, phases = fft_styled([1, 0, 1, 0])
#[pyfunction]
pub fn fft_styled(data_any: Bound<'_, PyAny>) -> PyResult<(Vector, Vector)> {
    let cv = fft(data_any)?;
    Ok((cv.to_mags(), cv.to_phases()))
}

/// Real-input FFT – returns magnitudes for the non-negative frequency bins.
///
/// For a signal of length N, returns N/2 + 1 bins. The real FFT computes only
/// the non-redundant half-spectrum rather than a full complex transform.
///
/// Examples:
///     >>> from rmath.signal import rfft
///     >>> spectrum = rfft([1, 0, 1, 0, 1, 0, 1, 0])
///     >>> len(spectrum)
///     5
#[pyfunction]
pub fn rfft(data_any: Bound<'_, PyAny>) -> PyResult<Vector> {
    let v = if let Ok(v_ref) = data_any.extract::<PyRef<Vector>>() { v_ref.clone() }
    else { let list: Vec<f64> = data_any.extract()?; Vector::new(list) };

    let n = v.len_internal();
    if n == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("Empty signal"));
    }

    let plan = get_real_forward(n);
    let mut input = v.with_slice(|slice| slice.to_vec());
    let mut spectrum = plan.make_output_vec();
    plan.process(&mut input, &mut spectrum)
        .map_err(|err| pyo3::exceptions::PyRuntimeError::new_err(err.to_string()))?;

    Ok(Vector::new(spectrum.iter().map(|bin| bin.norm()).collect()))
}
