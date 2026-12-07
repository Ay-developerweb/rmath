use pyo3::prelude::*;
use crate::vector::Vector;
use crate::signal::fft::{get_real_forward, get_real_inverse};

/// Return the smallest 2/3/5-smooth length greater than or equal to min_len.
/// These FFT lengths avoid the excess zero-padding of always rounding to a
/// power of two while remaining efficient for mixed-radix transforms.
fn next_fast_len(min_len: usize) -> usize {
    let mut candidate = min_len.max(1);
    loop {
        let mut remaining = candidate;
        for factor in [2, 3, 5] {
            while remaining % factor == 0 {
                remaining /= factor;
            }
        }
        if remaining == 1 {
            return candidate;
        }
        candidate = candidate.checked_add(1).expect("FFT length overflow");
    }
}

/// Perform 1D convolution of two vectors using real-input FFTs.
///
/// The public mode semantics are preserved: 'same' returns the signal length,
/// and 'valid' is empty when the signal is shorter than the kernel.
///
/// Examples:
///     >>> from rmath.vector import Vector
///     >>> from rmath.signal import convolve
///     >>> s = Vector([1, 2, 3])
///     >>> k = Vector([0, 1, 0])
///     >>> convolve(s, k, 'full')
///     Vector([0, 1, 2, 3, 0])
#[pyfunction]
pub fn convolve(_py: Python<'_>, signal: &Vector, kernel: &Vector, mode: &str) -> PyResult<Vector> {
    signal.with_slice(|s| kernel.with_slice(|k| {
        let n = s.len();
        let m = k.len();
        if n == 0 || m == 0 {
            return Ok(Vector::new(vec![]));
        }

        let out_len = n + m - 1;
        let n_fft = next_fast_len(out_len);

        let forward = get_real_forward(n_fft);
        let mut signal_input = vec![0.0; n_fft];
        signal_input[..n].copy_from_slice(s);
        let mut signal_spectrum = forward.make_output_vec();
        forward.process(&mut signal_input, &mut signal_spectrum)
            .map_err(|err| pyo3::exceptions::PyRuntimeError::new_err(err.to_string()))?;

        let mut kernel_input = vec![0.0; n_fft];
        kernel_input[..m].copy_from_slice(k);
        let mut kernel_spectrum = forward.make_output_vec();
        forward.process(&mut kernel_input, &mut kernel_spectrum)
            .map_err(|err| pyo3::exceptions::PyRuntimeError::new_err(err.to_string()))?;

        for (signal_bin, kernel_bin) in signal_spectrum.iter_mut().zip(kernel_spectrum.iter()) {
            *signal_bin *= *kernel_bin;
        }

        let inverse = get_real_inverse(n_fft);
        let mut full_res = inverse.make_output_vec();
        inverse.process(&mut signal_spectrum, &mut full_res)
            .map_err(|err| pyo3::exceptions::PyRuntimeError::new_err(err.to_string()))?;

        // realfft's inverse is unnormalized; scale to match linear convolution.
        let scale = 1.0 / n_fft as f64;
        full_res.truncate(out_len);
        for value in &mut full_res {
            *value *= scale;
        }

        match mode {
            "full" => Ok(Vector::new(full_res)),
            "same" => {
                let start = (m - 1) / 2;
                Ok(Vector::new(full_res[start..start + n].to_vec()))
            },
            "valid" => {
                if n < m {
                    return Ok(Vector::new(vec![]));
                }
                let start = m - 1;
                let len = n - m + 1;
                Ok(Vector::new(full_res[start..start + len].to_vec()))
            },
            _ => Err(pyo3::exceptions::PyValueError::new_err("Invalid mode")),
        }
    }))
}
