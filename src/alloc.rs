//! Size checks done before large buffers are built, so that a request that
//! cannot be met raises a Python exception instead of aborting the process.

use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;

/// Buffers up to this many elements are not worth probing.
const PROBE_ABOVE: usize = 1 << 20;

/// No single buffer may exceed 4 TiB. Some systems, macOS among them, grant far
/// larger reservations than they can back, so the probe alone is not enough.
const MAX_BYTES: u64 = 1 << 42;

fn out_of_memory(n: usize) -> PyErr {
    PyMemoryError::new_err(format!("cannot allocate {} elements", n))
}

/// Raise `MemoryError` if `n` elements of `T` cannot be allocated.
pub(crate) fn check_fits<T>(n: usize) -> PyResult<()> {
    if (n as u64).saturating_mul(std::mem::size_of::<T>() as u64) > MAX_BYTES {
        return Err(out_of_memory(n));
    }
    if n > PROBE_ABOVE {
        let mut probe: Vec<T> = Vec::new();
        probe.try_reserve_exact(n).map_err(|_| out_of_memory(n))?;
        // Stops the optimiser from removing the unused allocation.
        std::hint::black_box(probe.as_ptr());
    }
    Ok(())
}

/// Number of elements in `shape`, checked for overflow and for fitting in memory.
pub(crate) fn checked_len(shape: &[usize]) -> PyResult<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    let n = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| PyValueError::new_err(format!("shape {:?} is too large", shape)))?;
    check_fits::<f64>(n)?;
    Ok(n)
}

/// `check_fits` for `Vector`, which also has a fixed upper size.
pub(crate) fn check_vector_len(n: usize) -> PyResult<()> {
    if n > crate::vector::core::SAFE_ALLOC_LIMIT {
        return Err(out_of_memory(n));
    }
    check_fits::<f64>(n)
}
