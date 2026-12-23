//! NumPy is an optional dependency. Touching the `numpy` crate's API without NumPy installed
//! panics inside the crate; these helpers check for the module first and return a normal
//! Python error instead.
use pyo3::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

static NUMPY_OK: AtomicBool = AtomicBool::new(false);

/// True when `import numpy` works (only a positive answer is cached, so installing NumPy
/// while the process runs is picked up).
pub fn numpy_available(py: Python<'_>) -> bool {
    if NUMPY_OK.load(Ordering::Relaxed) {
        return true;
    }
    let ok = py.import("numpy").is_ok();
    if ok {
        NUMPY_OK.store(true, Ordering::Relaxed);
    }
    ok
}

pub fn require_numpy(py: Python<'_>) -> PyResult<()> {
    if numpy_available(py) {
        Ok(())
    } else {
        Err(pyo3::exceptions::PyImportError::new_err(
            "this operation needs NumPy, which is not installed: pip install numpy",
        ))
    }
}

/// `obj.extract::<T>()` for NumPy array types: an `Err` (not a panic) when NumPy is missing.
pub fn extract_np<'py, T: FromPyObject<'py>>(obj: &Bound<'py, PyAny>) -> PyResult<T> {
    require_numpy(obj.py())?;
    obj.extract::<T>()
}
