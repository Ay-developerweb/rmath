// src/array/aliases.rs
// Alternate names for existing Array methods (numpy-style synonyms).
// Users should never need to memorize one canonical spelling.

use pyo3::prelude::*;
use super::Array;

#[pymethods]
impl Array {
    /// Alias of `variance` (numpy-style name).
    #[pyo3(signature = (axis = None, keepdims = false))]
    pub fn var<'py>(&self, py: Python<'py>, axis: Option<isize>, keepdims: bool) -> PyResult<Bound<'py, PyAny>> {
        self.variance(py, axis, keepdims)
    }

    /// Alias of `signum`.
    pub fn sign(&self) -> Self {
        self.signum()
    }

    /// Alias of `recip`.
    pub fn reciprocal(&self) -> Self {
        self.recip()
    }

    /// Alias of `abs`.
    pub fn absolute(&self) -> Self {
        self.abs()
    }

    /// Full transpose: reverses all axes (numpy `.T` rule). Zero-copy view.
    #[getter]
    #[pyo3(name = "T")]
    pub fn get_t(&self) -> Self {
        self.transpose_full_internal()
    }
}
