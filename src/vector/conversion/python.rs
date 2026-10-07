//! Python-side conversion: repr, string conversion, equality, callbacks.

use pyo3::prelude::*;
use pyo3::types::PyList;
use std::sync::Arc;

use crate::array::Array;
use crate::vector::core::Vector;
use crate::vector::core::float_list_from;
use crate::vector::core::{INLINE_MAX, SAFE_ALLOC_LIMIT, VectorStorage};

#[pymethods]
impl Vector {
    // -----------------------------------------------------------------------
    // Functional ops (Python callbacks)
    // -----------------------------------------------------------------------

    /// Apply a Python callable elementwise: ``out[i] = f(self[i])``.
    ///
    /// Slower than native kernels (re-enters Python per element) but flexible;
    /// intended for small/medium vectors and ad-hoc transforms.
    pub fn map(&self, _py: Python<'_>, f: &Bound<'_, PyAny>) -> PyResult<Vector> {
        let data: Vec<f64> = self.with_slice(|sl| sl.to_vec());
        let mut out = Vec::with_capacity(data.len());
        for &x in &data {
            out.push(f.call1((x,))?.extract::<f64>()?);
        }
        Ok(Vector::from_arc(Arc::new(out)))
    }

    /// Apply a binary Python callable pairwise: ``out[i] = f(a[i], b[i])``.
    ///
    /// Accepts a Vector or any float sequence as ``other``. Raises
    /// ``ValueError`` on length mismatch.
    pub fn zip_map(
        &self,
        _py: Python<'_>,
        other: &Bound<'_, PyAny>,
        f: &Bound<'_, PyAny>,
    ) -> PyResult<Vector> {
        let b: Vec<f64> = if let Ok(v) = other.extract::<PyRef<Vector>>() {
            v.with_slice(|sl| sl.to_vec())
        } else if let Ok(seq) = other.extract::<Vec<f64>>() {
            seq
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "Expected Vector or Sequence[float]",
            ));
        };
        let a: Vec<f64> = self.with_slice(|sl| sl.to_vec());
        if a.len() != b.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Vectors must have the same length: {} vs {}",
                a.len(),
                b.len()
            )));
        }
        let mut out = Vec::with_capacity(a.len());
        for i in 0..a.len() {
            out.push(f.call1((a[i], b[i]))?.extract::<f64>()?);
        }
        Ok(Vector::from_arc(Arc::new(out)))
    }

}

#[pymethods]
impl Vector {
    // -----------------------------------------------------------------------
    // Equality
    // -----------------------------------------------------------------------

    /// Elementwise equality → Python list of bool.
    pub fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
        if let Ok(s) = other.extract::<f64>() {
            return Ok(self.with_slice(|sl| sl.iter().map(|&x| x == s).collect()));
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            let n = self.len_internal();
            if n != v.len_internal() {
                return Err(pyo3::exceptions::PyValueError::new_err("length mismatch"));
            }
            return Ok(self.with_slice(|s1| {
                v.with_slice(|s2| s1.iter().zip(s2.iter()).map(|(a, b)| a == b).collect())
            }));
        }
        // Duck-typed sequence branch (plain Python lists/tuples), matching the
        // extract_to_vector chain used across the functional API.
        if let Ok(seq) = other.extract::<Vec<f64>>() {
            let n = self.len_internal();
            if n != seq.len() {
                return Err(pyo3::exceptions::PyValueError::new_err("length mismatch"));
            }
            return Ok(self.with_slice(|s1| {
                s1.iter().zip(seq.iter()).map(|(a, b)| a == b).collect()
            }));
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "Expected float or Vector",
        ))
    }

}

#[pymethods]
impl Vector {
    // -----------------------------------------------------------------------
    // Conversion
    // -----------------------------------------------------------------------

    /// Convert Vector elements to a Python list.
    pub fn to_list<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        self.with_slice(|s| float_list_from(py, s))
    }
    /// Alias for `to_list()`.
    pub fn tolist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        self.to_list(py)
    }

    /// Create a zero-copy LazyPipeline from this Vector.
    ///
    /// Useful for chaining multiple operations without intermediate allocations.
    pub fn lazy(&self) -> crate::scalar::LazyPipeline {
        match &self.storage {
            VectorStorage::Heap(arc) => crate::scalar::from_shared_buffer(Arc::clone(arc)),
            VectorStorage::Inline(arr, n) => {
                crate::scalar::from_shared_buffer(Arc::new(arr[..*n].to_vec()))
            }
            VectorStorage::VirtualRange { start, step, count } => {
                if *count > SAFE_ALLOC_LIMIT {
                    panic!("MEMORY PROTECTION: Refusing to create lazy pipeline for range of {} elements (~{} GB).", 
                           count, (*count * 8) / 1_000_000_000);
                }
                let data: Vec<f64> = (0..*count).map(|i| start + i as f64 * step).collect();
                crate::scalar::from_shared_buffer(Arc::new(data))
            }
            VectorStorage::Projected { mapping, count } => {
                if *count > SAFE_ALLOC_LIMIT {
                    panic!("MEMORY PROTECTION: Refusing to create lazy pipeline for projected vector of {} elements (~{} GB).", 
                           count, (*count * 8) / 1_000_000_000);
                }
                let data: Vec<f64> = (0..*count).map(|i| mapping(i)).collect();
                crate::scalar::from_shared_buffer(Arc::new(data))
            }
        }
    }

    /// Consume this Vector into an Array without copying data (zero-copy for Heap sole owner).
    ///
    /// If the Vector's storage is Heap with sole ownership (`Arc::strong_count == 1`),
    /// the buffer is moved directly into the new Array. Otherwise, data is copied.
    ///
    /// After this call, the Vector becomes empty (shape [0]).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector.range(1_000_000)
    ///     >>> a = v.into_array()
    ///     >>> a.shape
    ///     [1000000]
    pub fn into_array(&mut self) -> Array {
        let data = match std::mem::replace(
            &mut self.storage,
            VectorStorage::Inline([0.0; INLINE_MAX], 0),
        ) {
            VectorStorage::Heap(arc) => match Arc::try_unwrap(arc) {
                Ok(vec) => vec,
                Err(arc) => arc.to_vec(),
            },
            VectorStorage::Inline(arr, n) => arr[..n].to_vec(),
            VectorStorage::VirtualRange { start, step, count } => {
                (0..count).map(|i| start + i as f64 * step).collect()
            }
            VectorStorage::Projected { mapping, count } => {
                (0..count).map(|i| mapping(i)).collect()
            }
        };
        let n = data.len();
        Array::from_flat(data, vec![n])
    }

    /// Internal: copy data to Vec (for benchmarking).
    pub fn copy_to_vec(&self) -> Vec<f64> {
        self.with_slice(|s| s.to_vec())
    }

}
