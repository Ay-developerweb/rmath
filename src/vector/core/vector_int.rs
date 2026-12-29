// src/vector/vector_int.rs
// ============================================================================
// 64-bit Signed Integer High-Performance 1D Numeric Vector Container.
//
// Backed by i64 with 32-element inline stack storage and Rayon parallel heap.
// Arithmetic, bitwise operations, reductions, and type conversions.
// ============================================================================

use std::sync::Arc;
use pyo3::prelude::*;
use pyo3::types::PyList;
use rayon::prelude::*;
use numpy::{PyArray1, PyReadonlyArrayDyn};

use super::Vector;
use super::Vector32;

pub(crate) const INLINE_MAX_I64: usize = 32;
pub(crate) const PAR_THRESHOLD_I64: usize = 8_192;

/// Iterator struct for VectorInt
#[pyclass]
pub struct VectorIntIter {
    data: Vec<i64>,
    index: usize,
}

/// Two-tier memory model for 64-bit integer vector.
#[derive(Clone)]
pub enum VectorStorageInt {
    Inline([i64; INLINE_MAX_I64], usize),
    Heap(Arc<Vec<i64>>),
}

#[pyclass(module = "rmath.vector", name = "VectorInt")]
#[derive(Clone)]
pub struct VectorInt {
    pub storage: VectorStorageInt,
}

impl VectorInt {
    pub fn new(data: Vec<i64>) -> Self {
        let n = data.len();
        if n <= INLINE_MAX_I64 {
            let mut arr = [0_i64; INLINE_MAX_I64];
            arr[..n].copy_from_slice(&data);
            VectorInt { storage: VectorStorageInt::Inline(arr, n) }
        } else {
            VectorInt { storage: VectorStorageInt::Heap(Arc::new(data)) }
        }
    }

    pub fn from_slice(s: &[i64]) -> Self {
        let n = s.len();
        if n <= INLINE_MAX_I64 {
            let mut arr = [0_i64; INLINE_MAX_I64];
            arr[..n].copy_from_slice(s);
            VectorInt { storage: VectorStorageInt::Inline(arr, n) }
        } else {
            VectorInt { storage: VectorStorageInt::Heap(Arc::new(s.to_vec())) }
        }
    }

    pub fn zeros_internal(n: usize) -> Self {
        if n <= INLINE_MAX_I64 {
            VectorInt { storage: VectorStorageInt::Inline([0_i64; INLINE_MAX_I64], n) }
        } else {
            VectorInt { storage: VectorStorageInt::Heap(Arc::new(vec![0_i64; n])) }
        }
    }

    pub fn ones_internal(n: usize) -> Self {
        if n <= INLINE_MAX_I64 {
            VectorInt { storage: VectorStorageInt::Inline([1_i64; INLINE_MAX_I64], n) }
        } else {
            VectorInt { storage: VectorStorageInt::Heap(Arc::new(vec![1_i64; n])) }
        }
    }

    pub fn full_internal(n: usize, val: i64) -> Self {
        if n <= INLINE_MAX_I64 {
            VectorInt { storage: VectorStorageInt::Inline([val; INLINE_MAX_I64], n) }
        } else {
            VectorInt { storage: VectorStorageInt::Heap(Arc::new(vec![val; n])) }
        }
    }

    pub fn len_internal(&self) -> usize {
        match &self.storage {
            VectorStorageInt::Inline(_, len) => *len,
            VectorStorageInt::Heap(arc) => arc.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len_internal() == 0
    }

    #[inline(always)]
    pub fn with_slice<R, F: FnOnce(&[i64]) -> R>(&self, f: F) -> R {
        match &self.storage {
            VectorStorageInt::Inline(arr, len) => f(&arr[..*len]),
            VectorStorageInt::Heap(arc) => f(arc.as_slice()),
        }
    }

    #[inline(always)]
    pub fn with_mut_slice<R, F: FnOnce(&mut [i64]) -> R>(&mut self, f: F) -> R {
        match &mut self.storage {
            VectorStorageInt::Inline(arr, len) => f(&mut arr[..*len]),
            VectorStorageInt::Heap(arc) => {
                let vec = Arc::make_mut(arc);
                f(vec.as_mut_slice())
            }
        }
    }

    pub fn map_internal<F: Fn(i64) -> i64>(&self, f: F) -> VectorInt {
        self.with_slice(|s| {
            let out: Vec<i64> = s.iter().map(|&x| f(x)).collect();
            VectorInt::new(out)
        })
    }

    pub fn zip_map_internal<F: Fn(i64, i64) -> i64>(&self, other: &VectorInt, f: F) -> PyResult<VectorInt> {
        let a_len = self.len_internal();
        let b_len = other.len_internal();
        if a_len != b_len {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Length mismatch: {} vs {}", a_len, b_len
            )));
        }
        Ok(self.with_slice(|a| {
            other.with_slice(|b| {
                let out: Vec<i64> = a.iter().zip(b.iter()).map(|(&x, &y)| f(x, y)).collect();
                VectorInt::new(out)
            })
        }))
    }

    pub fn to_list_internal(&self) -> Vec<i64> {
        self.with_slice(|s| s.to_vec())
    }
}

/// Truncate towards zero, rejecting values that `as` would turn into 0 or saturate.
fn float_to_i64(x: f64) -> PyResult<i64> {
    if x.is_nan() {
        return Err(pyo3::exceptions::PyValueError::new_err("cannot convert NaN to int"));
    }
    if !(x >= i64::MIN as f64 && x < i64::MAX as f64) {
        return Err(pyo3::exceptions::PyOverflowError::new_err(format!(
            "{x} is out of range for int64"
        )));
    }
    Ok(x as i64)
}

#[pymethods]
impl VectorInt {
    #[new]
    #[pyo3(signature = (data = None, dtype = None))]
    pub fn py_new(_py: Python<'_>, data: Option<&Bound<'_, PyAny>>, dtype: Option<&str>) -> PyResult<Self> {
        if let Some(dt) = dtype {
            match dt.to_ascii_lowercase().as_str() {
                "int64" | "i64" | "int" => {}
                "int32" | "i32" => {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "dtype='int32' requires VectorInt32 (VectorInt only supports 'int64')",
                    ))
                }
                other => {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "VectorInt only supports dtype='int64', got '{}'",
                        other
                    )))
                }
            }
        }
        let Some(data) = data else {
            return Ok(VectorInt::new(Vec::new()));
        };

        // Fast path 1: existing VectorInt
        if let Ok(vi) = data.extract::<PyRef<VectorInt>>() {
            return Ok(vi.clone());
        }

        // Fast path 2: Python list of ints/floats
        if let Ok(py_list) = data.downcast::<PyList>() {
            let n = py_list.len();
            let mut out = Vec::with_capacity(n);
            for item in py_list.iter() {
                if let Ok(val) = item.extract::<i64>() {
                    out.push(val);
                } else if let Ok(fval) = item.extract::<f64>() {
                    out.push(float_to_i64(fval)?);
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err("Expected int or float sequence"));
                }
            }
            return Ok(VectorInt::new(out));
        }

        // Fast path 3: NumPy i64 array
        if let Ok(np_arr) = crate::np_guard::extract_np::<PyReadonlyArrayDyn<i64>>(&data) {
            if let Ok(slice) = np_arr.as_slice() {
                return Ok(VectorInt::from_slice(slice));
            }
        }

        // Fast path 4: NumPy f64 array (truncate to int)
        if let Ok(np_arr) = crate::np_guard::extract_np::<PyReadonlyArrayDyn<f64>>(&data) {
            if let Ok(slice) = np_arr.as_slice() {
                let int_vec: Vec<i64> =
                    slice.iter().map(|&x| float_to_i64(x)).collect::<PyResult<_>>()?;
                return Ok(VectorInt::new(int_vec));
            }
        }

        // Fallback: generic iterator
        let mut out = Vec::new();
        for item in data.try_iter()? {
            out.push(item?.extract::<i64>()?);
        }
        Ok(VectorInt::new(out))
    }

    // ── Properties ──────────────────────────────────────────────────────────

    #[getter]
    pub fn dtype(&self) -> &str { "int64" }

    #[getter]
    pub fn shape(&self) -> (usize,) { (self.len_internal(),) }

    #[getter]
    pub fn size(&self) -> usize { self.len_internal() }

    #[getter]
    pub fn ndim(&self) -> usize { 1 }

    // ── Static Constructors ─────────────────────────────────────────────────

    #[staticmethod]
    #[pyo3(signature = (n))]
    pub fn zeros(n: usize) -> PyResult<VectorInt> {
        crate::alloc::check_fits::<i64>(n)?;
        Ok(VectorInt::zeros_internal(n))
    }

    #[staticmethod]
    #[pyo3(signature = (n))]
    pub fn ones(n: usize) -> PyResult<VectorInt> {
        crate::alloc::check_fits::<i64>(n)?;
        Ok(VectorInt::ones_internal(n))
    }

    #[staticmethod]
    #[pyo3(signature = (n, val))]
    pub fn full(n: usize, val: i64) -> PyResult<VectorInt> {
        crate::alloc::check_fits::<i64>(n)?;
        Ok(VectorInt::full_internal(n, val))
    }

    #[staticmethod]
    #[pyo3(signature = (start, stop = None, step = None))]
    pub fn range(start: &Bound<'_, PyAny>, stop: Option<&Bound<'_, PyAny>>, step: Option<&Bound<'_, PyAny>>) -> PyResult<VectorInt> {
        let s = start.extract::<i64>()?;
        let e = match &stop {
            Some(x) => x.extract::<i64>()?,
            None => 0,
        };
        let st = match &step {
            Some(x) => x.extract::<i64>()?,
            None => 1,
        };
        if st == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err("step cannot be zero"));
        }
        let (start_val, stop_val) = if stop.is_some() { (s, e) } else { (0, s) };
        let mut out = Vec::new();
        let mut cur = start_val;
        if st > 0 {
            while cur < stop_val { out.push(cur); cur += st; }
        } else {
            while cur > stop_val { out.push(cur); cur += st; }
        }
        Ok(VectorInt::new(out))
    }

    #[staticmethod]
    #[pyo3(signature = (start, stop = None, step = None))]
    pub fn arange(start: &Bound<'_, PyAny>, stop: Option<&Bound<'_, PyAny>>, step: Option<&Bound<'_, PyAny>>) -> PyResult<VectorInt> {
        Self::range(start, stop, step)
    }
























    // ── Iteration (proper) ──────────────────────────────────────────────────

    pub fn __iter__(slf: PyRef<'_, Self>) -> VectorIntIter {
        let data = slf.to_list_internal();
        VectorIntIter { data, index: 0 }
    }

    /// Create a VectorInt from any buffer-protocol compliant Python object.
    #[staticmethod]
    pub fn from_buffer(buffer: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::py_new(buffer.py(), Some(buffer), None)
    }

    /// Arithmetic sum of a range [start, stop) with `step`.
    /// Matches `VectorInt.sum_range(stop)` or `VectorInt.sum_range(start, stop, step)`.
    #[staticmethod]
    #[pyo3(signature = (start_or_stop, stop = None, step = 1.0))]
    pub fn sum_range(start_or_stop: f64, stop: Option<f64>, step: f64) -> f64 {
        let (start, stop) = match stop {
            Some(s) => (start_or_stop, s),
            None    => (0.0, start_or_stop),
        };
        if step == 0.0 { return 0.0; }
        let n = ((stop - start) / step).ceil().max(0.0);
        if n <= 0.0 { return 0.0; }
        let last = start + (n - 1.0) * step;
        (n / 2.0) * (start + last)
    }

}

#[pymethods]
impl VectorIntIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> { slf }

    fn __next__(&mut self) -> Option<i64> {
        if self.index < self.data.len() {
            let val = self.data[self.index];
            self.index += 1;
            Some(val)
        } else {
            None
        }
    }
}
