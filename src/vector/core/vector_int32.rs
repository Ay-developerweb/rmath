// src/vector/core/vector_int32.rs
// ============================================================================
// 32-bit Signed Integer High-Performance 1D Numeric Vector Container.
//
// Backed by i32 with 32-element inline stack storage and Rayon parallel heap.
// Mirrors VectorInt (i64) exactly — same algorithms, same method surface,
// different element width.
// ============================================================================

use std::sync::Arc;
use pyo3::prelude::*;
use pyo3::types::PyList;
use numpy::{PyArray1, PyReadonlyArrayDyn};

pub(crate) const INLINE_MAX_I32: usize = 32;
pub(crate) const PAR_THRESHOLD_I32: usize = 8_192;

/// Iterator struct for VectorInt32
#[pyclass]
pub struct VectorInt32Iter {
    data: Vec<i32>,
    index: usize,
}

/// Two-tier memory model for 32-bit integer vector.
#[derive(Clone)]
pub enum VectorStorageInt32 {
    Inline([i32; INLINE_MAX_I32], usize),
    Heap(Arc<Vec<i32>>),
}

#[pyclass(module = "rmath.vector", name = "VectorInt32")]
#[derive(Clone)]
pub struct VectorInt32 {
    pub storage: VectorStorageInt32,
}

impl VectorInt32 {
    pub fn new(data: Vec<i32>) -> Self {
        let n = data.len();
        if n <= INLINE_MAX_I32 {
            let mut arr = [0_i32; INLINE_MAX_I32];
            arr[..n].copy_from_slice(&data);
            VectorInt32 { storage: VectorStorageInt32::Inline(arr, n) }
        } else {
            VectorInt32 { storage: VectorStorageInt32::Heap(Arc::new(data)) }
        }
    }

    pub fn from_slice(s: &[i32]) -> Self {
        let n = s.len();
        if n <= INLINE_MAX_I32 {
            let mut arr = [0_i32; INLINE_MAX_I32];
            arr[..n].copy_from_slice(s);
            VectorInt32 { storage: VectorStorageInt32::Inline(arr, n) }
        } else {
            VectorInt32 { storage: VectorStorageInt32::Heap(Arc::new(s.to_vec())) }
        }
    }

    pub fn zeros_internal(n: usize) -> Self {
        if n <= INLINE_MAX_I32 {
            VectorInt32 { storage: VectorStorageInt32::Inline([0_i32; INLINE_MAX_I32], n) }
        } else {
            VectorInt32 { storage: VectorStorageInt32::Heap(Arc::new(vec![0_i32; n])) }
        }
    }

    pub fn ones_internal(n: usize) -> Self {
        if n <= INLINE_MAX_I32 {
            VectorInt32 { storage: VectorStorageInt32::Inline([1_i32; INLINE_MAX_I32], n) }
        } else {
            VectorInt32 { storage: VectorStorageInt32::Heap(Arc::new(vec![1_i32; n])) }
        }
    }

    pub fn full_internal(n: usize, val: i32) -> Self {
        if n <= INLINE_MAX_I32 {
            VectorInt32 { storage: VectorStorageInt32::Inline([val; INLINE_MAX_I32], n) }
        } else {
            VectorInt32 { storage: VectorStorageInt32::Heap(Arc::new(vec![val; n])) }
        }
    }

    pub fn len_internal(&self) -> usize {
        match &self.storage {
            VectorStorageInt32::Inline(_, len) => *len,
            VectorStorageInt32::Heap(arc) => arc.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len_internal() == 0
    }

    #[inline(always)]
    pub fn with_slice<R, F: FnOnce(&[i32]) -> R>(&self, f: F) -> R {
        match &self.storage {
            VectorStorageInt32::Inline(arr, len) => f(&arr[..*len]),
            VectorStorageInt32::Heap(arc) => f(arc.as_slice()),
        }
    }

    #[inline(always)]
    pub fn with_mut_slice<R, F: FnOnce(&mut [i32]) -> R>(&mut self, f: F) -> R {
        match &mut self.storage {
            VectorStorageInt32::Inline(arr, len) => f(&mut arr[..*len]),
            VectorStorageInt32::Heap(arc) => {
                let vec = Arc::make_mut(arc);
                f(vec.as_mut_slice())
            }
        }
    }

    pub fn map_internal<F: Fn(i32) -> i32>(&self, f: F) -> VectorInt32 {
        self.with_slice(|s| {
            let out: Vec<i32> = s.iter().map(|&x| f(x)).collect();
            VectorInt32::new(out)
        })
    }

    pub fn zip_map_internal<F: Fn(i32, i32) -> i32>(&self, other: &VectorInt32, f: F) -> PyResult<VectorInt32> {
        let a_len = self.len_internal();
        let b_len = other.len_internal();
        if a_len != b_len {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Length mismatch: {} vs {}", a_len, b_len
            )));
        }
        Ok(self.with_slice(|a| {
            other.with_slice(|b| {
                let out: Vec<i32> = a.iter().zip(b.iter()).map(|(&x, &y)| f(x, y)).collect();
                VectorInt32::new(out)
            })
        }))
    }

    pub fn to_list_internal(&self) -> Vec<i32> {
        self.with_slice(|s| s.to_vec())
    }

    /// Widen to int64 storage (identity for i64 semantics, O(n) for i32).
    pub fn to_i64(&self) -> super::VectorInt {
        self.with_slice(|s| {
            let out: Vec<i64> = s.iter().map(|&x| x as i64).collect();
            super::VectorInt::new(out)
        })
    }
}

#[pymethods]
impl VectorInt32 {
    #[new]
    #[pyo3(signature = (data = None, dtype = None))]
    pub fn py_new(_py: Python<'_>, data: Option<&Bound<'_, PyAny>>, dtype: Option<&str>) -> PyResult<Self> {
        if let Some(dt) = dtype {
            match dt.to_ascii_lowercase().as_str() {
                "int32" | "i32" => {}
                other => {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "VectorInt32 only supports dtype='int32', got '{}'",
                        other
                    )))
                }
            }
        }
        let Some(data) = data else {
            return Ok(VectorInt32::new(Vec::new()));
        };

        // Fast path 1: existing VectorInt32
        if let Ok(vi) = data.extract::<PyRef<VectorInt32>>() {
            return Ok(vi.clone());
        }

        // Fast path 2: Python list of ints/floats (range-checked to i32)
        if let Ok(py_list) = data.downcast::<PyList>() {
            let n = py_list.len();
            let mut out = Vec::with_capacity(n);
            for item in py_list.iter() {
                if let Ok(val) = item.extract::<i32>() {
                    out.push(val);
                } else if let Ok(val64) = item.extract::<i64>() {
                    return Err(pyo3::exceptions::PyOverflowError::new_err(format!(
                        "int {} out of range for int32", val64
                    )));
                } else if let Ok(fval) = item.extract::<f64>() {
                    out.push(fval as i32);
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err("Expected int or float sequence"));
                }
            }
            return Ok(VectorInt32::new(out));
        }

        // Fast path 3: NumPy i32 array (native)
        if let Ok(np_arr) = crate::np_guard::extract_np::<PyReadonlyArrayDyn<i32>>(&data) {
            if let Ok(slice) = np_arr.as_slice() {
                return Ok(VectorInt32::from_slice(slice));
            }
        }

        // Fast path 4: NumPy i64 array (narrow, range-checked)
        if let Ok(np_arr) = crate::np_guard::extract_np::<PyReadonlyArrayDyn<i64>>(&data) {
            if let Ok(slice) = np_arr.as_slice() {
                let mut out = Vec::with_capacity(slice.len());
                for &x in slice {
                    out.push(i32::try_from(x).map_err(|_| {
                        pyo3::exceptions::PyOverflowError::new_err(format!(
                            "int {} out of range for int32", x
                        ))
                    })?);
                }
                return Ok(VectorInt32::new(out));
            }
        }

        // Fast path 5: NumPy f64 array (truncate to int)
        if let Ok(np_arr) = crate::np_guard::extract_np::<PyReadonlyArrayDyn<f64>>(&data) {
            if let Ok(slice) = np_arr.as_slice() {
                let int_vec: Vec<i32> = slice.iter().map(|&x| x as i32).collect();
                return Ok(VectorInt32::new(int_vec));
            }
        }

        // Fallback: generic iterator
        let mut out = Vec::new();
        for item in data.try_iter()? {
            let it = item?;
            if let Ok(val) = it.extract::<i32>() {
                out.push(val);
            } else if let Ok(val64) = it.extract::<i64>() {
                return Err(pyo3::exceptions::PyOverflowError::new_err(format!(
                    "int {} out of range for int32", val64
                )));
            } else {
                out.push(it.extract::<f64>()? as i32);
            }
        }
        Ok(VectorInt32::new(out))
    }

    // ── Properties ──────────────────────────────────────────────────────────

    #[getter]
    pub fn dtype(&self) -> &str { "int32" }

    #[getter]
    pub fn shape(&self) -> (usize,) { (self.len_internal(),) }

    #[getter]
    pub fn size(&self) -> usize { self.len_internal() }

    #[getter]
    pub fn ndim(&self) -> usize { 1 }

    // ── Static Constructors ─────────────────────────────────────────────────

    #[staticmethod]
    #[pyo3(signature = (n))]
    pub fn zeros(n: usize) -> PyResult<VectorInt32> {
        crate::alloc::check_fits::<i32>(n)?;
        Ok(VectorInt32::zeros_internal(n))
    }

    #[staticmethod]
    #[pyo3(signature = (n))]
    pub fn ones(n: usize) -> PyResult<VectorInt32> {
        crate::alloc::check_fits::<i32>(n)?;
        Ok(VectorInt32::ones_internal(n))
    }

    #[staticmethod]
    #[pyo3(signature = (n, val))]
    pub fn full(n: usize, val: i32) -> PyResult<VectorInt32> {
        crate::alloc::check_fits::<i32>(n)?;
        Ok(VectorInt32::full_internal(n, val))
    }

    #[staticmethod]
    #[pyo3(signature = (start, stop = None, step = None))]
    pub fn range(start: &Bound<'_, PyAny>, stop: Option<&Bound<'_, PyAny>>, step: Option<&Bound<'_, PyAny>>) -> PyResult<VectorInt32> {
        let s = start.extract::<i32>()?;
        let e = match &stop {
            Some(x) => x.extract::<i32>()?,
            None => 0,
        };
        let st = match &step {
            Some(x) => x.extract::<i32>()?,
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
        Ok(VectorInt32::new(out))
    }

    #[staticmethod]
    #[pyo3(signature = (start, stop = None, step = None))]
    pub fn arange(start: &Bound<'_, PyAny>, stop: Option<&Bound<'_, PyAny>>, step: Option<&Bound<'_, PyAny>>) -> PyResult<VectorInt32> {
        Self::range(start, stop, step)
    }

    // ── Iteration (proper) ──────────────────────────────────────────────────

    pub fn __iter__(slf: PyRef<'_, Self>) -> VectorInt32Iter {
        let data = slf.to_list_internal();
        VectorInt32Iter { data, index: 0 }
    }

    /// Create a VectorInt32 from any buffer-protocol compliant Python object.
    #[staticmethod]
    pub fn from_buffer(buffer: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::py_new(buffer.py(), Some(buffer), None)
    }

    /// Arithmetic sum of a range [start, stop) with `step`.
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
impl VectorInt32Iter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> { slf }

    fn __next__(&mut self) -> Option<i32> {
        if self.index < self.data.len() {
            let val = self.data[self.index];
            self.index += 1;
            Some(val)
        } else {
            None
        }
    }
}
