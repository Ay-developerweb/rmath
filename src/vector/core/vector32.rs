// src/vector/vector32.rs
// ============================================================================
// Single-Precision (f32) High-Performance 1D Numeric Vector Container.
//
// Optimized for 8-lane AVX2 SIMD vectorization and 2x memory throughput.
// Features 64-element zero-allocation inline stack storage and Rayon parallel heap.
// Full 1:1 API feature parity with 64-bit Vector.
// ============================================================================

use std::sync::Arc;
use pyo3::prelude::*;
use pyo3::types::PyList;
use rayon::prelude::*;
use numpy::{PyArray1, PyReadonlyArrayDyn};

use crate::vector::kernels;
use super::Vector;

pub(crate) const INLINE_MAX_F32: usize = 64;
pub(crate) const PAR_THRESHOLD_F32: usize = 16_384;

/// Fast bit-level transformation converting f32 into sortable u32 with total IEEE-754 ordering.
#[inline(always)]
pub fn f32_to_sortable_u32(val: f32) -> u32 {
    let bits = val.to_bits();
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

/// Iterator struct for Vector32
#[pyclass]
pub struct Vector32Iter {
    data: Vec<f32>,
    index: usize,
}

/// Two-tier memory model for 32-bit float vector.
#[derive(Clone)]
pub enum VectorStorage32 {
    Inline([f32; INLINE_MAX_F32], usize),
    Heap(Arc<Vec<f32>>),
}

#[pyclass(module = "rmath.vector", name = "Vector32")]
#[derive(Clone)]
pub struct Vector32 {
    pub storage: VectorStorage32,
}

impl Vector32 {
    pub fn new(data: Vec<f32>) -> Self {
        let n = data.len();
        if n <= INLINE_MAX_F32 {
            let mut arr = [0.0_f32; INLINE_MAX_F32];
            arr[..n].copy_from_slice(&data);
            Vector32 {
                storage: VectorStorage32::Inline(arr, n),
            }
        } else {
            Vector32 {
                storage: VectorStorage32::Heap(Arc::new(data)),
            }
        }
    }

    pub fn from_slice(s: &[f32]) -> Self {
        let n = s.len();
        if n <= INLINE_MAX_F32 {
            let mut arr = [0.0_f32; INLINE_MAX_F32];
            arr[..n].copy_from_slice(s);
            Vector32 {
                storage: VectorStorage32::Inline(arr, n),
            }
        } else {
            Vector32 {
                storage: VectorStorage32::Heap(Arc::new(s.to_vec())),
            }
        }
    }

    pub fn zeros_internal(n: usize) -> Self {
        if n <= INLINE_MAX_F32 {
            Vector32 {
                storage: VectorStorage32::Inline([0.0_f32; INLINE_MAX_F32], n),
            }
        } else {
            Vector32 {
                storage: VectorStorage32::Heap(Arc::new(vec![0.0_f32; n])),
            }
        }
    }

    pub fn full_internal(n: usize, val: f32) -> Self {
        if n <= INLINE_MAX_F32 {
            Vector32 {
                storage: VectorStorage32::Inline([val; INLINE_MAX_F32], n),
            }
        } else {
            Vector32 {
                storage: VectorStorage32::Heap(Arc::new(vec![val; n])),
            }
        }
    }

    #[inline(always)]
    pub fn len_internal(&self) -> usize {
        match &self.storage {
            VectorStorage32::Inline(_, len) => *len,
            VectorStorage32::Heap(arc) => arc.len(),
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len_internal() == 0
    }

    #[inline(always)]
    pub fn with_slice<R, F: FnOnce(&[f32]) -> R>(&self, f: F) -> R {
        match &self.storage {
            VectorStorage32::Inline(arr, len) => f(&arr[..*len]),
            VectorStorage32::Heap(arc) => f(arc.as_slice()),
        }
    }

    #[inline(always)]
    pub fn with_mut_slice<R, F: FnOnce(&mut [f32]) -> R>(&mut self, f: F) -> R {
        match &mut self.storage {
            VectorStorage32::Inline(arr, len) => f(&mut arr[..*len]),
            VectorStorage32::Heap(arc) => {
                let vec = Arc::make_mut(arc);
                f(vec.as_mut_slice())
            }
        }
    }

    pub fn map_internal<F: Fn(f32) -> f32 + Sync + Send>(&self, f: F) -> Self {
        let n = self.len_internal();
        self.with_slice(|s| {
            if n >= PAR_THRESHOLD_F32 {
                let num_threads = rayon::current_num_threads();
                let chunk_size = (n + num_threads - 1) / num_threads;
                let chunks: Vec<Vec<f32>> = s.par_chunks(chunk_size.max(1))
                    .map(|sc| {
                        let len = sc.len();
                        let mut chunk_out: Vec<f32> = Vec::with_capacity(len);
                        let dp: *mut f32 = chunk_out.as_mut_ptr();
                        let sp = sc.as_ptr();
                        let mut i = 0;
                        while i + 8 <= len {
                            unsafe {
                                *dp.add(i) = f(*sp.add(i));
                                *dp.add(i + 1) = f(*sp.add(i + 1));
                                *dp.add(i + 2) = f(*sp.add(i + 2));
                                *dp.add(i + 3) = f(*sp.add(i + 3));
                                *dp.add(i + 4) = f(*sp.add(i + 4));
                                *dp.add(i + 5) = f(*sp.add(i + 5));
                                *dp.add(i + 6) = f(*sp.add(i + 6));
                                *dp.add(i + 7) = f(*sp.add(i + 7));
                            }
                            i += 8;
                        }
                        while i < len {
                            unsafe { *dp.add(i) = f(*sp.add(i)); }
                            i += 1;
                        }
                        unsafe { chunk_out.set_len(len); }
                        chunk_out
                    })
                    .collect();
                let mut out = Vec::with_capacity(n);
                for mut c in chunks {
                    out.append(&mut c);
                }
                Vector32::new(out)
            } else {
                let mut out: Vec<f32> = Vec::with_capacity(n);
                let sp = s.as_ptr();
                let dp: *mut f32 = out.as_mut_ptr();
                let mut i = 0;
                while i + 8 <= n {
                    unsafe {
                        *dp.add(i) = f(*sp.add(i));
                        *dp.add(i + 1) = f(*sp.add(i + 1));
                        *dp.add(i + 2) = f(*sp.add(i + 2));
                        *dp.add(i + 3) = f(*sp.add(i + 3));
                        *dp.add(i + 4) = f(*sp.add(i + 4));
                        *dp.add(i + 5) = f(*sp.add(i + 5));
                        *dp.add(i + 6) = f(*sp.add(i + 6));
                        *dp.add(i + 7) = f(*sp.add(i + 7));
                    }
                    i += 8;
                }
                while i < n {
                    unsafe {
                        *dp.add(i) = f(*sp.add(i));
                    }
                    i += 1;
                }
                unsafe {
                    out.set_len(n);
                }
                Vector32::new(out)
            }
        })
    }

    pub fn zip_map_internal<F: Fn(f32, f32) -> f32 + Sync + Send>(
        &self,
        other: &Vector32,
        f: F,
    ) -> PyResult<Self> {
        let n = self.len_internal();
        if n != other.len_internal() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Vectors must have the same length",
            ));
        }
        self.with_slice(|s1| {
            other.with_slice(|s2| {
                if n >= PAR_THRESHOLD_F32 {
                    let num_threads = rayon::current_num_threads();
                    let chunk_size = (n + num_threads - 1) / num_threads;
                    let chunks: Vec<Vec<f32>> = s1.par_chunks(chunk_size.max(1))
                        .zip(s2.par_chunks(chunk_size.max(1)))
                        .map(|(sc1, sc2)| {
                            let len = sc1.len();
                            let mut chunk_out: Vec<f32> = Vec::with_capacity(len);
                            let dp: *mut f32 = chunk_out.as_mut_ptr();
                            let p1 = sc1.as_ptr();
                            let p2 = sc2.as_ptr();
                            let mut i = 0;
                            while i + 8 <= len {
                                unsafe {
                                    *dp.add(i) = f(*p1.add(i), *p2.add(i));
                                    *dp.add(i + 1) = f(*p1.add(i + 1), *p2.add(i + 1));
                                    *dp.add(i + 2) = f(*p1.add(i + 2), *p2.add(i + 2));
                                    *dp.add(i + 3) = f(*p1.add(i + 3), *p2.add(i + 3));
                                    *dp.add(i + 4) = f(*p1.add(i + 4), *p2.add(i + 4));
                                    *dp.add(i + 5) = f(*p1.add(i + 5), *p2.add(i + 5));
                                    *dp.add(i + 6) = f(*p1.add(i + 6), *p2.add(i + 6));
                                    *dp.add(i + 7) = f(*p1.add(i + 7), *p2.add(i + 7));
                                }
                                i += 8;
                            }
                            while i < len {
                                unsafe {
                                    *dp.add(i) = f(*p1.add(i), *p2.add(i));
                                }
                                i += 1;
                            }
                            unsafe { chunk_out.set_len(len); }
                            chunk_out
                        })
                        .collect();
                    let mut out = Vec::with_capacity(n);
                    for mut c in chunks {
                        out.append(&mut c);
                    }
                    Ok(Vector32::new(out))
                } else {
                    let mut out: Vec<f32> = Vec::with_capacity(n);
                    let p1 = s1.as_ptr();
                    let p2 = s2.as_ptr();
                    let dp: *mut f32 = out.as_mut_ptr();
                    let mut i = 0;
                    while i + 8 <= n {
                        unsafe {
                            *dp.add(i) = f(*p1.add(i), *p2.add(i));
                            *dp.add(i + 1) = f(*p1.add(i + 1), *p2.add(i + 1));
                            *dp.add(i + 2) = f(*p1.add(i + 2), *p2.add(i + 2));
                            *dp.add(i + 3) = f(*p1.add(i + 3), *p2.add(i + 3));
                            *dp.add(i + 4) = f(*p1.add(i + 4), *p2.add(i + 4));
                            *dp.add(i + 5) = f(*p1.add(i + 5), *p2.add(i + 5));
                            *dp.add(i + 6) = f(*p1.add(i + 6), *p2.add(i + 6));
                            *dp.add(i + 7) = f(*p1.add(i + 7), *p2.add(i + 7));
                        }
                        i += 8;
                    }
                    while i < n {
                        unsafe {
                            *dp.add(i) = f(*p1.add(i), *p2.add(i));
                        }
                        i += 1;
                    }
                    unsafe {
                        out.set_len(n);
                    }
                    Ok(Vector32::new(out))
                }
            })
        })
    }
}

#[pymethods]
impl Vector32 {
    #[new]
    #[pyo3(signature = (data = None))]
    pub fn py_new(_py: Python<'_>, data: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let Some(data) = data else {
            return Ok(Vector32::new(Vec::new()));
        };

        // Fast path 1: existing Vector32
        if let Ok(v32) = data.extract::<PyRef<Vector32>>() {
            return Ok(v32.clone());
        }

        // Fast path 2: Vector (f64)
        if let Ok(v64) = data.extract::<PyRef<Vector>>() {
            return Ok(v64.to_f32());
        }

        // Fast path 3: NumPy f32 array
        if let Ok(np_arr) = crate::np_guard::extract_np::<PyReadonlyArrayDyn<f32>>(&data) {
            if let Ok(slice) = np_arr.as_slice() {
                return Ok(Vector32::from_slice(slice));
            }
        }

        // Fast path 4: NumPy f64 array
        if let Ok(np_arr) = crate::np_guard::extract_np::<PyReadonlyArrayDyn<f64>>(&data) {
            if let Ok(slice) = np_arr.as_slice() {
                let f32_vec: Vec<f32> = slice.iter().map(|&x| x as f32).collect();
                return Ok(Vector32::new(f32_vec));
            }
        }

        // Fast path 5: Python list
        if let Ok(py_list) = data.downcast::<PyList>() {
            let n = py_list.len();
            let mut out = Vec::with_capacity(n);
            for item in py_list.iter() {
                out.push(item.extract::<f32>()?);
            }
            return Ok(Vector32::new(out));
        }

        // Fallback: generic iterator
        let mut out = Vec::new();
        for item in data.try_iter()? {
            out.push(item?.extract::<f32>()?);
        }
        Ok(Vector32::new(out))
    }

    // -----------------------------------------------------------------------
    // Properties & Introspection
    // -----------------------------------------------------------------------

    #[getter]
    pub fn dtype(&self) -> &str {
        "float32"
    }

    #[getter]
    pub fn shape(&self) -> (usize,) {
        (self.len_internal(),)
    }

    #[getter]
    pub fn size(&self) -> usize {
        self.len_internal()
    }

    #[getter]
    pub fn ndim(&self) -> usize {
        1
    }

    // -----------------------------------------------------------------------
    // Static Constructors
    // -----------------------------------------------------------------------

    #[staticmethod]
    pub fn zeros(n: usize) -> PyResult<Self> {
        crate::alloc::check_fits::<f32>(n)?;
        Ok({
        Vector32::zeros_internal(n)
        })
    }

    #[staticmethod]
    pub fn ones(n: usize) -> PyResult<Self> {
        crate::alloc::check_fits::<f32>(n)?;
        Ok({
        Vector32::full_internal(n, 1.0_f32)
        })
    }

    #[staticmethod]
    pub fn full(n: usize, val: f32) -> PyResult<Self> {
        crate::alloc::check_fits::<f32>(n)?;
        Ok({
        Vector32::full_internal(n, val)
        })
    }

    #[staticmethod]
    #[pyo3(signature = (start, stop = None, step = 1.0))]
    pub fn arange(start: f32, stop: Option<f32>, step: f32) -> Self {
        let (s, e) = match stop {
            Some(v) => (start, v),
            None => (0.0_f32, start),
        };
        if step == 0.0 {
            return Vector32::new(vec![]);
        }
        let n_f = ((e - s) / step).ceil();
        if n_f <= 0.0 {
            return Vector32::new(vec![]);
        }
        let n = n_f as usize;
        let data: Vec<f32> = (0..n).map(|i| s + i as f32 * step).collect();
        Vector32::new(data)
    }

    #[staticmethod]
    #[pyo3(name = "range", signature = (start, stop = None, step = 1.0))]
    pub fn range_py(start: f32, stop: Option<f32>, step: f32) -> Self {
        Self::arange(start, stop, step)
    }

    #[staticmethod]
    pub fn linspace(start: f32, stop: f32, num: usize) -> PyResult<Self> {
        crate::alloc::check_fits::<f32>(num)?;
        Ok({
        if num == 0 {
            return Ok(Vector32::new(vec![]));
        }
        if num == 1 {
            return Ok(Vector32::new(vec![start]));
        }
        let step = (stop - start) / (num - 1) as f32;
        let data: Vec<f32> = (0..num).map(|i| start + i as f32 * step).collect();
        Vector32::new(data)
        })
    }

    #[staticmethod]
    #[pyo3(signature = (n, seed = None))]
    pub fn random(n: usize, seed: Option<u64>) -> PyResult<Self> {
        let v64 = super::vector::vector_rand(n, seed)?;
        Ok(v64.to_f32())
    }

    #[staticmethod]
    #[pyo3(signature = (n, seed = None))]
    pub fn randn(n: usize, seed: Option<u64>) -> PyResult<Self> {
        let v64 = super::vector::vector_randn(n, seed)?;
        Ok(v64.to_f32())
    }

    #[staticmethod]
    pub fn rand_seeded(n: usize, seed: u64) -> PyResult<Self> {
        crate::alloc::check_fits::<f64>(n)?;
        let v64 = super::vector::vector_rand_seeded(n, seed);
        Ok(v64.to_f32())
    }


    #[staticmethod]
    pub fn from_buffer(buffer: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::py_new(buffer.py(), Some(buffer))
    }















    // -----------------------------------------------------------------------
    // Remaining parity methods (matching Vector f64 API exactly)
    // -----------------------------------------------------------------------


    /// Arithmetic sum of a range [start, stop) with `step`.
    /// Matches `Vector.sum_range(stop)` or `Vector.sum_range(start, stop, step)`.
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

    pub fn __iter__(slf: PyRef<'_, Self>) -> Vector32Iter {
        let data = slf.to_list();
        Vector32Iter { data, index: 0 }
    }

}

#[pymethods]
impl Vector32Iter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> { slf }

    fn __next__(&mut self) -> Option<f32> {
        if self.index < self.data.len() {
            let val = self.data[self.index];
            self.index += 1;
            Some(val)
        } else {
            None
        }
    }
}

