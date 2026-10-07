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

const INLINE_MAX_F32: usize = 64;
const PAR_THRESHOLD_F32: usize = 16_384;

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
        if let Ok(np_arr) = data.extract::<PyReadonlyArrayDyn<f32>>() {
            if let Ok(slice) = np_arr.as_slice() {
                return Ok(Vector32::from_slice(slice));
            }
        }

        // Fast path 4: NumPy f64 array
        if let Ok(np_arr) = data.extract::<PyReadonlyArrayDyn<f64>>() {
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
    pub fn zeros(n: usize) -> Self {
        Vector32::zeros_internal(n)
    }

    #[staticmethod]
    pub fn ones(n: usize) -> Self {
        Vector32::full_internal(n, 1.0_f32)
    }

    #[staticmethod]
    pub fn full(n: usize, val: f32) -> Self {
        Vector32::full_internal(n, val)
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
    pub fn linspace(start: f32, stop: f32, num: usize) -> Self {
        if num == 0 {
            return Vector32::new(vec![]);
        }
        if num == 1 {
            return Vector32::new(vec![start]);
        }
        let step = (stop - start) / (num - 1) as f32;
        let data: Vec<f32> = (0..num).map(|i| start + i as f32 * step).collect();
        Vector32::new(data)
    }

    #[staticmethod]
    pub fn random(n: usize) -> Self {
        let v64 = crate::vector::ops::vector_rand(n);
        v64.to_f32()
    }

    #[staticmethod]
    pub fn randn(n: usize) -> Self {
        let v64 = crate::vector::ops::vector_randn(n);
        v64.to_f32()
    }

    #[staticmethod]
    pub fn rand_seeded(n: usize, seed: u64) -> Self {
        let v64 = crate::vector::ops::vector_rand_seeded(n, seed);
        v64.to_f32()
    }

    // -----------------------------------------------------------------------
    // Array / Buffer Interop
    // -----------------------------------------------------------------------

    #[staticmethod]
    pub fn from_numpy(arr: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(np_arr) = arr.extract::<PyReadonlyArrayDyn<f32>>() {
            if let Ok(slice) = np_arr.as_slice() {
                return Ok(Vector32::from_slice(slice));
            }
        }
        if let Ok(np_arr) = arr.extract::<PyReadonlyArrayDyn<f64>>() {
            if let Ok(slice) = np_arr.as_slice() {
                let f32_vec: Vec<f32> = slice.iter().map(|&x| x as f32).collect();
                return Ok(Vector32::new(f32_vec));
            }
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected a numpy array of float32 or float64"))
    }

    #[staticmethod]
    pub fn from_buffer(buffer: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::py_new(buffer.py(), Some(buffer))
    }

    pub fn to_numpy<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.with_slice(|s| PyArray1::from_slice(py, s))
    }

    #[pyo3(signature = (dtype=None, copy=None))]
    pub fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let arr = self.to_numpy(py);
        if let Some(dt) = dtype {
            let kwargs = pyo3::types::PyDict::new(py);
            kwargs.set_item("dtype", dt)?;
            if let Some(c) = copy {
                kwargs.set_item("copy", c)?;
            }
            let np = py.import("numpy")?;
            return Ok(np.call_method("asarray", (&arr,), Some(&kwargs))?.into_any());
        }
        Ok(arr.into_any())
    }

    pub fn to_list(&self) -> Vec<f32> {
        self.with_slice(|s| s.to_vec())
    }

    pub fn tolist(&self) -> Vec<f32> {
        self.to_list()
    }

    pub fn into_array(&mut self) -> crate::array::Array {
        let data_f64: Vec<f64> = self.with_slice(|s| s.iter().map(|&x| x as f64).collect());
        let n = data_f64.len();
        self.storage = VectorStorage32::Inline([0.0_f32; INLINE_MAX_F32], 0);
        crate::array::Array::from_flat(data_f64, vec![n])
    }

    pub fn to_f64(&self) -> Vector {
        self.with_slice(|s| {
            let f64_vec: Vec<f64> = s.iter().map(|&x| x as f64).collect();
            Vector::new(f64_vec)
        })
    }

    pub fn to_f32(&self) -> Vector32 {
        self.clone()
    }

    pub fn astype(&self, dtype: &str) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            match dtype.to_lowercase().as_str() {
                "float32" | "f32" | "single" => Ok(self.clone().into_py(py)),
                "float64" | "f64" | "float" | "double" => Ok(self.to_f64().into_py(py)),
                "int64" | "i64" | "int" => {
                    let int_vec: Vec<i64> = self.with_slice(|s| s.iter().map(|&x| x as i64).collect());
                    Ok(crate::vector::vector_int::VectorInt::new(int_vec).into_py(py))
                }
                _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unsupported dtype: '{}'. Choose 'float64', 'float32', or 'int64'",
                    dtype
                ))),
            }
        })
    }

    // -----------------------------------------------------------------------
    // Python Special Methods
    // -----------------------------------------------------------------------

    pub fn __len__(&self) -> usize {
        self.len_internal()
    }

    #[pyo3(name = "copy")]
    pub fn copy_py(&self) -> Self {
        self.clone()
    }

    #[pyo3(name = "clone")]
    pub fn clone_py(&self) -> Self {
        self.clone()
    }

    pub fn __repr__(&self) -> String {
        fn fmt_f32(x: f32) -> String {
            if x == x.floor() && x.abs() < 1e7 {
                format!("{:.1}", x)
            } else {
                let s = format!("{:.6}", x);
                let s = s.trim_end_matches('0');
                let s = s.trim_end_matches('.');
                s.to_string()
            }
        }
        let n = self.len_internal();
        if n == 0 {
            return "Vector([], dtype=float32)".to_string();
        }
        self.with_slice(|s| {
            if n <= 8 {
                let items: Vec<String> = s.iter().map(|x| fmt_f32(*x)).collect();
                format!("Vector([{}], dtype=float32)", items.join(", "))
            } else {
                let head: Vec<String> = s[..4].iter().map(|x| fmt_f32(*x)).collect();
                let tail: Vec<String> = s[n-4..].iter().map(|x| fmt_f32(*x)).collect();
                format!("Vector([{}, ..., {}], shape=({},), dtype=float32)",
                    head.join(", "), tail.join(", "), n)
            }
        })
    }

    pub fn __str__(&self) -> String {
        self.__repr__()
    }

    pub fn __getitem__(&self, idx: isize) -> PyResult<f32> {
        let n = self.len_internal() as isize;
        let actual = if idx < 0 { idx + n } else { idx };
        if actual < 0 || actual >= n {
            return Err(pyo3::exceptions::PyIndexError::new_err("Vector32 index out of range"));
        }
        self.with_slice(|s| Ok(s[actual as usize]))
    }

    pub fn __setitem__(&mut self, idx: isize, val: f32) -> PyResult<()> {
        let n = self.len_internal() as isize;
        let actual = if idx < 0 { idx + n } else { idx };
        if actual < 0 || actual >= n {
            return Err(pyo3::exceptions::PyIndexError::new_err("Vector32 index out of range"));
        }
        self.with_mut_slice(|s| {
            s[actual as usize] = val;
        });
        Ok(())
    }

    // -----------------------------------------------------------------------
    // In-Place Operations
    // -----------------------------------------------------------------------

    pub fn add_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        let mut slf_mut = slf.borrow_mut();
        if let Ok(s) = other.extract::<f32>() {
            slf_mut.with_mut_slice(|slice| {
                for x in slice.iter_mut() { *x += s; }
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            let n = slf_mut.len_internal();
            if n != v.len_internal() {
                return Err(pyo3::exceptions::PyValueError::new_err("Vector lengths must match"));
            }
            slf_mut.with_mut_slice(|s1| {
                v.with_slice(|s2| {
                    for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a += b; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v64) = other.extract::<PyRef<Vector>>() {
            let n = slf_mut.len_internal();
            if n != v64.len_internal() {
                return Err(pyo3::exceptions::PyValueError::new_err("Vector lengths must match"));
            }
            slf_mut.with_mut_slice(|s1| {
                v64.with_slice(|s2| {
                    for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a += b as f32; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector32, or Vector"))
    }

    pub fn sub_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        let mut slf_mut = slf.borrow_mut();
        if let Ok(s) = other.extract::<f32>() {
            slf_mut.with_mut_slice(|slice| {
                for x in slice.iter_mut() { *x -= s; }
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            let n = slf_mut.len_internal();
            if n != v.len_internal() {
                return Err(pyo3::exceptions::PyValueError::new_err("Vector lengths must match"));
            }
            slf_mut.with_mut_slice(|s1| {
                v.with_slice(|s2| {
                    for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a -= b; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector32"))
    }

    pub fn mul_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        let mut slf_mut = slf.borrow_mut();
        if let Ok(s) = other.extract::<f32>() {
            slf_mut.with_mut_slice(|slice| {
                for x in slice.iter_mut() { *x *= s; }
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            let n = slf_mut.len_internal();
            if n != v.len_internal() {
                return Err(pyo3::exceptions::PyValueError::new_err("Vector lengths must match"));
            }
            slf_mut.with_mut_slice(|s1| {
                v.with_slice(|s2| {
                    for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a *= b; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector32"))
    }

    pub fn div_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        let mut slf_mut = slf.borrow_mut();
        if let Ok(s) = other.extract::<f32>() {
            if s == 0.0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero"));
            }
            slf_mut.with_mut_slice(|slice| {
                for x in slice.iter_mut() { *x /= s; }
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            let n = slf_mut.len_internal();
            if n != v.len_internal() {
                return Err(pyo3::exceptions::PyValueError::new_err("Vector lengths must match"));
            }
            slf_mut.with_mut_slice(|s1| {
                v.with_slice(|s2| {
                    for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a /= b; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector32"))
    }

    pub fn add_scalar_<'py>(slf: &Bound<'py, Self>, s: f32) -> Bound<'py, Self> {
        slf.borrow_mut().with_mut_slice(|slice| {
            for x in slice.iter_mut() { *x += s; }
        });
        slf.clone()
    }

    pub fn sub_scalar_<'py>(slf: &Bound<'py, Self>, s: f32) -> Bound<'py, Self> {
        slf.borrow_mut().with_mut_slice(|slice| {
            for x in slice.iter_mut() { *x -= s; }
        });
        slf.clone()
    }

    pub fn mul_scalar_<'py>(slf: &Bound<'py, Self>, s: f32) -> Bound<'py, Self> {
        slf.borrow_mut().with_mut_slice(|slice| {
            for x in slice.iter_mut() { *x *= s; }
        });
        slf.clone()
    }

    pub fn div_scalar_<'py>(slf: &Bound<'py, Self>, s: f32) -> PyResult<Bound<'py, Self>> {
        if s == 0.0 {
            return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero"));
        }
        slf.borrow_mut().with_mut_slice(|slice| {
            for x in slice.iter_mut() { *x /= s; }
        });
        Ok(slf.clone())
    }

    pub fn sin_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        slf.borrow_mut().with_mut_slice(|s| {
            kernels::apply_kernel_inplace_f32(s, kernels::fast_sin_f32);
        });
        slf.clone()
    }

    pub fn cos_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        slf.borrow_mut().with_mut_slice(|s| {
            kernels::apply_kernel_inplace_f32(s, kernels::fast_cos_f32);
        });
        slf.clone()
    }

    pub fn exp_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        slf.borrow_mut().with_mut_slice(|s| {
            kernels::apply_kernel_inplace_f32(s, kernels::fast_exp_f32);
        });
        slf.clone()
    }

    pub fn sqrt_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        slf.borrow_mut().with_mut_slice(|s| {
            kernels::apply_kernel_inplace_f32(s, kernels::fast_sqrt_f32);
        });
        slf.clone()
    }

    pub fn abs_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        slf.borrow_mut().with_mut_slice(|s| {
            for x in s.iter_mut() { *x = x.abs(); }
        });
        slf.clone()
    }

    pub fn clamp_<'py>(slf: &Bound<'py, Self>, min: f32, max: f32) -> Bound<'py, Self> {
        slf.borrow_mut().with_mut_slice(|s| {
            for x in s.iter_mut() { *x = x.clamp(min, max); }
        });
        slf.clone()
    }

    // In-Place Dunders
    pub fn __iadd__(&mut self, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<f32>() {
            self.with_mut_slice(|slice| { for x in slice.iter_mut() { *x += s; } });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            let n = self.len_internal();
            if n != v.len_internal() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            self.with_mut_slice(|s1| {
                v.with_slice(|s2| { for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a += b; } });
            });
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector32"))
    }

    pub fn __isub__(&mut self, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<f32>() {
            self.with_mut_slice(|slice| { for x in slice.iter_mut() { *x -= s; } });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            let n = self.len_internal();
            if n != v.len_internal() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            self.with_mut_slice(|s1| {
                v.with_slice(|s2| { for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a -= b; } });
            });
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector32"))
    }

    pub fn __imul__(&mut self, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<f32>() {
            self.with_mut_slice(|slice| { for x in slice.iter_mut() { *x *= s; } });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            let n = self.len_internal();
            if n != v.len_internal() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            self.with_mut_slice(|s1| {
                v.with_slice(|s2| { for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a *= b; } });
            });
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector32"))
    }

    pub fn __itruediv__(&mut self, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<f32>() {
            if s == 0.0 { return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero")); }
            self.with_mut_slice(|slice| { for x in slice.iter_mut() { *x /= s; } });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            let n = self.len_internal();
            if n != v.len_internal() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            self.with_mut_slice(|s1| {
                v.with_slice(|s2| { for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a /= b; } });
            });
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector32"))
    }

    // -----------------------------------------------------------------------
    // Arithmetic Operators & Promotion
    // -----------------------------------------------------------------------

    pub fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(_a) = other.extract::<PyRef<crate::array::core::Array>>() {
                return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
            }
            if let Ok(scalar) = other.extract::<f32>() {
                return Ok(self.map_internal(move |x| x + scalar).into_py(py));
            }
            if let Ok(scalar) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| x + scalar).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a + b)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| x + y)?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::vector_int::VectorInt>>() {
                let vi_f32 = vi.to_f32();
                return Ok(self.zip_map_internal(&vi_f32, |x, y| x + y)?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for +"))
        })
    }

    pub fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__add__(other)
    }

    pub fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(_a) = other.extract::<PyRef<crate::array::core::Array>>() {
                return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
            }
            if let Ok(scalar) = other.extract::<f32>() {
                return Ok(self.map_internal(move |x| x - scalar).into_py(py));
            }
            if let Ok(scalar) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| x - scalar).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a - b)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| x - y)?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::vector_int::VectorInt>>() {
                let vi_f32 = vi.to_f32();
                return Ok(self.zip_map_internal(&vi_f32, |x, y| x - y)?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for -"))
        })
    }

    pub fn __rsub__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(scalar) = other.extract::<f32>() {
                return Ok(self.map_internal(move |x| scalar - x).into_py(py));
            }
            if let Ok(scalar) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| scalar - x).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                return Ok(v.zip_map_internal(self, |a, b| a - b)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(v.zip_map_internal(&a, |x, y| x - y)?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::vector_int::VectorInt>>() {
                let vi_f32 = vi.to_f32();
                return Ok(vi_f32.zip_map_internal(self, |x, y| x - y)?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for -"))
        })
    }

    pub fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(_a) = other.extract::<PyRef<crate::array::core::Array>>() {
                return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
            }
            if let Ok(scalar) = other.extract::<f32>() {
                return Ok(self.map_internal(move |x| x * scalar).into_py(py));
            }
            if let Ok(scalar) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| x * scalar).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a * b)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| x * y)?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::vector_int::VectorInt>>() {
                let vi_f32 = vi.to_f32();
                return Ok(self.zip_map_internal(&vi_f32, |x, y| x * y)?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for *"))
        })
    }

    pub fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__mul__(other)
    }

    pub fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(_a) = other.extract::<PyRef<crate::array::core::Array>>() {
                return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
            }
            if let Ok(scalar) = other.extract::<f32>() {
                return Ok(self.map_internal(move |x| x / scalar).into_py(py));
            }
            if let Ok(scalar) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| x / scalar).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a / b)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| x / y)?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::vector_int::VectorInt>>() {
                let vi_f32 = vi.to_f32();
                return Ok(self.zip_map_internal(&vi_f32, |x, y| x / y)?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for /"))
        })
    }

    pub fn __rtruediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(scalar) = other.extract::<f32>() {
                return Ok(self.map_internal(move |x| scalar / x).into_py(py));
            }
            if let Ok(scalar) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| scalar / x).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                return Ok(v.zip_map_internal(self, |a, b| a / b)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(v.zip_map_internal(&a, |x, y| x / y)?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::vector_int::VectorInt>>() {
                let vi_f32 = vi.to_f32();
                return Ok(vi_f32.zip_map_internal(self, |x, y| x / y)?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for /"))
        })
    }

    pub fn __neg__(&self) -> Vector32 {
        self.map_internal(|x| -x)
    }

    pub fn __pos__(&self) -> Vector32 {
        self.clone()
    }

    pub fn __abs__(&self) -> Vector32 {
        self.map_internal(|x| x.abs())
    }

    pub fn __pow__(&self, exp: &Bound<'_, PyAny>, _modulo: Option<&Bound<'_, PyAny>>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = exp.extract::<f32>() {
                return Ok(self.map_internal(move |x| x.powf(s)).into_py(py));
            }
            if let Ok(v) = exp.extract::<PyRef<Vector32>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a.powf(b))?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector32"))
        })
    }

    pub fn __floordiv__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Vector32> {
        if let Ok(s) = rhs.extract::<f32>() {
            if s == 0.0 { return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero")); }
            return Ok(self.map_internal(move |x| (x / s).floor()));
        }
        if let Ok(v) = rhs.extract::<PyRef<Vector32>>() {
            return self.zip_map_internal(&v, |a, b| (a / b).floor());
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::vector_int::VectorInt>>() {
            let vi_f32 = vi.to_f32();
            return self.zip_map_internal(&vi_f32, |a, b| (a / b).floor());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector32, or VectorInt"))
    }

    pub fn __mod__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Vector32> {
        if let Ok(s) = rhs.extract::<f32>() {
            if s == 0.0 { return Err(pyo3::exceptions::PyZeroDivisionError::new_err("modulo by zero")); }
            return Ok(self.map_internal(move |x| x % s));
        }
        if let Ok(v) = rhs.extract::<PyRef<Vector32>>() {
            return self.zip_map_internal(&v, |a, b| a % b);
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::vector_int::VectorInt>>() {
            let vi_f32 = vi.to_f32();
            return self.zip_map_internal(&vi_f32, |a, b| a % b);
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector32, or VectorInt"))
    }

    // Named arithmetic methods
    pub fn add(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__add__(other) }
    pub fn sub(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__sub__(other) }
    pub fn mul(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__mul__(other) }
    pub fn div(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__truediv__(other) }

    pub fn add_scalar(&self, s: f32) -> Vector32 { self.map_internal(move |x| x + s) }
    pub fn sub_scalar(&self, s: f32) -> Vector32 { self.map_internal(move |x| x - s) }
    pub fn mul_scalar(&self, s: f32) -> Vector32 { self.map_internal(move |x| x * s) }
    pub fn div_scalar(&self, s: f32) -> PyResult<Vector32> {
        if s == 0.0 { return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero")); }
        Ok(self.map_internal(move |x| x / s))
    }

    pub fn add_vec(&self, other: &Vector32) -> PyResult<Vector32> { self.zip_map_internal(other, |a, b| a + b) }
    pub fn sub_vec(&self, other: &Vector32) -> PyResult<Vector32> { self.zip_map_internal(other, |a, b| a - b) }
    pub fn mul_vec(&self, other: &Vector32) -> PyResult<Vector32> { self.zip_map_internal(other, |a, b| a * b) }
    pub fn div_vec(&self, other: &Vector32) -> PyResult<Vector32> { self.zip_map_internal(other, |a, b| a / b) }

    pub fn pow(&self, exp: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__pow__(exp, None) }
    pub fn pow_scalar(&self, exp: f32) -> Vector32 { self.map_internal(move |x| x.powf(exp)) }

    // -----------------------------------------------------------------------
    // Mathematical & Transcendental Functions
    // -----------------------------------------------------------------------

    pub fn abs(&self) -> Vector32 { self.map_internal(|x| x.abs()) }
    pub fn sqrt(&self) -> Vector32 { self.map_internal(kernels::fast_sqrt_f32) }
    pub fn cbrt(&self) -> Vector32 { self.map_internal(|x| x.cbrt()) }

    pub fn sin(&self) -> Vector32 { self.map_internal(kernels::fast_sin_f32) }
    pub fn cos(&self) -> Vector32 { self.map_internal(kernels::fast_cos_f32) }
    pub fn tan(&self) -> Vector32 { self.map_internal(|x| x.tan()) }
    pub fn asin(&self) -> Vector32 { self.map_internal(|x| x.asin()) }
    pub fn acos(&self) -> Vector32 { self.map_internal(|x| x.acos()) }
    pub fn atan(&self) -> Vector32 { self.map_internal(|x| x.atan()) }

    pub fn sinh(&self) -> Vector32 { self.map_internal(|x| x.sinh()) }
    pub fn cosh(&self) -> Vector32 { self.map_internal(|x| x.cosh()) }
    pub fn tanh(&self) -> Vector32 { self.map_internal(kernels::fast_tanh_f32) }

    pub fn exp(&self) -> Vector32 { self.map_internal(kernels::fast_exp_f32) }
    pub fn exp2(&self) -> Vector32 { self.map_internal(|x| x.exp2()) }
    pub fn expm1(&self) -> Vector32 { self.map_internal(|x| x.exp_m1()) }

    pub fn log(&self) -> Vector32 { self.map_internal(kernels::fast_ln_f32) }
    pub fn log2(&self) -> Vector32 { self.map_internal(|x| x.log2()) }
    pub fn log10(&self) -> Vector32 { self.map_internal(|x| x.log10()) }
    pub fn log1p(&self) -> Vector32 { self.map_internal(|x| x.ln_1p()) }

    pub fn ceil(&self) -> Vector32 { self.map_internal(|x| x.ceil()) }
    pub fn floor(&self) -> Vector32 { self.map_internal(|x| x.floor()) }
    pub fn round(&self) -> Vector32 { self.map_internal(|x| x.round()) }
    pub fn trunc(&self) -> Vector32 { self.map_internal(|x| x.trunc()) }
    pub fn fract(&self) -> Vector32 { self.map_internal(|x| x.fract()) }
    pub fn signum(&self) -> Vector32 { self.map_internal(|x| if x == 0.0 { 0.0 } else { x.signum() }) }
    pub fn recip(&self) -> Vector32 { self.map_internal(|x| x.recip()) }

    pub fn clamp(&self, lo: f32, hi: f32) -> Vector32 { self.map_internal(move |x| x.clamp(lo, hi)) }
    pub fn clip(&self, lo: f32, hi: f32) -> Vector32 { self.clamp(lo, hi) }
    pub fn hypot_scalar(&self, y: f32) -> Vector32 { self.map_internal(move |x| x.hypot(y)) }
    pub fn atan2_scalar(&self, x: f32) -> Vector32 { self.map_internal(move |y| y.atan2(x)) }
    pub fn lerp_scalar(&self, other: f32, t: f32) -> Vector32 { self.map_internal(move |x| x + t * (other - x)) }

    pub fn sigmoid(&self) -> Vector32 { self.map_internal(|x| 1.0_f32 / (1.0_f32 + (-x).exp())) }

    pub fn softmax(&self) -> Vector32 {
        if self.is_empty() { return Vector32::zeros_internal(0); }
        let max_val = self.max();
        let exps = self.map_internal(move |x| (x - max_val).exp());
        let sum_exps = exps.sum();
        if sum_exps == 0.0 {
            let n = self.len_internal();
            Vector32::full_internal(n, 1.0_f32 / n as f32)
        } else {
            exps.map_internal(move |x| x / sum_exps)
        }
    }

    pub fn standardize(&self) -> Vector32 {
        let n = self.len_internal();
        if n <= 1 { return self.clone(); }
        let m = self.mean();
        let s = self.std_dev();
        if s == 0.0 { self.clone() } else { self.map_internal(move |x| (x - m) / s) }
    }

    // -----------------------------------------------------------------------
    // Reductions & Statistics
    // -----------------------------------------------------------------------

    pub fn sum(&self) -> f32 {
        self.with_slice(|s| {
            if s.len() >= PAR_THRESHOLD_F32 {
                s.par_iter().copied().sum()
            } else {
                s.iter().copied().sum()
            }
        })
    }

    pub fn vsum(&self) -> f32 { self.sum() }

    pub fn prod(&self) -> f32 {
        self.with_slice(|s| s.iter().product())
    }

    pub fn mean(&self) -> f32 {
        let n = self.len_internal();
        if n == 0 { return f32::NAN; }
        self.sum() / n as f32
    }

    pub fn min(&self) -> f32 {
        // NaN anywhere => result NaN.
        self.with_slice(|s| {
            let mut acc = f32::NAN;
            let mut found = false;
            for &b in s {
                if b.is_nan() {
                    return f32::NAN;
                }
                if !found {
                    acc = b;
                    found = true;
                } else {
                    acc = acc.min(b);
                }
            }
            if found { acc } else { f32::NAN }
        })
    }

    pub fn vmin(&self) -> f32 { self.min() }

    pub fn max(&self) -> f32 {
        self.with_slice(|s| {
            let mut acc = f32::NAN;
            let mut found = false;
            for &b in s {
                if b.is_nan() {
                    return f32::NAN;
                }
                if !found {
                    acc = b;
                    found = true;
                } else {
                    acc = acc.max(b);
                }
            }
            if found { acc } else { f32::NAN }
        })
    }

    pub fn vmax(&self) -> f32 { self.max() }

    pub fn argmin(&self) -> isize {
        self.with_slice(|s| {
            if s.is_empty() { return -1; }
            let mut min_idx = 0;
            let mut min_val = s[0];
            let mut first_nan = usize::MAX;
            for (i, &val) in s.iter().enumerate() {
                if val.is_nan() {
                    if first_nan == usize::MAX {
                        first_nan = i;
                    }
                } else if val < min_val {
                    min_val = val;
                    min_idx = i;
                }
            }
            if first_nan != usize::MAX { first_nan as isize } else { min_idx as isize }
        })
    }

    pub fn argmax(&self) -> isize {
        self.with_slice(|s| {
            if s.is_empty() { return -1; }
            let mut max_idx = 0;
            let mut max_val = s[0];
            let mut first_nan = usize::MAX;
            for (i, &val) in s.iter().enumerate() {
                if val.is_nan() {
                    if first_nan == usize::MAX {
                        first_nan = i;
                    }
                } else if val > max_val {
                    max_val = val;
                    max_idx = i;
                }
            }
            if first_nan != usize::MAX { first_nan as isize } else { max_idx as isize }
        })
    }

    pub fn variance(&self) -> f32 {
        let n = self.len_internal();
        if n < 2 { return f32::NAN; }
        let m = self.mean();
        let sum_sq: f32 = self.with_slice(|s| s.iter().map(|&x| (x - m) * (x - m)).sum());
        sum_sq / (n - 1) as f32
    }

    pub fn pop_variance(&self) -> f32 {
        let n = self.len_internal();
        if n == 0 { return f32::NAN; }
        let m = self.mean();
        let sum_sq: f32 = self.with_slice(|s| s.iter().map(|&x| (x - m) * (x - m)).sum());
        sum_sq / n as f32
    }

    pub fn std_dev(&self) -> f32 { self.variance().sqrt() }
    pub fn pop_std_dev(&self) -> f32 { self.pop_variance().sqrt() }

    pub fn median(&self) -> f32 {
        let n = self.len_internal();
        if n == 0 { return f32::NAN; }
        let mut sorted = self.to_list();
        sorted.sort_unstable_by_key(|&x| f32_to_sortable_u32(x));
        if n % 2 == 1 {
            sorted[n / 2]
        } else {
            (sorted[n / 2 - 1] + sorted[n / 2]) * 0.5_f32
        }
    }

    pub fn percentile(&self, q: f32) -> PyResult<f32> {
        if !(0.0..=100.0).contains(&q) {
            return Err(pyo3::exceptions::PyValueError::new_err("q must be between 0 and 100"));
        }
        let n = self.len_internal();
        if n == 0 { return Ok(f32::NAN); }
        let mut sorted = self.to_list();
        sorted.sort_unstable_by_key(|&x| f32_to_sortable_u32(x));
        let pos = (q / 100.0) * (n - 1) as f32;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - lo as f32;
        Ok(sorted[lo] + frac * (sorted[hi] - sorted[lo]))
    }

    pub fn norm(&self) -> f32 {
        self.dot(self).sqrt()
    }

    pub fn norm_l1(&self) -> f32 {
        self.with_slice(|s| s.iter().map(|x| x.abs()).sum())
    }

    pub fn norm_inf(&self) -> f32 {
        self.with_slice(|s| s.iter().map(|x| x.abs()).fold(0.0_f32, f32::max))
    }

    pub fn norm_lp(&self, p: f32) -> PyResult<f32> {
        if p <= 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err("p must be > 0"));
        }
        let sum_p: f32 = self.with_slice(|s| s.iter().map(|x| x.abs().powf(p)).sum());
        Ok(sum_p.powf(1.0 / p))
    }

    pub fn dot(&self, other: &Vector32) -> f32 {
        let n = self.len_internal();
        if n != other.len_internal() {
            return f32::NAN;
        }
        self.with_slice(|s1| {
            other.with_slice(|s2| {
                if n >= PAR_THRESHOLD_F32 {
                    s1.par_iter().zip(s2.par_iter()).map(|(&a, &b)| a * b).sum()
                } else {
                    s1.iter().zip(s2.iter()).map(|(&a, &b)| a * b).sum()
                }
            })
        })
    }

    // -----------------------------------------------------------------------
    // Predicates & Masking
    // -----------------------------------------------------------------------

    pub fn any(&self) -> bool { self.with_slice(|s| s.iter().any(|&x| x != 0.0)) }
    pub fn all(&self) -> bool { self.with_slice(|s| s.iter().all(|&x| x != 0.0)) }

    pub fn isnan(&self) -> Vec<bool> { self.with_slice(|s| s.iter().map(|x| x.is_nan()).collect()) }
    pub fn isfinite(&self) -> Vec<bool> { self.with_slice(|s| s.iter().map(|x| x.is_finite()).collect()) }
    pub fn isinf(&self) -> Vec<bool> { self.with_slice(|s| s.iter().map(|x| x.is_infinite()).collect()) }
    pub fn is_integer(&self) -> Vec<bool> { self.with_slice(|s| s.iter().map(|x| x.fract() == 0.0).collect()) }

    pub fn is_prime(&self) -> Vec<bool> {
        self.with_slice(|s| {
            s.iter().map(|&x| {
                let n = x.abs().round() as u64;
                if n < 2 { return false; }
                if n == 2 { return true; }
                if n % 2 == 0 { return false; }
                let limit = (n as f64).sqrt() as u64;
                (3..=limit).step_by(2).all(|i| n % i != 0)
            }).collect()
        })
    }

    pub fn gt_mask(&self, threshold: f32) -> Vector32 {
        self.map_internal(move |x| if x > threshold { 1.0 } else { 0.0 })
    }

    pub fn lt_mask(&self, threshold: f32) -> Vector32 {
        self.map_internal(move |x| if x < threshold { 1.0 } else { 0.0 })
    }

    pub fn eq_mask(&self, value: f32) -> Vector32 {
        self.map_internal(move |x| if x == value { 1.0 } else { 0.0 })
    }

    pub fn filter_gt(&self, threshold: f32) -> Vector32 {
        let mut out = Vec::new();
        self.with_slice(|s| {
            for &x in s {
                if x > threshold { out.push(x); }
            }
        });
        Vector32::new(out)
    }

    pub fn filter_lt(&self, threshold: f32) -> Vector32 {
        let mut out = Vec::new();
        self.with_slice(|s| {
            for &x in s {
                if x < threshold { out.push(x); }
            }
        });
        Vector32::new(out)
    }

    pub fn filter_by_mask(&self, mask: &Bound<'_, PyAny>) -> PyResult<Vector32> {
        let n = self.len_internal();
        if let Ok(vmask) = mask.extract::<PyRef<Vector32>>() {
            if vmask.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err("mask length must match vector length"));
            }
            let mut out = Vec::new();
            self.with_slice(|s| {
                vmask.with_slice(|m| {
                    for (&val, &m_val) in s.iter().zip(m.iter()) {
                        if m_val != 0.0 { out.push(val); }
                    }
                });
            });
            return Ok(Vector32::new(out));
        }
        let bool_mask: Vec<bool> = mask.extract()?;
        if bool_mask.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err("mask length must match vector length"));
        }
        let mut out = Vec::new();
        self.with_slice(|s| {
            for (&val, &m) in s.iter().zip(bool_mask.iter()) {
                if m { out.push(val); }
            }
        });
        Ok(Vector32::new(out))
    }

    pub fn where_(&self, mask: Vec<bool>, other: &Vector32) -> PyResult<Vector32> {
        let n = self.len_internal();
        if mask.len() != n || other.len_internal() != n {
            return Err(pyo3::exceptions::PyValueError::new_err("lengths must match"));
        }
        let data = self.with_slice(|s1| {
            other.with_slice(|s2| {
                s1.iter().zip(s2.iter()).zip(mask.iter()).map(|((&a, &b), &m)| if m { a } else { b }).collect()
            })
        });
        Ok(Vector32::new(data))
    }

    // -----------------------------------------------------------------------
    // Sorting, Dedup & Reordering
    // -----------------------------------------------------------------------

    /// Apply a Python callable elementwise: ``out[i] = f(self[i])``.
    ///
    /// Slower than native kernels (re-enters Python per element) but flexible;
    /// intended for small/medium vectors and ad-hoc transforms.
    pub fn map(&self, _py: Python<'_>, f: &Bound<'_, PyAny>) -> PyResult<Vector32> {
        let data: Vec<f32> = self.to_list();
        let mut out = Vec::with_capacity(data.len());
        for &x in &data {
            out.push(f.call1((x as f64,))?.extract::<f64>()? as f32);
        }
        Ok(Vector32::new(out))
    }

    /// Apply a binary Python callable pairwise: ``out[i] = f(a[i], b[i])``.
    ///
    /// Accepts a Vector32, Vector, or any float sequence as ``other``. Raises
    /// ``ValueError`` on length mismatch.
    pub fn zip_map(
        &self,
        _py: Python<'_>,
        other: &Bound<'_, PyAny>,
        f: &Bound<'_, PyAny>,
    ) -> PyResult<Vector32> {
        let b: Vec<f32> = if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            v.to_list()
        } else if let Ok(seq) = other.extract::<Vec<f64>>() {
            seq.iter().map(|&x| x as f32).collect()
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "Expected Vector32 or Sequence[float]",
            ));
        };
        let a: Vec<f32> = self.to_list();
        if a.len() != b.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Vectors must have the same length: {} vs {}",
                a.len(),
                b.len()
            )));
        }
        let mut out = Vec::with_capacity(a.len());
        for i in 0..a.len() {
            out.push(f.call1((a[i] as f64, b[i] as f64))?.extract::<f64>()? as f32);
        }
        Ok(Vector32::new(out))
    }

    pub fn sort(&self) -> Vector32 {
        let mut out = self.to_list();
        if out.len() >= PAR_THRESHOLD_F32 {
            out.par_sort_unstable_by_key(|&x| f32_to_sortable_u32(x));
        } else {
            out.sort_unstable_by_key(|&x| f32_to_sortable_u32(x));
        }
        Vector32::new(out)
    }

    pub fn sort_desc(&self) -> Vector32 {
        let mut out = self.to_list();
        if out.len() >= PAR_THRESHOLD_F32 {
            out.par_sort_unstable_by(|a, b| f32_to_sortable_u32(*b).cmp(&f32_to_sortable_u32(*a)));
        } else {
            out.sort_unstable_by(|a, b| f32_to_sortable_u32(*b).cmp(&f32_to_sortable_u32(*a)));
        }
        Vector32::new(out)
    }

    pub fn argsort(&self) -> Vec<usize> {
        let n = self.len_internal();
        let mut indices: Vec<usize> = (0..n).collect();
        self.with_slice(|s| {
            indices.sort_unstable_by_key(|&i| f32_to_sortable_u32(s[i]));
        });
        indices
    }

    pub fn reverse(&self) -> Vector32 {
        let mut v = self.to_list();
        v.reverse();
        Vector32::new(v)
    }

    #[pyo3(signature = (sorted = None))]
    pub fn unique(&self, sorted: Option<bool>) -> Vector32 {
        let should_sort = sorted.unwrap_or(true);
        if should_sort {
            let mut data = self.to_list();
            data.par_sort_unstable_by_key(|&x| f32_to_sortable_u32(x));
            data.dedup_by(|a, b| a.to_bits() == b.to_bits());
            Vector32::new(data)
        } else {
            let mut seen = std::collections::HashSet::new();
            let mut out = Vec::new();
            self.with_slice(|s| {
                for &val in s {
                    if seen.insert(val.to_bits()) {
                        out.push(val);
                    }
                }
            });
            Vector32::new(out)
        }
    }

    #[pyo3(signature = (k, largest = true))]
    pub fn topk(&self, k: usize, largest: Option<bool>) -> PyResult<(Vector32, Vec<usize>)> {
        let n = self.len_internal();
        if k == 0 || n == 0 {
            return Ok((Vector32::new(vec![]), vec![]));
        }
        let k_clamped = k.min(n);
        let is_largest = largest.unwrap_or(true);
        let mut idx_val: Vec<(usize, f32)> = self.with_slice(|s| {
            s.iter().enumerate().map(|(i, &v)| (i, v)).collect()
        });
        if is_largest {
            idx_val.select_nth_unstable_by(k_clamped - 1, |a, b| {
                f32_to_sortable_u32(b.1).cmp(&f32_to_sortable_u32(a.1))
            });
            idx_val[..k_clamped].sort_unstable_by(|a, b| {
                f32_to_sortable_u32(b.1).cmp(&f32_to_sortable_u32(a.1))
            });
        } else {
            idx_val.select_nth_unstable_by(k_clamped - 1, |a, b| {
                f32_to_sortable_u32(a.1).cmp(&f32_to_sortable_u32(b.1))
            });
            idx_val[..k_clamped].sort_unstable_by(|a, b| {
                f32_to_sortable_u32(a.1).cmp(&f32_to_sortable_u32(b.1))
            });
        }
        let top_vals: Vec<f32> = idx_val[..k_clamped].iter().map(|x| x.1).collect();
        let top_indices: Vec<usize> = idx_val[..k_clamped].iter().map(|x| x.0).collect();
        Ok((Vector32::new(top_vals), top_indices))
    }

    // -----------------------------------------------------------------------
    // Cumulative & Sequence Operations
    // -----------------------------------------------------------------------

    pub fn cumsum(&self) -> Vector32 {
        let mut acc = 0.0_f32;
        let data: Vec<f32> = self.with_slice(|s| {
            s.iter().map(|&x| { acc += x; acc }).collect()
        });
        Vector32::new(data)
    }

    pub fn cumprod(&self) -> Vector32 {
        let mut acc = 1.0_f32;
        let data: Vec<f32> = self.with_slice(|s| {
            s.iter().map(|&x| { acc *= x; acc }).collect()
        });
        Vector32::new(data)
    }

    pub fn diff(&self) -> Vector32 {
        let data: Vec<f32> = self.with_slice(|s| {
            if s.len() < 2 { vec![] } else { s.windows(2).map(|w| w[1] - w[0]).collect() }
        });
        Vector32::new(data)
    }

    pub fn head(&self, n: usize) -> Vector32 {
        let len = self.len_internal();
        let count = n.min(len);
        Vector32::new(self.with_slice(|s| s[..count].to_vec()))
    }

    pub fn tail(&self, n: usize) -> Vector32 {
        let len = self.len_internal();
        let count = n.min(len);
        Vector32::new(self.with_slice(|s| s[len - count..].to_vec()))
    }

    pub fn chunks(&self, chunk_size: usize) -> PyResult<Vec<Vector32>> {
        if chunk_size == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err("chunk_size must be > 0"));
        }
        Ok(self.with_slice(|s| {
            s.chunks(chunk_size).map(|c| Vector32::new(c.to_vec())).collect()
        }))
    }

    pub fn append(&self, val: f32) -> Vector32 {
        let mut v = self.to_list();
        v.push(val);
        Vector32::new(v)
    }

    pub fn extend(&self, other: &Vector32) -> Vector32 {
        let mut v = self.to_list();
        other.with_slice(|s| v.extend_from_slice(s));
        Vector32::new(v)
    }

    // -----------------------------------------------------------------------
    // Remaining parity methods (matching Vector f64 API exactly)
    // -----------------------------------------------------------------------

    /// Copy underlying data to a plain Vec<f32> (useful for benchmarking / interop).
    pub fn copy_to_vec(&self) -> Vec<f32> {
        self.with_slice(|s| s.to_vec())
    }

    /// Return a LazyPipeline over this vector's data (promoted to f64 for pipeline compatibility).
    pub fn lazy(&self) -> crate::scalar::LazyPipeline {
        let data_f64: Vec<f64> = self.with_slice(|s| s.iter().map(|&x| x as f64).collect());
        crate::scalar::from_shared_buffer(Arc::new(data_f64))
    }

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

    /// Filter this vector keeping only indices where ALL supplied f32 masks are non-zero.
    ///
    /// Each mask must have the same length as self. 1.0 = keep, 0.0 = discard.
    pub fn filter_by_masks(&self, py: Python<'_>, masks: Vec<PyRef<Vector32>>) -> PyResult<Vector32> {
        let n = self.len_internal();
        if masks.is_empty() {
            return Ok(self.clone());
        }
        for mask in &masks {
            if mask.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all mask lengths must match vector length",
                ));
            }
        }
        let this = self.clone();
        let owned_masks: Vec<Vector32> = masks.iter().map(|m| (*m).clone()).collect();

        py.allow_threads(move || {
            Ok(this.with_slice(|s| {
                let data: Vec<f32> = (0..n)
                    .filter(|&i| owned_masks.iter().all(|m| m.with_slice(|s2| s2[i] != 0.0)))
                    .map(|i| s[i])
                    .collect();
                Vector32::new(data)
            }))
        })
    }

    /// Fully-fused conditional filter — no intermediate mask allocations.
    ///
    /// Each condition is `(Vector32, operator_str, threshold_f32)`.
    /// Supported operators: "lt" (<), "gt" (>), "le" (<=), "ge" (>=), "eq" (==), "ne" (!=).
    /// `mode`: "all" (AND — default) or "any" (OR).
    #[pyo3(signature = (conditions, mode = "all"))]
    pub fn filter_where(
        &self,
        py: Python<'_>,
        conditions: Vec<(PyRef<Vector32>, String, f32)>,
        mode: &str,
    ) -> PyResult<Vector32> {
        let n = self.len_internal();
        if conditions.is_empty() {
            return Ok(self.clone());
        }
        for (vec, _, _) in &conditions {
            if vec.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all condition vectors must match data vector length",
                ));
            }
        }

        let parsed: Vec<(Arc<Vec<f32>>, u8, f32)> = conditions
            .iter()
            .map(|(vec, op, thresh)| {
                let op_code: u8 = match op.as_str() {
                    "lt" | "<"  => 0,
                    "gt" | ">"  => 1,
                    "le" | "<=" => 2,
                    "ge" | ">=" => 3,
                    "eq" | "==" => 4,
                    "ne" | "!=" => 5,
                    _ => return Err(pyo3::exceptions::PyValueError::new_err(
                        format!("Unknown operator '{}'. Use: lt, gt, le, ge, eq, ne", op),
                    )),
                };
                let arc = match &vec.storage {
                    VectorStorage32::Heap(arc) => Arc::clone(arc),
                    _ => Arc::new(vec.with_slice(|s| s.to_vec())),
                };
                Ok((arc, op_code, *thresh))
            })
            .collect::<PyResult<Vec<_>>>()?;

        let use_any = mode == "any";
        let this = self.clone();

        py.allow_threads(move || {
            let check = |i: usize| -> bool {
                let iter = parsed.iter().map(|(data, op, thresh)| {
                    let val = data[i];
                    match op {
                        0 => val < *thresh,
                        1 => val > *thresh,
                        2 => val <= *thresh,
                        3 => val >= *thresh,
                        4 => val == *thresh,
                        5 => val != *thresh,
                        _ => unreachable!(),
                    }
                });
                if use_any { iter.fold(false, |a, b| a || b) }
                else       { iter.fold(true,  |a, b| a && b) }
            };

            Ok(this.with_slice(|s| {
                let data: Vec<f32> = (0..n)
                    .filter(|&i| check(i))
                    .map(|i| s[i])
                    .collect();
                Vector32::new(data)
            }))
        })
    }

    /// Filter multiple Vector32s by the same conditions in a single pass.
    ///
    /// Checks conditions ONCE per element, then gathers from ALL data vectors.
    /// 4× faster than calling `filter_where` separately on each vector.
    #[staticmethod]
    #[pyo3(signature = (vectors, conditions, mode = "all"))]
    pub fn multi_filter_where(
        py: Python<'_>,
        vectors: Vec<PyRef<Vector32>>,
        conditions: Vec<(PyRef<Vector32>, String, f32)>,
        mode: &str,
    ) -> PyResult<Vec<Vector32>> {
        if vectors.is_empty() {
            return Ok(vec![]);
        }
        let n = vectors[0].len_internal();
        for v in &vectors {
            if v.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all data vectors must have the same length",
                ));
            }
        }
        for (cv, _, _) in &conditions {
            if cv.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all condition vectors must match data vector length",
                ));
            }
        }

        let parsed: Vec<(Arc<Vec<f32>>, u8, f32)> = conditions
            .iter()
            .map(|(vec, op, thresh)| {
                let op_code: u8 = match op.as_str() {
                    "lt" | "<"  => 0,
                    "gt" | ">"  => 1,
                    "le" | "<=" => 2,
                    "ge" | ">=" => 3,
                    "eq" | "==" => 4,
                    "ne" | "!=" => 5,
                    _ => return Err(pyo3::exceptions::PyValueError::new_err(
                        format!("Unknown operator '{}'. Use: lt, gt, le, ge, eq, ne", op),
                    )),
                };
                let arc = match &vec.storage {
                    VectorStorage32::Heap(arc) => Arc::clone(arc),
                    _ => Arc::new(vec.with_slice(|s| s.to_vec())),
                };
                Ok((arc, op_code, *thresh))
            })
            .collect::<PyResult<Vec<_>>>()?;

        let use_any = mode == "any";
        let data_vecs: Vec<Vector32> = vectors.iter().map(|v| (*v).clone()).collect();

        py.allow_threads(move || {
            let check = |i: usize| -> bool {
                let iter = parsed.iter().map(|(data, op, thresh)| {
                    let val = data[i];
                    match op {
                        0 => val < *thresh,
                        1 => val > *thresh,
                        2 => val <= *thresh,
                        3 => val >= *thresh,
                        4 => val == *thresh,
                        5 => val != *thresh,
                        _ => unreachable!(),
                    }
                });
                if use_any { iter.fold(false, |a, b| a || b) }
                else       { iter.fold(true,  |a, b| a && b) }
            };

            let valid: Vec<usize> = (0..n).filter(|&i| check(i)).collect();

            let results: Vec<Vector32> = data_vecs.iter()
                .map(|dv| {
                    dv.with_slice(|s| {
                        let filtered: Vec<f32> = valid.iter().map(|&i| s[i]).collect();
                        Vector32::new(filtered)
                    })
                })
                .collect();

            Ok(results)
        })
    }
}

