// src/vector/vector32.rs
// ============================================================================
// Single-Precision (f32) High-Performance 1D Numeric Vector Container.
//
// Optimized for 8-lane AVX2 SIMD vectorization and 2x memory throughput.
// Features 64-element zero-allocation inline stack storage and Rayon parallel heap.
// ============================================================================

use std::sync::Arc;
use pyo3::prelude::*;
use pyo3::types::PyList;
use rayon::prelude::*;
use numpy::{PyArray1, PyReadonlyArrayDyn};

use super::kernels;
use super::core::Vector;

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

    #[inline(always)]
    pub fn len_internal(&self) -> usize {
        match &self.storage {
            VectorStorage32::Inline(_, len) => *len,
            VectorStorage32::Heap(arc) => arc.len(),
        }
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

    #[inline]
    pub fn map_internal<F: Fn(f32) -> f32 + Sync + Send + Copy>(&self, f: F) -> Self {
        self.with_slice(|s| {
            let out = kernels::apply_kernel_f32(s, f);
            Vector32::new(out)
        })
    }

    #[inline]
    pub fn zip_map_internal<F: Fn(f32, f32) -> f32 + Sync + Send + Copy>(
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
                    let chunk_size = (n / rayon::current_num_threads()).max(8192);
                    let mut out = vec![0.0_f32; n];
                    out.par_chunks_mut(chunk_size)
                        .zip(s1.par_chunks(chunk_size))
                        .zip(s2.par_chunks(chunk_size))
                        .for_each(|((dst, c1), c2)| {
                            let len = c1.len();
                            let p1 = c1.as_ptr();
                            let p2 = c2.as_ptr();
                            let dp = dst.as_mut_ptr();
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
                        });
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
            return Ok(v64.with_slice(|s| {
                let f32_vec: Vec<f32> = s.iter().map(|&x| x as f32).collect();
                Vector32::new(f32_vec)
            }));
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

    #[getter]
    pub fn dtype(&self) -> &str {
        "float32"
    }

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

    pub fn to_numpy<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.with_slice(|s| PyArray1::from_slice(py, s))
    }

    pub fn to_list(&self) -> Vec<f32> {
        self.with_slice(|s| s.to_vec())
    }

    pub fn to_f64(&self) -> Vector {
        self.with_slice(|s| {
            let f64_vec: Vec<f64> = s.iter().map(|&x| x as f64).collect();
            Vector::new(f64_vec)
        })
    }

    pub fn astype(&self, dtype: &str) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            match dtype.to_lowercase().as_str() {
                "float32" | "f32" => Ok(self.clone().into_py(py)),
                "float64" | "f64" | "float" => Ok(self.to_f64().into_py(py)),
                _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unsupported dtype: '{}'. Choose 'float32' or 'float64'",
                    dtype
                ))),
            }
        })
    }

    pub fn __len__(&self) -> usize {
        self.len_internal()
    }

    pub fn __repr__(&self) -> String {
        let n = self.len_internal();
        if n == 0 {
            return "Vector32([])".to_string();
        }
        self.with_slice(|s| {
            if n <= 6 {
                let items: Vec<String> = s.iter().map(|x| format!("{:.4}", x)).collect();
                format!("Vector32([{}], dtype=float32)", items.join(", "))
            } else {
                let head: Vec<String> = s[..3].iter().map(|x| format!("{:.4}", x)).collect();
                let tail: Vec<String> = s[n - 3..].iter().map(|x| format!("{:.4}", x)).collect();
                format!(
                    "Vector32([{}, ..., {}], length={}, dtype=float32)",
                    head.join(", "),
                    tail.join(", "),
                    n
                )
            }
        })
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

    // --- In-place mutation operations ---

    pub fn add_(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<Vector32>> {
        if let Ok(scalar) = other.extract::<f32>() {
            self.with_mut_slice(|s| {
                kernels::apply_kernel_inplace_f32(s, move |x| x + scalar);
            });
        } else if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            if self.len_internal() != v.len_internal() {
                return Err(pyo3::exceptions::PyValueError::new_err("Vector lengths must match"));
            }
            let n = self.len_internal();
            self.with_mut_slice(|s1| {
                v.with_slice(|s2| {
                    if n >= PAR_THRESHOLD_F32 {
                        let chunk_size = (n / rayon::current_num_threads()).max(8192);
                        s1.par_chunks_mut(chunk_size)
                            .zip(s2.par_chunks(chunk_size))
                            .for_each(|(c1, c2)| {
                                for i in 0..c1.len() {
                                    c1[i] += c2[i];
                                }
                            });
                    } else {
                        for i in 0..n {
                            s1[i] += s2[i];
                        }
                    }
                });
            });
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector32"));
        }
        Py::new(py, self.clone())
    }

    pub fn sub_(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<Vector32>> {
        if let Ok(scalar) = other.extract::<f32>() {
            self.with_mut_slice(|s| {
                kernels::apply_kernel_inplace_f32(s, move |x| x - scalar);
            });
        } else if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            if self.len_internal() != v.len_internal() {
                return Err(pyo3::exceptions::PyValueError::new_err("Vector lengths must match"));
            }
            let n = self.len_internal();
            self.with_mut_slice(|s1| {
                v.with_slice(|s2| {
                    for i in 0..n {
                        s1[i] -= s2[i];
                    }
                });
            });
        }
        Py::new(py, self.clone())
    }

    pub fn mul_(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<Vector32>> {
        if let Ok(scalar) = other.extract::<f32>() {
            self.with_mut_slice(|s| {
                kernels::apply_kernel_inplace_f32(s, move |x| x * scalar);
            });
        } else if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            if self.len_internal() != v.len_internal() {
                return Err(pyo3::exceptions::PyValueError::new_err("Vector lengths must match"));
            }
            let n = self.len_internal();
            self.with_mut_slice(|s1| {
                v.with_slice(|s2| {
                    for i in 0..n {
                        s1[i] *= s2[i];
                    }
                });
            });
        }
        Py::new(py, self.clone())
    }

    pub fn div_(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<Vector32>> {
        if let Ok(scalar) = other.extract::<f32>() {
            self.with_mut_slice(|s| {
                kernels::apply_kernel_inplace_f32(s, move |x| x / scalar);
            });
        } else if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            if self.len_internal() != v.len_internal() {
                return Err(pyo3::exceptions::PyValueError::new_err("Vector lengths must match"));
            }
            let n = self.len_internal();
            self.with_mut_slice(|s1| {
                v.with_slice(|s2| {
                    for i in 0..n {
                        s1[i] /= s2[i];
                    }
                });
            });
        }
        Py::new(py, self.clone())
    }

    pub fn sin_(&mut self, py: Python<'_>) -> PyResult<Py<Vector32>> {
        self.with_mut_slice(|s| {
            kernels::apply_kernel_inplace_f32(s, kernels::fast_sin_f32);
        });
        Py::new(py, self.clone())
    }

    pub fn cos_(&mut self, py: Python<'_>) -> PyResult<Py<Vector32>> {
        self.with_mut_slice(|s| {
            kernels::apply_kernel_inplace_f32(s, kernels::fast_cos_f32);
        });
        Py::new(py, self.clone())
    }

    pub fn exp_(&mut self, py: Python<'_>) -> PyResult<Py<Vector32>> {
        self.with_mut_slice(|s| {
            kernels::apply_kernel_inplace_f32(s, kernels::fast_exp_f32);
        });
        Py::new(py, self.clone())
    }

    pub fn sqrt_(&mut self, py: Python<'_>) -> PyResult<Py<Vector32>> {
        self.with_mut_slice(|s| {
            kernels::apply_kernel_inplace_f32(s, kernels::fast_sqrt_f32);
        });
        Py::new(py, self.clone())
    }

    // --- Out-of-place arithmetic ---

    pub fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Vector32> {
        if let Ok(scalar) = other.extract::<f32>() {
            Ok(self.map_internal(move |x| x + scalar))
        } else if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            self.zip_map_internal(&v, |a, b| a + b)
        } else {
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for +"))
        }
    }

    pub fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Vector32> {
        if let Ok(scalar) = other.extract::<f32>() {
            Ok(self.map_internal(move |x| x - scalar))
        } else if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            self.zip_map_internal(&v, |a, b| a - b)
        } else {
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for -"))
        }
    }

    pub fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Vector32> {
        if let Ok(scalar) = other.extract::<f32>() {
            Ok(self.map_internal(move |x| x * scalar))
        } else if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            self.zip_map_internal(&v, |a, b| a * b)
        } else {
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for *"))
        }
    }

    pub fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Vector32> {
        if let Ok(scalar) = other.extract::<f32>() {
            Ok(self.map_internal(move |x| x / scalar))
        } else if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            self.zip_map_internal(&v, |a, b| a / b)
        } else {
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for /"))
        }
    }

    pub fn __neg__(&self) -> Vector32 {
        self.map_internal(|x| -x)
    }

    pub fn sin(&self) -> Vector32 {
        self.map_internal(kernels::fast_sin_f32)
    }

    pub fn cos(&self) -> Vector32 {
        self.map_internal(kernels::fast_cos_f32)
    }

    pub fn exp(&self) -> Vector32 {
        self.map_internal(kernels::fast_exp_f32)
    }

    pub fn sqrt(&self) -> Vector32 {
        self.map_internal(kernels::fast_sqrt_f32)
    }

    pub fn clamp(&self, min_val: f32, max_val: f32) -> Vector32 {
        self.map_internal(move |x| x.clamp(min_val, max_val))
    }

    // --- Reductions ---

    pub fn sum(&self) -> f32 {
        self.with_slice(|s| {
            if s.len() >= PAR_THRESHOLD_F32 {
                s.par_iter().copied().sum()
            } else {
                s.iter().copied().sum()
            }
        })
    }

    pub fn mean(&self) -> PyResult<f32> {
        let n = self.len_internal();
        if n == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err("Cannot compute mean of empty Vector32"));
        }
        Ok(self.sum() / (n as f32))
    }

    pub fn dot(&self, other: &Vector32) -> PyResult<f32> {
        let n = self.len_internal();
        if n != other.len_internal() {
            return Err(pyo3::exceptions::PyValueError::new_err("Vectors must have the same length"));
        }
        self.with_slice(|s1| {
            other.with_slice(|s2| {
                if n >= PAR_THRESHOLD_F32 {
                    Ok(s1.par_iter().zip(s2.par_iter()).map(|(&a, &b)| a * b).sum())
                } else {
                    Ok(s1.iter().zip(s2.iter()).map(|(&a, &b)| a * b).sum())
                }
            })
        })
    }

    // --- Sorting ---

    pub fn sort(&self) -> Vector32 {
        let mut out = self.to_list();
        let n = out.len();
        if n >= PAR_THRESHOLD_F32 {
            out.par_sort_unstable_by_key(|&x| f32_to_sortable_u32(x));
        } else {
            out.sort_unstable_by_key(|&x| f32_to_sortable_u32(x));
        }
        Vector32::new(out)
    }

    pub fn sort_desc(&self) -> Vector32 {
        let mut out = self.to_list();
        let n = out.len();
        if n >= PAR_THRESHOLD_F32 {
            out.par_sort_unstable_by(|a, b| {
                f32_to_sortable_u32(*b).cmp(&f32_to_sortable_u32(*a))
            });
        } else {
            out.sort_unstable_by(|a, b| {
                f32_to_sortable_u32(*b).cmp(&f32_to_sortable_u32(*a))
            });
        }
        Vector32::new(out)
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
}
