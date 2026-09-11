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

use super::core::Vector;
use super::vector32::Vector32;

const INLINE_MAX_I64: usize = 32;
const PAR_THRESHOLD_I64: usize = 8_192;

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

#[pymethods]
impl VectorInt {
    #[new]
    #[pyo3(signature = (data = None))]
    pub fn py_new(_py: Python<'_>, data: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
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
                    out.push(fval as i64);
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err("Expected int or float sequence"));
                }
            }
            return Ok(VectorInt::new(out));
        }

        // Fast path 3: NumPy i64 array
        if let Ok(np_arr) = data.extract::<PyReadonlyArrayDyn<i64>>() {
            if let Ok(slice) = np_arr.as_slice() {
                return Ok(VectorInt::from_slice(slice));
            }
        }

        // Fast path 4: NumPy f64 array (truncate to int)
        if let Ok(np_arr) = data.extract::<PyReadonlyArrayDyn<f64>>() {
            if let Ok(slice) = np_arr.as_slice() {
                let int_vec: Vec<i64> = slice.iter().map(|&x| x as i64).collect();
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
    pub fn shape(&self) -> Vec<usize> { vec![self.len_internal()] }

    #[getter]
    pub fn size(&self) -> usize { self.len_internal() }

    #[getter]
    pub fn ndim(&self) -> usize { 1 }

    // ── Static Constructors ─────────────────────────────────────────────────

    #[staticmethod]
    #[pyo3(signature = (n))]
    pub fn zeros(n: usize) -> VectorInt { VectorInt::zeros_internal(n) }

    #[staticmethod]
    #[pyo3(signature = (n))]
    pub fn ones(n: usize) -> VectorInt { VectorInt::ones_internal(n) }

    #[staticmethod]
    #[pyo3(signature = (n, val))]
    pub fn full(n: usize, val: i64) -> VectorInt { VectorInt::full_internal(n, val) }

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

    // ── Conversion ──────────────────────────────────────────────────────────

    pub fn to_f64(&self) -> Vector {
        self.with_slice(|s| {
            let f64_vec: Vec<f64> = s.iter().map(|&x| x as f64).collect();
            Vector::new(f64_vec)
        })
    }

    pub fn to_f32(&self) -> Vector32 {
        self.with_slice(|s| {
            let f32_vec: Vec<f32> = s.iter().map(|&x| x as f32).collect();
            Vector32::new(f32_vec)
        })
    }

    pub fn astype(&self, dtype: &str) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            match dtype.to_lowercase().as_str() {
                "int64" | "i64" | "int" => Ok(self.clone().into_py(py)),
                "float64" | "f64" | "float" | "double" => Ok(self.to_f64().into_py(py)),
                "float32" | "f32" | "single" => Ok(self.to_f32().into_py(py)),
                _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unsupported dtype: '{}'. Choose 'int64', 'float64', or 'float32'",
                    dtype
                ))),
            }
        })
    }

    // ── Sequence Protocol ───────────────────────────────────────────────────

    pub fn __len__(&self) -> usize { self.len_internal() }

    pub fn __repr__(&self) -> String {
        self.with_slice(|s| {
            let strs: Vec<String> = s.iter().map(|x| x.to_string()).collect();
            format!("VectorInt([{}], dtype=int64)", strs.join(", "))
        })
    }

    pub fn __str__(&self) -> String { self.__repr__() }

    pub fn copy(&self) -> VectorInt { self.clone() }

    pub fn to_list(&self) -> Vec<i64> { self.to_list_internal() }

    pub fn tolist(&self) -> Vec<i64> { self.to_list_internal() }

    // ── Item Access ─────────────────────────────────────────────────────────

    pub fn __getitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(idx) = key.extract::<isize>() {
                let len = self.len_internal() as isize;
                let actual = if idx < 0 { len + idx } else { idx };
                if actual < 0 || actual >= len {
                    return Err(pyo3::exceptions::PyIndexError::new_err("Index out of range"));
                }
                return Ok(self.with_slice(|s| s[actual as usize].into_py(py)));
            }
            if let Ok(slice) = key.downcast::<pyo3::types::PySlice>() {
                let len = self.len_internal();
                let indices = slice.indices(len as isize)?;
                let start = indices.start.max(0) as usize;
                let stop = (indices.stop.max(0) as usize).min(len);
                let step = indices.step as usize;
                if step == 0 {
                    return Err(pyo3::exceptions::PyValueError::new_err("Slice step cannot be zero"));
                }
                return self.with_slice(|s| {
                    let out: Vec<i64> = (start..stop).step_by(step).map(|i| s[i]).collect();
                    Ok(VectorInt::new(out).into_py(py))
                });
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Index must be int or slice"))
        })
    }

    // ── In-Place Arithmetic ─────────────────────────────────────────────────

    pub fn add_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        let mut slf_mut = slf.borrow_mut();
        if let Ok(s) = other.extract::<i64>() {
            slf_mut.with_mut_slice(|slice| { for x in slice.iter_mut() { *x += s; } });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
            let v_len = v.len_internal();
            let slf_len = slf_mut.len_internal();
            if v_len != slf_len {
                drop(slf_mut);
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                slf_mut.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) { *a += *b; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        drop(slf_mut);
        Err(pyo3::exceptions::PyTypeError::new_err("Expected int or VectorInt"))
    }

    pub fn sub_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        let mut slf_mut = slf.borrow_mut();
        if let Ok(s) = other.extract::<i64>() {
            slf_mut.with_mut_slice(|slice| { for x in slice.iter_mut() { *x -= s; } });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
            let v_len = v.len_internal();
            let slf_len = slf_mut.len_internal();
            if v_len != slf_len {
                drop(slf_mut);
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                slf_mut.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) { *a -= *b; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        drop(slf_mut);
        Err(pyo3::exceptions::PyTypeError::new_err("Expected int or VectorInt"))
    }

    pub fn mul_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        let mut slf_mut = slf.borrow_mut();
        if let Ok(s) = other.extract::<i64>() {
            slf_mut.with_mut_slice(|slice| { for x in slice.iter_mut() { *x *= s; } });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
            let v_len = v.len_internal();
            let slf_len = slf_mut.len_internal();
            if v_len != slf_len {
                drop(slf_mut);
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                slf_mut.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) { *a *= *b; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        drop(slf_mut);
        Err(pyo3::exceptions::PyTypeError::new_err("Expected int or VectorInt"))
    }

    pub fn div_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        let mut slf_mut = slf.borrow_mut();
        if let Ok(s) = other.extract::<i64>() {
            if s == 0 {
                drop(slf_mut);
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err("Division by zero"));
            }
            slf_mut.with_mut_slice(|slice| { for x in slice.iter_mut() { *x /= s; } });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
            let v_len = v.len_internal();
            let slf_len = slf_mut.len_internal();
            if v_len != slf_len {
                drop(slf_mut);
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                slf_mut.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) {
                        if *b == 0 { *a = 0; } else { *a /= *b; }
                    }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        drop(slf_mut);
        Err(pyo3::exceptions::PyTypeError::new_err("Expected int or VectorInt"))
    }

    // ── Binary Operators ────────────────────────────────────────────────────

    pub fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(_a) = other.extract::<PyRef<super::super::array::core::Array>>() {
                return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
            }
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.map_internal(move |x| x + s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a + b)?.into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| x + s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| x + y)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                let a = self.to_f32();
                return Ok(a.zip_map_internal(&v, |x, y| x + y)?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for +"))
        })
    }

    pub fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__add__(other)
    }

    pub fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(_a) = other.extract::<PyRef<super::super::array::core::Array>>() {
                return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
            }
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.map_internal(move |x| x - s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a - b)?.into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| x - s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| x - y)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                let a = self.to_f32();
                return Ok(a.zip_map_internal(&v, |x, y| x - y)?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for -"))
        })
    }

    pub fn __rsub__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.map_internal(move |x| s - x).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(v.zip_map_internal(self, |a, b| a - b)?.into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                let a = self.to_f64();
                return Ok(a.map_internal(move |x| s - x).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(v.zip_map_internal(&a, |x, y| x - y)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                let a = self.to_f32();
                return Ok(v.zip_map_internal(&a, |x, y| x - y)?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for -"))
        })
    }

    pub fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(_a) = other.extract::<PyRef<super::super::array::core::Array>>() {
                return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
            }
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.map_internal(move |x| x * s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a * b)?.into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| x * s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| x * y)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                let a = self.to_f32();
                return Ok(a.zip_map_internal(&v, |x, y| x * y)?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for *"))
        })
    }

    pub fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__mul__(other)
    }

    /// True division (`/`) always returns float Vector.
    pub fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(_a) = other.extract::<PyRef<super::super::array::core::Array>>() {
                return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
            }
            let a = self.to_f64();
            if let Ok(s) = other.extract::<f64>() {
                if s == 0.0 {
                    return Err(pyo3::exceptions::PyZeroDivisionError::new_err("Division by zero"));
                }
                return Ok(a.map_internal(move |x| x / s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                return Ok(a.zip_map_internal(&v, |x, y| {
                    if y == 0.0 { f64::NAN } else { x / y }
                })?.into_py(py));
            }
            if let Ok(s) = other.extract::<i64>() {
                if s == 0 {
                    return Err(pyo3::exceptions::PyZeroDivisionError::new_err("Division by zero"));
                }
                let sf = s as f64;
                return Ok(a.map_internal(move |x| x / sf).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                let b = v.to_f64();
                return Ok(a.zip_map_internal(&b, |x, y| {
                    if y == 0.0 { f64::NAN } else { x / y }
                })?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                let b = v.to_f64();
                return Ok(a.zip_map_internal(&b, |x, y| {
                    if y == 0.0 { f64::NAN } else { x / y }
                })?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for /"))
        })
    }

    pub fn __rtruediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            let a = self.to_f64();
            if let Ok(s) = other.extract::<f64>() {
                return Ok(a.map_internal(move |x| s / x).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                return Ok(v.zip_map_internal(&a, |x, y| x / y)?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for /"))
        })
    }

    /// Floor division (`//`) returns VectorInt for int args, Vector for float args.
    pub fn __floordiv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i64>() {
                if s == 0 {
                    return Err(pyo3::exceptions::PyZeroDivisionError::new_err("Division by zero"));
                }
                return Ok(self.map_internal(move |x| x / s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(self.zip_map_internal(&v, |a, b| {
                    if b == 0 { 0 } else { a / b }
                })?.into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                let a = self.to_f64();
                return Ok(a.map_internal(move |x| (x / s).floor()).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| (x / y).floor())?.into_py(py));
            }
            if let Ok(v32) = other.extract::<PyRef<super::vector32::Vector32>>() {
                let a = self.to_f64();
                let b = v32.to_f64();
                return Ok(a.zip_map_internal(&b, |x, y| (x / y).floor())?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for //"))
        })
    }

    pub fn __rfloordiv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.map_internal(move |x| s / x).into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                let a = self.to_f64();
                return Ok(a.map_internal(move |x| (s / x).floor()).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(v.zip_map_internal(&a, |x, y| (x / y).floor())?.into_py(py));
            }
            if let Ok(v32) = other.extract::<PyRef<super::vector32::Vector32>>() {
                let a = self.to_f64();
                let b = v32.to_f64();
                return Ok(b.zip_map_internal(&a, |x, y| (x / y).floor())?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for //"))
        })
    }

    pub fn __mod__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i64>() {
                if s == 0 {
                    return Err(pyo3::exceptions::PyZeroDivisionError::new_err("Modulo by zero"));
                }
                return Ok(self.map_internal(move |x| x % s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(self.zip_map_internal(&v, |a, b| {
                    if b == 0 { 0 } else { a % b }
                })?.into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                let a = self.to_f64();
                return Ok(a.map_internal(move |x| x % s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| x % y)?.into_py(py));
            }
            if let Ok(v32) = other.extract::<PyRef<super::vector32::Vector32>>() {
                let a = self.to_f64();
                let b = v32.to_f64();
                return Ok(a.zip_map_internal(&b, |x, y| x % y)?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for %"))
        })
    }

    pub fn __rmod__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.map_internal(move |x| s % x).into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                let a = self.to_f64();
                return Ok(a.map_internal(move |x| s % x).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(v.zip_map_internal(&a, |x, y| x % y)?.into_py(py));
            }
            if let Ok(v32) = other.extract::<PyRef<super::vector32::Vector32>>() {
                let a = self.to_f64();
                let b = v32.to_f64();
                return Ok(b.zip_map_internal(&a, |x, y| x % y)?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for %"))
        })
    }

    /// Power (`**`) — exponent must be non-negative for integer output.
    pub fn __pow__(&self, other: &Bound<'_, PyAny>, _modulus: Option<&Bound<'_, PyAny>>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(exp) = other.extract::<u32>() {
                return Ok(self.map_internal(move |x| x.pow(exp)).into_py(py));
            }
            if let Ok(exp) = other.extract::<i64>() {
                if exp < 0 {
                    return Ok(self.to_f64().map_internal(move |x| x.powf(exp as f64)).into_py(py));
                }
                return Ok(self.map_internal(move |x| x.pow(exp as u32)).into_py(py));
            }
            if let Ok(exp) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| x.powf(exp)).into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for **"))
        })
    }

    pub fn __neg__(&self) -> VectorInt { self.map_internal(|x| -x) }

    pub fn __pos__(&self) -> VectorInt { self.clone() }

    pub fn __abs__(&self) -> VectorInt { self.map_internal(|x| x.abs()) }

    // ── Bitwise Operators ───────────────────────────────────────────────────

    pub fn __and__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.map_internal(move |x| x & s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a & b)?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for &"))
        })
    }

    pub fn __or__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.map_internal(move |x| x | s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a | b)?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for |"))
        })
    }

    pub fn __xor__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.map_internal(move |x| x ^ s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a ^ b)?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for ^"))
        })
    }

    pub fn __lshift__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<u32>() {
                return Ok(self.map_internal(move |x| x << s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a << b as u32)?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for <<"))
        })
    }

    pub fn __rshift__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<u32>() {
                return Ok(self.map_internal(move |x| x >> s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a >> b as u32)?.into_py(py));
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Unsupported operand type for >>"))
        })
    }

    pub fn __invert__(&self) -> VectorInt { self.map_internal(|x| !x) }

    // ── Named Aliases ───────────────────────────────────────────────────────

    pub fn add(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__add__(other) }
    pub fn sub(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__sub__(other) }
    pub fn mul(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__mul__(other) }
    pub fn div(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__truediv__(other) }
    pub fn floordiv(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__floordiv__(other) }
    pub fn modulo(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__mod__(other) }

    // ── Reductions ──────────────────────────────────────────────────────────

    pub fn sum(&self) -> i64 {
        self.with_slice(|s| {
            if s.len() >= PAR_THRESHOLD_I64 {
                s.par_iter().copied().sum()
            } else {
                s.iter().copied().sum()
            }
        })
    }

    pub fn prod(&self) -> i64 {
        self.with_slice(|s| {
            if s.len() >= PAR_THRESHOLD_I64 {
                s.par_iter().copied().product()
            } else {
                s.iter().copied().product()
            }
        })
    }

    pub fn min(&self) -> PyResult<i64> {
        if self.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err("min() called on empty VectorInt"));
        }
        Ok(self.with_slice(|s| {
            if s.len() >= PAR_THRESHOLD_I64 {
                *s.par_iter().min().unwrap_or(&0)
            } else {
                *s.iter().min().unwrap_or(&0)
            }
        }))
    }

    pub fn max(&self) -> PyResult<i64> {
        if self.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err("max() called on empty VectorInt"));
        }
        Ok(self.with_slice(|s| {
            if s.len() >= PAR_THRESHOLD_I64 {
                *s.par_iter().max().unwrap_or(&0)
            } else {
                *s.iter().max().unwrap_or(&0)
            }
        }))
    }

    pub fn argmin(&self) -> isize {
        self.with_slice(|s| {
            if s.is_empty() { return -1; }
            let mut min_idx = 0;
            let mut min_val = s[0];
            for (i, &val) in s.iter().enumerate().skip(1) {
                if val < min_val { min_val = val; min_idx = i; }
            }
            min_idx as isize
        })
    }

    pub fn argmax(&self) -> isize {
        self.with_slice(|s| {
            if s.is_empty() { return -1; }
            let mut max_idx = 0;
            let mut max_val = s[0];
            for (i, &val) in s.iter().enumerate().skip(1) {
                if val > max_val { max_val = val; max_idx = i; }
            }
            max_idx as isize
        })
    }

    // ── Sorting ─────────────────────────────────────────────────────────────

    pub fn sort(&self) -> VectorInt {
        self.with_slice(|s| {
            let mut out = s.to_vec();
            out.sort_unstable();
            VectorInt::new(out)
        })
    }

    pub fn sort_desc(&self) -> VectorInt {
        self.with_slice(|s| {
            let mut out = s.to_vec();
            out.sort_unstable_by(|a, b| b.cmp(a));
            VectorInt::new(out)
        })
    }

    pub fn argsort(&self) -> Vec<usize> {
        self.with_slice(|s| {
            let mut idx: Vec<usize> = (0..s.len()).collect();
            idx.sort_unstable_by(|&a, &b| s[a].cmp(&s[b]));
            idx
        })
    }

    pub fn reverse(&self) -> VectorInt {
        self.with_slice(|s| {
            let out: Vec<i64> = s.iter().rev().cloned().collect();
            VectorInt::new(out)
        })
    }

    // ── Predicates ──────────────────────────────────────────────────────────

    pub fn any(&self) -> bool {
        self.with_slice(|s| s.iter().any(|&x| x != 0))
    }

    pub fn all(&self) -> bool {
        self.with_slice(|s| s.iter().all(|&x| x != 0))
    }

    pub fn is_zero(&self) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|&x| x == 0).collect())
    }

    pub fn is_positive(&self) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|&x| x > 0).collect())
    }

    pub fn is_negative(&self) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|&x| x < 0).collect())
    }

    // ── Functional ──────────────────────────────────────────────────────────

    pub fn map(&self, f: &Bound<'_, PyAny>) -> PyResult<VectorInt> {
        self.with_slice(|s| {
            let out: Vec<i64> = s.iter()
                .map(|&x| f.call1((x,))?.extract::<i64>())
                .collect::<PyResult<Vec<i64>>>()?;
            Ok(VectorInt::new(out))
        })
    }

    pub fn zip_map(&self, other: &VectorInt, f: &Bound<'_, PyAny>) -> PyResult<VectorInt> {
        self.with_slice(|a| {
            other.with_slice(|b| {
                let out: Vec<i64> = a.iter().zip(b.iter())
                    .map(|(&x, &y)| f.call1((x, y))?.extract::<i64>())
                    .collect::<PyResult<Vec<i64>>>()?;
                Ok(VectorInt::new(out))
            })
        })
    }

    pub fn cumulative_sum(&self) -> VectorInt {
        self.with_slice(|s| {
            let mut prefix = Vec::with_capacity(s.len());
            let mut acc = 0_i64;
            for &x in s {
                acc += x;
                prefix.push(acc);
            }
            VectorInt::new(prefix)
        })
    }

    pub fn cumulative_product(&self) -> VectorInt {
        self.with_slice(|s| {
            let mut prefix = Vec::with_capacity(s.len());
            let mut acc = 1_i64;
            for &x in s {
                acc *= x;
                prefix.push(acc);
            }
            VectorInt::new(prefix)
        })
    }

    // ── Contains ────────────────────────────────────────────────────────────

    pub fn __contains__(&self, val: i64) -> bool {
        self.with_slice(|s| s.contains(&val))
    }

    // ── Setitem ─────────────────────────────────────────────────────────────

    pub fn __setitem__(&mut self, key: &Bound<'_, PyAny>, val: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(idx) = key.extract::<isize>() {
            let len = self.len_internal() as isize;
            let actual = if idx < 0 { len + idx } else { idx };
            if actual < 0 || actual >= len {
                return Err(pyo3::exceptions::PyIndexError::new_err("Index out of range"));
            }
            let ival = if let Ok(i) = val.extract::<i64>() {
                i
            } else if let Ok(f) = val.extract::<f64>() {
                f as i64
            } else {
                return Err(pyo3::exceptions::PyTypeError::new_err("Expected int or float"));
            };
            self.with_mut_slice(|s| { s[actual as usize] = ival; });
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Index must be int"))
    }

    // ── NumPy Interop ───────────────────────────────────────────────────────

    #[pyo3(signature = (dtype=None, copy=None))]
    pub fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let np = py.import("numpy")?;
        let list = self.to_list_internal();
        let arr = np.call_method1("array", (list,))?;
        if let Some(dt) = dtype {
            let kwargs = pyo3::types::PyDict::new(py);
            kwargs.set_item("dtype", dt)?;
            if let Some(c) = copy {
                kwargs.set_item("copy", c)?;
            }
            return arr.call_method("__array__", (), Some(&kwargs));
        }
        Ok(arr)
    }

    pub fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let np = py.import("numpy")?;
        let list = self.to_list_internal();
        np.call_method1("array", (list, "int64"))
    }

    // ── Diff, Dot ───────────────────────────────────────────────────────────

    #[pyo3(signature = (n = 1))]
    pub fn diff(&self, n: usize) -> VectorInt {
        self.with_slice(|s| {
            let mut data = s.to_vec();
            for _ in 0..n {
                if data.len() <= 1 { break; }
                let mut new_data = Vec::with_capacity(data.len() - 1);
                for i in 1..data.len() {
                    new_data.push(data[i] - data[i - 1]);
                }
                data = new_data;
            }
            VectorInt::new(data)
        })
    }

    pub fn dot(&self, other: &VectorInt) -> PyResult<i64> {
        let a_len = self.len_internal();
        let b_len = other.len_internal();
        if a_len != b_len {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Length mismatch: {} vs {}", a_len, b_len
            )));
        }
        Ok(self.with_slice(|a| {
            other.with_slice(|b| {
                if a_len >= PAR_THRESHOLD_I64 {
                    a.par_iter().zip(b.par_iter()).map(|(&x, &y)| x * y).sum()
                } else {
                    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
                }
            })
        }))
    }

    // ── Head / Tail ─────────────────────────────────────────────────────────

    pub fn head(&self, n: usize) -> VectorInt {
        self.with_slice(|s| {
            let end = n.min(s.len());
            VectorInt::from_slice(&s[..end])
        })
    }

    pub fn tail(&self, n: usize) -> VectorInt {
        self.with_slice(|s| {
            let start = s.len().saturating_sub(n);
            VectorInt::from_slice(&s[start..])
        })
    }

    // ── Unique / TopK ───────────────────────────────────────────────────────

    pub fn unique(&self) -> VectorInt {
        self.with_slice(|s| {
            let mut sorted = s.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            VectorInt::new(sorted)
        })
    }

    pub fn topk(&self, k: usize) -> PyResult<(VectorInt, Vec<usize>)> {
        if k > self.len_internal() {
            return Err(pyo3::exceptions::PyValueError::new_err("k exceeds vector length"));
        }
        self.with_slice(|s| {
            let mut idx: Vec<usize> = (0..s.len()).collect();
            idx.sort_unstable_by(|&a, &b| s[b].cmp(&s[a]));
            let top_indices = idx[..k].to_vec();
            let top_values: Vec<i64> = top_indices.iter().map(|&i| s[i]).collect();
            Ok((VectorInt::new(top_values), top_indices))
        })
    }

    // ── Filtering & Masking ─────────────────────────────────────────────────

    pub fn eq_mask(&self, val: i64) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|&x| x == val).collect())
    }

    pub fn gt_mask(&self, val: i64) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|&x| x > val).collect())
    }

    pub fn lt_mask(&self, val: i64) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|&x| x < val).collect())
    }

    pub fn filter_gt(&self, val: i64) -> VectorInt {
        self.with_slice(|s| {
            let out: Vec<i64> = s.iter().filter(|&&x| x > val).cloned().collect();
            VectorInt::new(out)
        })
    }

    pub fn filter_lt(&self, val: i64) -> VectorInt {
        self.with_slice(|s| {
            let out: Vec<i64> = s.iter().filter(|&&x| x < val).cloned().collect();
            VectorInt::new(out)
        })
    }

    pub fn filter_by_mask(&self, mask: Vec<bool>) -> VectorInt {
        self.with_slice(|s| {
            let out: Vec<i64> = s.iter().zip(mask.iter())
                .filter(|(_, &m)| m)
                .map(|(&x, _)| x)
                .collect();
            VectorInt::new(out)
        })
    }

    pub fn where_(&self, mask: Vec<bool>, other: &VectorInt) -> PyResult<VectorInt> {
        let s_len = self.len_internal();
        if mask.len() != s_len || other.len_internal() != s_len {
            return Err(pyo3::exceptions::PyValueError::new_err("Length mismatch"));
        }
        Ok(self.with_slice(|s| {
            other.with_slice(|o| {
                let out: Vec<i64> = s.iter().zip(o.iter()).zip(mask.iter())
                    .map(|((&s_val, &o_val), &m)| if m { s_val } else { o_val })
                    .collect();
                VectorInt::new(out)
            })
        }))
    }

    // ── Predicates (integer-specific) ───────────────────────────────────────

    pub fn is_prime(&self) -> Vec<bool> {
        fn prime_check(n: i64) -> bool {
            if n < 2 { return false; }
            if n < 4 { return true; }
            if n % 2 == 0 || n % 3 == 0 { return false; }
            let mut i = 5;
            while i * i <= n {
                if n % i == 0 || n % (i + 2) == 0 { return false; }
                i += 6;
            }
            true
        }
        self.with_slice(|s| s.iter().map(|&x| prime_check(x)).collect())
    }

    pub fn is_integer(&self) -> Vec<bool> {
        self.with_slice(|s| vec![true; s.len()])
    }

    pub fn isfinite(&self) -> Vec<bool> {
        self.with_slice(|s| vec![true; s.len()])
    }

    pub fn isinf(&self) -> Vec<bool> {
        self.with_slice(|s| vec![false; s.len()])
    }

    pub fn isnan(&self) -> Vec<bool> {
        self.with_slice(|s| vec![false; s.len()])
    }

    // ── cumsum/cumprod aliases ──────────────────────────────────────────────

    pub fn cumsum(&self) -> VectorInt { self.cumulative_sum() }
    pub fn cumprod(&self) -> VectorInt { self.cumulative_product() }

    // ── Math / Trig (promote to Vector f64) ────────────────────────────────

    pub fn sin(&self) -> Vector { self.to_f64().sin() }
    pub fn cos(&self) -> Vector { self.to_f64().cos() }
    pub fn tan(&self) -> Vector { self.to_f64().tan() }
    pub fn asin(&self) -> Vector { self.to_f64().asin() }
    pub fn acos(&self) -> Vector { self.to_f64().acos() }
    pub fn atan(&self) -> Vector { self.to_f64().atan() }
    pub fn sinh(&self) -> Vector { self.to_f64().sinh() }
    pub fn cosh(&self) -> Vector { self.to_f64().cosh() }
    pub fn tanh(&self) -> Vector { self.to_f64().tanh() }
    pub fn exp(&self) -> Vector { self.to_f64().exp() }
    pub fn exp2(&self) -> Vector { self.to_f64().exp2() }
    pub fn expm1(&self) -> Vector { self.to_f64().expm1() }
    pub fn log(&self) -> Vector { self.to_f64().log() }
    pub fn log2(&self) -> Vector { self.to_f64().log2() }
    pub fn log10(&self) -> Vector { self.to_f64().log10() }
    pub fn log1p(&self) -> Vector { self.to_f64().log1p() }
    pub fn sqrt(&self) -> Vector { self.to_f64().sqrt() }
    pub fn cbrt(&self) -> Vector { self.to_f64().cbrt() }
    pub fn abs(&self) -> Vector { self.to_f64().abs() }
    pub fn ceil(&self) -> Vector { self.to_f64().ceil() }
    pub fn floor(&self) -> Vector { self.to_f64().floor() }
    pub fn round(&self) -> Vector { self.to_f64().round() }
    pub fn trunc(&self) -> Vector { self.to_f64().trunc() }
    pub fn fract(&self) -> Vector { self.to_f64().fract() }
    pub fn signum(&self) -> Vector { self.to_f64().signum() }
    pub fn recip(&self) -> Vector { self.to_f64().recip() }
    pub fn sigmoid(&self) -> Vector { self.to_f64().sigmoid() }

    // ── Iteration (proper) ──────────────────────────────────────────────────

    pub fn __iter__(slf: PyRef<'_, Self>) -> VectorIntIter {
        let data = slf.to_list_internal();
        VectorIntIter { data, index: 0 }
    }

    // ── Multi-Vector Filtering ──────────────────────────────────────────────

    /// Filter multiple vectors simultaneously by conditions.
    ///
    /// `vectors` – list of data vectors to filter (all same length).
    /// `conditions` – list of `(condition_vector, operator, threshold)` tuples.
    /// `mode` – "all" (AND) or "any" (OR) across conditions.
    ///
    /// Returns a list of filtered vectors, one per input vector.
    #[staticmethod]
    #[pyo3(signature = (vectors, conditions, mode = "all"))]
    pub fn multi_filter_where(
        py: Python<'_>,
        vectors: Vec<PyRef<VectorInt>>,
        conditions: Vec<(PyRef<VectorInt>, String, i64)>,
        mode: &str,
    ) -> PyResult<Vec<VectorInt>> {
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

        let parsed: Vec<(VectorInt, u8, i64)> = conditions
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
                Ok(((*vec).clone(), op_code, *thresh))
            })
            .collect::<PyResult<Vec<_>>>()?;

        let use_any = mode == "any";
        let data_vecs: Vec<VectorInt> = vectors.iter().map(|v| (*v).clone()).collect();

        py.allow_threads(move || {
            let cond_data: Vec<Vec<i64>> = parsed.iter()
                .map(|(vec, _, _)| vec.to_list_internal())
                .collect();

            let ops: Vec<(u8, i64)> = parsed.iter()
                .map(|(_, op, thresh)| (*op, *thresh))
                .collect();

            let data_lists: Vec<Vec<i64>> = data_vecs.iter()
                .map(|v| v.to_list_internal())
                .collect();

            let check = |i: usize| -> bool {
                let iter = cond_data.iter().zip(ops.iter()).map(|(cd, &(op, thresh))| {
                    let val = cd[i];
                    match op {
                        0 => val < thresh,
                        1 => val > thresh,
                        2 => val <= thresh,
                        3 => val >= thresh,
                        4 => val == thresh,
                        5 => val != thresh,
                        _ => unreachable!(),
                    }
                });
                if use_any { iter.fold(false, |a, b| a || b) }
                else       { iter.fold(true,  |a, b| a && b) }
            };

            if n >= PAR_THRESHOLD_I64 {
                let num_threads = rayon::current_num_threads();
                let chunk = (n + num_threads - 1) / num_threads;

                let valid: Vec<usize> = (0..num_threads)
                    .into_par_iter()
                    .flat_map_iter(|t| {
                        let start = t * chunk;
                        let end = ((t + 1) * chunk).min(n);
                        (start..end).filter(|&i| check(i))
                    })
                    .collect();

                let results: Vec<VectorInt> = data_lists.iter()
                    .map(|data| {
                        let filtered: Vec<i64> = valid.par_iter()
                            .map(|&i| data[i])
                            .collect();
                        VectorInt::new(filtered)
                    })
                    .collect();
                Ok(results)
            } else {
                let valid: Vec<usize> = (0..n).filter(|&i| check(i)).collect();
                let results: Vec<VectorInt> = data_lists.iter()
                    .map(|data| {
                        let filtered: Vec<i64> = valid.iter().map(|&i| data[i]).collect();
                        VectorInt::new(filtered)
                    })
                    .collect();
                Ok(results)
            }
        })
    }

    /// Keep elements where ALL mask lists are true at that index.
    pub fn filter_by_masks(&self, py: Python<'_>, masks: Vec<Vec<bool>>) -> PyResult<VectorInt> {
        let n = self.len_internal();
        if masks.is_empty() {
            return Ok(self.clone());
        }
        for mask in &masks {
            if mask.len() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all mask lengths must match vector length",
                ));
            }
        }
        let this = self.clone();

        py.allow_threads(move || {
            this.with_slice(|s| {
                if n >= PAR_THRESHOLD_I64 {
                    let num_threads = rayon::current_num_threads();
                    let chunk = (n + num_threads - 1) / num_threads;
                    let data: Vec<i64> = (0..n).into_par_iter()
                        .chunks(chunk.max(1))
                        .flat_map_iter(|idx_chunk| {
                            idx_chunk.into_iter().filter_map(|i| {
                                if masks.iter().all(|m| m[i]) {
                                    Some(s[i])
                                } else {
                                    None
                                }
                            })
                        })
                        .collect();
                    Ok(VectorInt::new(data))
                } else {
                    let data: Vec<i64> = (0..n)
                        .filter(|&i| masks.iter().all(|m| m[i]))
                        .map(|i| s[i])
                        .collect();
                    Ok(VectorInt::new(data))
                }
            })
        })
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
