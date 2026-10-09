//! Sequence protocol: __getitem__, __setitem__, and related helpers.

use pyo3::prelude::*;
use pyo3::types::PySlice;
use rayon::prelude::*;
use std::sync::Arc;

use crate::vector::core::{Vector, Vector32, VectorInt, VectorInt32};
use crate::vector::core::{ELEM_PAR_THRESHOLD, SAFE_ALLOC_LIMIT, VectorStorage};

#[pymethods]
impl Vector {
    // -----------------------------------------------------------------------
    // Python sequence protocol
    // -----------------------------------------------------------------------

    /// Shape of the vector as a list (always `[n]`).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([1, 2, 3]).shape
    ///     [3]
    #[getter]
    pub fn shape(&self) -> Vec<usize> {
        vec![self.len_internal()]
    }

    /// Number of dimensions (always 1).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([1, 2, 3]).ndim
    ///     1
    #[getter]
    #[pyo3(name = "ndim")]
    pub fn ndim_py(&self) -> usize {
        1
    }

    /// Total number of elements.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([1, 2, 3]).size
    ///     3
    #[getter]
    pub fn size(&self) -> usize {
        self.len_internal()
    }

    pub fn __len__(&self) -> usize {
        self.len_internal()
    }

    pub fn __contains__(&self, py: Python<'_>, val: f64) -> bool {
        let n = self.len_internal();
        if n <= ELEM_PAR_THRESHOLD {
            return self.with_slice(|s| s.iter().any(|&x| x == val));
        }
        let this = self.clone();
        py.allow_threads(move || {
            this.with_slice(|s| s.par_chunks(4096).any(|c| c.iter().any(|&x| x == val)))
        })
    }

    pub fn __getitem__(&self, index: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(i) = index.extract::<isize>() {
                let len = self.len_internal() as isize;
                let idx = if i < 0 { i + len } else { i };
                if idx < 0 || idx >= len {
                    return Err(pyo3::exceptions::PyIndexError::new_err("index out of range"));
                }
                let val = self.get_internal(idx as usize);
                return Ok(crate::scalar::Scalar(val).into_pyobject(py)?.into_any().unbind());
            }
            if let Ok(sl) = index.downcast::<PySlice>() {
                let len = self.len_internal();
                let indices = sl.indices(len as isize)?;
                let start = indices.start as usize;
                let stop = indices.stop as usize;
                let step = indices.step as usize;
                let diff = indices.stop - indices.start;
                let count = if diff <= 0 { 0 } else { (diff + indices.step - 1) / indices.step } as usize;

                if count > SAFE_ALLOC_LIMIT {
                    let this = self.clone();
                    return Ok(Vector {
                        storage: VectorStorage::Projected {
                            mapping: Arc::new(move |i| this.get_internal(start + i * step)),
                            count,
                        },
                    }.into_pyobject(py)?.into_any().unbind());
                }

                let data: Vec<f64> = (start..stop).step_by(step.max(1)).map(|i| self.get_internal(i)).collect();
                return Ok(Vector::new(data).into_pyobject(py)?.into_any().unbind());
            }
            Err(pyo3::exceptions::PyTypeError::new_err("__getitem__ requires int or slice"))
        })
    }

    pub fn __setitem__(&mut self, index: isize, value: f64) -> PyResult<()> {
        let len = self.len_internal() as isize;
        let idx = if index < 0 { index + len } else { index };
        if idx < 0 || idx >= len {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "index out of range",
            ));
        }
        match &mut self.storage {
            VectorStorage::Inline(arr, _) => {
                arr[idx as usize] = value;
            }
            VectorStorage::Heap(arc) => {
                Arc::make_mut(arc)[idx as usize] = value;
            }
            VectorStorage::VirtualRange { start, step, count } => {
                if *count > SAFE_ALLOC_LIMIT {
                    return Err(pyo3::exceptions::PyMemoryError::new_err(format!(
                        "MEMORY PROTECTION: Cannot mutate a virtual range of {} elements. Too large for RAM.", count
                    )));
                }
                let s = *start;
                let st = *step;
                let c = *count;
                let data: Vec<f64> = (0..c).map(|i| s + i as f64 * st).collect();
                self.storage = VectorStorage::Heap(Arc::new(data));
                self.__setitem__(index, value)?
            }
            VectorStorage::Projected { mapping, count } => {
                if *count > SAFE_ALLOC_LIMIT {
                    return Err(pyo3::exceptions::PyMemoryError::new_err(format!(
                        "MEMORY PROTECTION: Cannot mutate a projected vector of {} elements. Too large for RAM.", count
                    )));
                }
                let m = Arc::clone(mapping);
                let c = *count;
                let data: Vec<f64> = (0..c).map(|i| m(i)).collect();
                self.storage = VectorStorage::Heap(Arc::new(data));
                self.__setitem__(index, value)?
            }
        }
        Ok(())
    }

    /// Standard string representation — NumPy-style with dtype, shape, and head/tail truncation.
    pub fn __repr__(&self) -> String {
        fn fmt_f64(x: f64) -> String {
            if x == x.floor() && x.abs() < 1e15 {
                format!("{:.1}", x)
            } else {
                // Use up to 8 significant digits, strip trailing zeros
                let s = format!("{:.8}", x);
                let s = s.trim_end_matches('0');
                let s = s.trim_end_matches('.');
                s.to_string()
            }
        }
        match &self.storage {
            VectorStorage::VirtualRange { start, step, count } => {
                if *count == 0 { return "Vector([], dtype=float64)".to_string(); }
                let last = start + (*count as f64 - 1.0) * step;
                format!("Vector(range({}..{}, step={}), shape=({},), dtype=float64)",
                    fmt_f64(*start), fmt_f64(last), fmt_f64(*step), count)
            }
            VectorStorage::Projected { count, .. } => {
                if *count == 0 { return "Vector([], dtype=float64)".to_string(); }
                let n = *count;
                if n > 8 {
                    let head: Vec<String> = (0..4).map(|i| fmt_f64(self.get_internal(i))).collect();
                    let tail: Vec<String> = (n-4..n).map(|i| fmt_f64(self.get_internal(i))).collect();
                    format!("Vector([{}, ..., {}], shape=({},), dtype=float64)",
                        head.join(", "), tail.join(", "), n)
                } else {
                    let vals: Vec<String> = (0..n).map(|i| fmt_f64(self.get_internal(i))).collect();
                    format!("Vector([{}], dtype=float64)", vals.join(", "))
                }
            }
            _ => self.with_slice(|s| {
                let n = s.len();
                if n == 0 { return "Vector([], dtype=float64)".to_string(); }
                if n > 8 {
                    let head: Vec<String> = s[..4].iter().map(|x| fmt_f64(*x)).collect();
                    let tail: Vec<String> = s[n-4..].iter().map(|x| fmt_f64(*x)).collect();
                    format!("Vector([{}, ..., {}], shape=({},), dtype=float64)",
                        head.join(", "), tail.join(", "), n)
                } else {
                    let vals: Vec<String> = s.iter().map(|x| fmt_f64(*x)).collect();
                    format!("Vector([{}], dtype=float64)", vals.join(", "))
                }
            }),
        }
    }

    /// User-friendly string representation.
    pub fn __str__(&self) -> String {
        self.__repr__()
    }

}

#[pymethods]
impl Vector32 {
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
}

#[pymethods]
impl Vector32 {
    // -----------------------------------------------------------------------
    // Python Special Methods
    // -----------------------------------------------------------------------

    pub fn __len__(&self) -> usize {
        self.len_internal()
    }

    pub fn __contains__(&self, py: Python<'_>, val: f32) -> bool {
        let n = self.len_internal();
        if n <= ELEM_PAR_THRESHOLD {
            return self.with_slice(|s| s.iter().any(|&x| x == val));
        }
        let this = self.clone();
        py.allow_threads(move || {
            this.with_slice(|s| s.par_chunks(4096).any(|c| c.iter().any(|&x| x == val)))
        })
    }
}

#[pymethods]
impl VectorInt {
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
}
#[pymethods]
impl VectorInt32 {
    // ── Contains ────────────────────────────────────────────────────────────

    pub fn __contains__(&self, val: i32) -> bool {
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
            let ival = if let Ok(i) = val.extract::<i32>() {
                i
            } else if let Ok(f) = val.extract::<f64>() {
                f as i32
            } else {
                return Err(pyo3::exceptions::PyTypeError::new_err("Expected int or float"));
            };
            self.with_mut_slice(|s| { s[actual as usize] = ival; });
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Index must be int"))
    }
}


#[pymethods]
impl VectorInt {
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
}
#[pymethods]
impl VectorInt32 {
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
                    let out: Vec<i32> = (start..stop).step_by(step).map(|i| s[i]).collect();
                    Ok(VectorInt32::new(out).into_py(py))
                });
            }
            Err(pyo3::exceptions::PyTypeError::new_err("Index must be int or slice"))
        })
    }
}


#[pymethods]
impl VectorInt {
    // ── Sequence Protocol ───────────────────────────────────────────────────

    pub fn __len__(&self) -> usize { self.len_internal() }

    pub fn __repr__(&self) -> String {
        self.with_slice(|s| {
            let strs: Vec<String> = s.iter().map(|x| x.to_string()).collect();
            format!("VectorInt([{}], dtype=int64)", strs.join(", "))
        })
    }

    pub fn __str__(&self) -> String { self.__repr__() }
}
#[pymethods]
impl VectorInt32 {
    // ── Sequence Protocol ───────────────────────────────────────────────────

    pub fn __len__(&self) -> usize { self.len_internal() }

    pub fn __repr__(&self) -> String {
        self.with_slice(|s| {
            let strs: Vec<String> = s.iter().map(|x| x.to_string()).collect();
            format!("VectorInt32([{}], dtype=int32)", strs.join(", "))
        })
    }

    pub fn __str__(&self) -> String { self.__repr__() }
}

