//! NumPy interop: to_numpy, __array__, astype, from_numpy.

use numpy::{PyArray1, PyReadonlyArrayDyn};
use pyo3::prelude::*;

use crate::vector::core::{Vector, Vector32, VectorBool, VectorInt, VectorInt32};

/// Name of a dtype given as a string (`"bool"`) or a Python/NumPy type
/// (`bool`, `float`, `int`, `numpy.float32`, ...).
fn dtype_name(dtype: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(s) = dtype.extract::<String>() {
        return Ok(s);
    }
    if let Ok(name) = dtype.getattr("__name__").and_then(|n| n.extract::<String>()) {
        return Ok(name);
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "dtype must be a string such as 'float64' or 'bool', or a type such as bool, float, int",
    ))
}

fn require_1d(ndim: usize) -> PyResult<()> {
    if ndim == 1 {
        return Ok(());
    }
    Err(pyo3::exceptions::PyValueError::new_err(format!(
        "expected a 1-D array, got {ndim} dimensions"
    )))
}

#[pymethods]
impl Vector {
    /// Cast vector to a different dtype.
    ///
    /// Supported dtypes: `"float64"`, `"float32"`, `"int64"`, `"int32"`, `"bool"`.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([1, 2]).astype("float32").dtype
    ///     'float32'
    ///     >>> Vector([0.0, 2.0]).astype("bool").dtype
    ///     'bool'
    pub fn astype(&self, dtype: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let dtype_owned = dtype_name(dtype)?;
        let dtype: &str = &dtype_owned;
        Python::with_gil(|py| {
            match dtype.to_lowercase().as_str() {
                "float64" | "f64" | "float" | "double" => Ok(self.clone().into_py(py)),
                "float32" | "f32" | "single" => Ok(self.to_f32().into_py(py)),
                "int64" | "i64" | "int" => {
                    let int_vec: Vec<i64> = self.with_slice(|s| s.iter().map(|&x| x as i64).collect());
                    Ok(crate::vector::core::VectorInt::new(int_vec).into_py(py))
                }
                "int32" | "i32" => {
                    let int_vec: Vec<i32> = self.with_slice(|s| s.iter().map(|&x| x as i32).collect());
                    Ok(crate::vector::core::VectorInt32::new(int_vec).into_py(py))
                }
                "bool" => {
                    let bits: Vec<bool> = self.with_slice(|s| s.iter().map(|&x| x != 0.0).collect());
                    Ok(crate::vector::core::VectorBool::from_bools(&bits).into_py(py))
                }
                _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unsupported dtype: '{}'. Choose 'bool', 'float64', 'float32', 'int64', or 'int32'",
                    dtype
                ))),
            }
        })
    }

    /// Create a Vector directly from a NumPy ndarray without Python iteration.
    #[staticmethod]
    pub fn from_numpy(arr: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::py_new(Some(arr.clone()))
    }

}

#[pymethods]
impl Vector {
    /// Export directly to a 1D NumPy ndarray (fast native memcpy).
    pub fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::np_guard::require_numpy(py)?;
        crate::alloc::check_vector_len(self.len_internal())?;
        self.with_slice(|s| {
            let py_arr = PyArray1::from_slice(py, s);
            Ok(py_arr.into_any())
        })
    }

    /// __array__ protocol ΓÇö lets np.array(vec) and np.asarray(vec) work directly
    #[pyo3(signature = (dtype=None, copy=None))]
    pub fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let arr = self.to_numpy(py)?;
        if let Some(dt) = dtype {
            let kwargs = pyo3::types::PyDict::new(py);
            kwargs.set_item("dtype", dt)?;
            if let Some(c) = copy {
                kwargs.set_item("copy", c)?;
            }
            let np = py.import("numpy")?;
            return Ok(np.call_method("asarray", (&arr,), Some(&kwargs))?.into_any());
        }
        Ok(arr)
    }

}

#[pymethods]
impl Vector32 {
    pub fn astype(&self, dtype: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let dtype_owned = dtype_name(dtype)?;
        let dtype: &str = &dtype_owned;
        Python::with_gil(|py| {
            match dtype.to_lowercase().as_str() {
                "float32" | "f32" | "single" => Ok(self.clone().into_py(py)),
                "float64" | "f64" | "float" | "double" => Ok(self.to_f64().into_py(py)),
                "int64" | "i64" | "int" => {
                    let int_vec: Vec<i64> = self.with_slice(|s| s.iter().map(|&x| x as i64).collect());
                    Ok(crate::vector::core::VectorInt::new(int_vec).into_py(py))
                }
                "int32" | "i32" => {
                    let int_vec: Vec<i32> = self.with_slice(|s| s.iter().map(|&x| x as i32).collect());
                    Ok(crate::vector::core::VectorInt32::new(int_vec).into_py(py))
                }
                "bool" => {
                    let bits: Vec<bool> = self.with_slice(|s| s.iter().map(|&x| x != 0.0).collect());
                    Ok(crate::vector::core::VectorBool::from_bools(&bits).into_py(py))
                }
                _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unsupported dtype: '{}'. Choose 'bool', 'float64', 'float32', 'int64', or 'int32'",
                    dtype
                ))),
            }
        })
    }
}

#[pymethods]
impl Vector32 {
    pub fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        crate::np_guard::require_numpy(py)?;
        Ok(self.with_slice(|s| PyArray1::from_slice(py, s)))
    }

    #[pyo3(signature = (dtype=None, copy=None))]
    pub fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let arr = self.to_numpy(py)?;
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
}

#[pymethods]
impl Vector32 {
    // -----------------------------------------------------------------------
    // Array / Buffer Interop
    // -----------------------------------------------------------------------

    #[staticmethod]
    pub fn from_numpy(arr: &Bound<'_, PyAny>) -> PyResult<Self> {
        crate::np_guard::require_numpy(arr.py())?;
        if let Ok(np_arr) = crate::np_guard::extract_np::<PyReadonlyArrayDyn<f32>>(&arr) {
            let view = np_arr.as_array();
            require_1d(view.ndim())?;
            // Iterating the view follows strides, so reversed and sliced inputs work.
            return Ok(Vector32::new(view.iter().copied().collect()));
        }
        if let Ok(np_arr) = crate::np_guard::extract_np::<PyReadonlyArrayDyn<f64>>(&arr) {
            let view = np_arr.as_array();
            require_1d(view.ndim())?;
            // Iterating the view follows strides, so reversed and sliced inputs work.
            return Ok(Vector32::new(view.iter().map(|&x| x as f32).collect()));
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected a numpy array of float32 or float64"))
    }
}

#[pymethods]
impl VectorInt {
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

    /// Create a VectorInt directly from a NumPy ndarray without Python iteration.
    #[staticmethod]
    pub fn from_numpy(arr: &Bound<'_, PyAny>) -> PyResult<Self> {
        crate::np_guard::require_numpy(arr.py())?;
        if let Ok(np_arr) = crate::np_guard::extract_np::<PyReadonlyArrayDyn<i64>>(&arr) {
            let view = np_arr.as_array();
            require_1d(view.ndim())?;
            // Iterating the view follows strides, so reversed and sliced inputs work.
            return Ok(VectorInt::new(view.iter().copied().collect()));
        }
        if let Ok(np_arr) = crate::np_guard::extract_np::<PyReadonlyArrayDyn<i32>>(&arr) {
            let view = np_arr.as_array();
            require_1d(view.ndim())?;
            // Iterating the view follows strides, so reversed and sliced inputs work.
            return Ok(VectorInt::new(view.iter().map(|&x| i64::from(x)).collect()));
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected a numpy array of int64 or int32"))
    }
}
#[pymethods]
impl VectorInt32 {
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
        let arr = np.call_method1("array", (list, "int32"))?;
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
        np.call_method1("array", (list, "int32"))
    }

    /// Create a VectorInt32 directly from a NumPy ndarray without Python iteration.
    #[staticmethod]
    pub fn from_numpy(arr: &Bound<'_, PyAny>) -> PyResult<Self> {
        crate::np_guard::require_numpy(arr.py())?;
        if let Ok(np_arr) = crate::np_guard::extract_np::<PyReadonlyArrayDyn<i32>>(&arr) {
            let view = np_arr.as_array();
            require_1d(view.ndim())?;
            // Iterating the view follows strides, so reversed and sliced inputs work.
            return Ok(VectorInt32::new(view.iter().copied().collect()));
        }
        if let Ok(np_arr) = crate::np_guard::extract_np::<PyReadonlyArrayDyn<i64>>(&arr) {
            let view = np_arr.as_array();
            require_1d(view.ndim())?;
            // Iterating the view follows strides, so reversed and sliced inputs work.
            let mut out = Vec::with_capacity(view.len());
            for &x in view.iter() {
                out.push(i32::try_from(x).map_err(|_| {
                    pyo3::exceptions::PyOverflowError::new_err(format!(
                        "int {} out of range for int32", x
                    ))
                })?);
            }
            return Ok(VectorInt32::new(out));
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected a numpy array of int32 or int64"))
    }
}


#[pymethods]
impl VectorInt {
    pub fn astype(&self, dtype: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let dtype_owned = dtype_name(dtype)?;
        let dtype: &str = &dtype_owned;
        Python::with_gil(|py| {
            match dtype.to_lowercase().as_str() {
                "int64" | "i64" | "int" => Ok(self.clone().into_py(py)),
                "int32" | "i32" => {
                    let int_vec: Vec<i32> = self.with_slice(|s| s.iter().map(|&x| x as i32).collect());
                    Ok(VectorInt32::new(int_vec).into_py(py))
                }
                "float64" | "f64" | "float" | "double" => Ok(self.to_f64().into_py(py)),
                "float32" | "f32" | "single" => Ok(self.to_f32().into_py(py)),
                "bool" => {
                    let bits: Vec<bool> = self.with_slice(|s| s.iter().map(|&x| x != 0).collect());
                    Ok(VectorBool::from_bools(&bits).into_py(py))
                }
                _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unsupported dtype: '{}'. Choose 'bool', 'int64', 'int32', 'float64', or 'float32'",
                    dtype
                ))),
            }
        })
    }
}
#[pymethods]
impl VectorInt32 {
    pub fn astype(&self, dtype: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let dtype_owned = dtype_name(dtype)?;
        let dtype: &str = &dtype_owned;
        Python::with_gil(|py| {
            match dtype.to_lowercase().as_str() {
                "int32" | "i32" => Ok(self.clone().into_py(py)),
                "int64" | "i64" | "int" => Ok(self.to_i64().into_py(py)),
                "float64" | "f64" | "float" | "double" => Ok(self.to_f64().into_py(py)),
                "float32" | "f32" | "single" => Ok(self.to_f32().into_py(py)),
                "bool" => {
                    let bits: Vec<bool> = self.with_slice(|s| s.iter().map(|&x| x != 0).collect());
                    Ok(VectorBool::from_bools(&bits).into_py(py))
                }
                _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unsupported dtype: '{}'. Choose 'bool', 'int32', 'int64', 'float64', or 'float32'",
                    dtype
                ))),
            }
        })
    }
}


/// Create a Vector directly from a NumPy ndarray without Python iteration.
#[pyfunction]
pub fn from_numpy(arr: &Bound<'_, PyAny>) -> PyResult<Vector> {
    Vector::from_numpy(arr)
}
