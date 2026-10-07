//! NumPy interop: to_numpy, __array__, astype, from_numpy.

use numpy::{PyArray1, PyReadonlyArrayDyn};
use pyo3::prelude::*;

use crate::vector::core::{Vector, Vector32, VectorInt};

#[pymethods]
impl Vector {
    /// Cast vector to a different dtype.
    ///
    /// Supported dtypes: `"float64"` / `"f64"` / `"float"` and `"float32"` / `"f32"`.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([1, 2]).astype("float32").dtype
    ///     'float32'
    pub fn astype(&self, dtype: &str) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            match dtype.to_lowercase().as_str() {
                "float64" | "f64" | "float" | "double" => Ok(self.clone().into_py(py)),
                "float32" | "f32" | "single" => Ok(self.to_f32().into_py(py)),
                "int64" | "i64" | "int" => {
                    let int_vec: Vec<i64> = self.with_slice(|s| s.iter().map(|&x| x as i64).collect());
                    Ok(crate::vector::core::VectorInt::new(int_vec).into_py(py))
                }
                _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unsupported dtype: '{}'. Choose 'float64', 'float32', or 'int64'",
                    dtype
                ))),
            }
        })
    }

    /// Create a Vector directly from a NumPy ndarray without Python iteration.
    #[staticmethod]
    pub fn from_numpy(arr: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::py_new(arr.clone())
    }

}

#[pymethods]
impl Vector {
    /// Export directly to a 1D NumPy ndarray (fast native memcpy).
    pub fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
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
    pub fn astype(&self, dtype: &str) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            match dtype.to_lowercase().as_str() {
                "float32" | "f32" | "single" => Ok(self.clone().into_py(py)),
                "float64" | "f64" | "float" | "double" => Ok(self.to_f64().into_py(py)),
                "int64" | "i64" | "int" => {
                    let int_vec: Vec<i64> = self.with_slice(|s| s.iter().map(|&x| x as i64).collect());
                    Ok(crate::vector::core::VectorInt::new(int_vec).into_py(py))
                }
                _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unsupported dtype: '{}'. Choose 'float64', 'float32', or 'int64'",
                    dtype
                ))),
            }
        })
    }
}

#[pymethods]
impl Vector32 {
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
}

#[pymethods]
impl Vector32 {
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
        if let Ok(np_arr) = arr.extract::<PyReadonlyArrayDyn<i64>>() {
            if let Ok(slice) = np_arr.as_slice() {
                return Ok(VectorInt::from_slice(slice));
            }
        }
        if let Ok(np_arr) = arr.extract::<PyReadonlyArrayDyn<i32>>() {
            if let Ok(slice) = np_arr.as_slice() {
                let i64_vec: Vec<i64> = slice.iter().map(|&x| x as i64).collect();
                return Ok(VectorInt::new(i64_vec));
            }
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected a numpy array of int64 or int32"))
    }
}

#[pymethods]
impl VectorInt {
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
}

/// Create a Vector directly from a NumPy ndarray without Python iteration.
#[pyfunction]
pub fn from_numpy(arr: &Bound<'_, PyAny>) -> PyResult<Vector> {
    Vector::from_numpy(arr)
}
