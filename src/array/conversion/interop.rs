use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods, ToPyArray, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use crate::array::core::Array;

enum NumpyArrayOwnerStorage {
    F64(std::sync::Arc<Vec<f64>>),
    F32(std::sync::Arc<Vec<f32>>),
}

/// Keeps the Rust allocation alive for NumPy arrays borrowing its memory.
#[pyclass(module = "rmath.array")]
struct NumpyArrayOwner {
    _storage: NumpyArrayOwnerStorage,
}

fn collect_array_f64(array: &Array) -> Vec<f64> {
    if array.is_contiguous() {
        return array.data().to_vec();
    }

    let mut values = Vec::with_capacity(array.len());
    let mut indices = vec![0; array.ndim()];
    for _ in 0..array.len() {
        values.push(array.get(&indices));
        for axis in (0..indices.len()).rev() {
            indices[axis] += 1;
            if indices[axis] < array.shape[axis] {
                break;
            }
            indices[axis] = 0;
        }
    }
    values
}

fn collect_array_f32(array: &Array) -> Vec<f32> {
    if array.is_contiguous() {
        return array.data_f32().to_vec();
    }

    let mut values = Vec::with_capacity(array.len());
    let mut indices = vec![0; array.ndim()];
    for _ in 0..array.len() {
        values.push(array.get(&indices) as f32);
        for axis in (0..indices.len()).rev() {
            indices[axis] += 1;
            if indices[axis] < array.shape[axis] {
                break;
            }
            indices[axis] = 0;
        }
    }
    values
}

/// Interoperability with NumPy, Pandas, and PyTorch.
/// 
/// Optimized via the `numpy` crate and DLPack protocol.

#[pymethods]
impl Array {

    // ── NumPy ─────────────────────────────────────────────────────────────

    /// Export to a NumPy ndarray.
    ///
    /// By default this returns a writable, independent copy. With copy=False,
    /// a read-only view shares heap storage when the Array is contiguous; inline
    /// and non-contiguous storage falls back to a writable copy.
    ///
    /// Example:
    ///     >>> np_arr = a.to_numpy()
    ///     >>> type(np_arr)
    ///     <class 'numpy.ndarray'>
    #[pyo3(signature = (copy=true))]
    pub fn to_numpy<'py>(&self, py: Python<'py>, copy: bool) -> PyResult<Bound<'py, PyAny>> {
        if !copy && self.is_contiguous() {
            match &self.storage {
                crate::array::core::ArrayStorage::Heap(arc) => {
                    let end = self.offset + self.len();
                    let slice = &arc[self.offset..end];
                    let view = numpy::ndarray::ArrayViewD::from_shape(
                        numpy::ndarray::IxDyn(&self.shape),
                        slice,
                    )
                    .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?;
                    let owner = Py::new(
                        py,
                        NumpyArrayOwner {
                            _storage: NumpyArrayOwnerStorage::F64(std::sync::Arc::clone(arc)),
                        },
                    )?
                    .into_bound(py)
                    .into_any();

                    // SAFETY: owner retains an Arc clone of the exact Vec backing
                    // view, so the allocation and its pointer remain valid for the
                    // lifetime of the NumPy array. Array mutation cannot write through
                    // this shared allocation: data_mut() uses Arc::get_mut(), which
                    // returns None while this owner clone exists, and make_owned()
                    // detaches shared storage before mutation.
                    let arr = unsafe {
                        PyArrayDyn::<f64>::borrow_from_array(&view, owner)
                    }
                    .into_any();
                    arr.call_method1("setflags", (false,))?;
                    return Ok(arr);
                }
                crate::array::core::ArrayStorage::HeapF32(arc) => {
                    let end = self.offset + self.len();
                    let slice = &arc[self.offset..end];
                    let view = numpy::ndarray::ArrayViewD::from_shape(
                        numpy::ndarray::IxDyn(&self.shape),
                        slice,
                    )
                    .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?;
                    let owner = Py::new(
                        py,
                        NumpyArrayOwner {
                            _storage: NumpyArrayOwnerStorage::F32(std::sync::Arc::clone(arc)),
                        },
                    )?
                    .into_bound(py)
                    .into_any();

                    // SAFETY: owner retains an Arc clone of the exact Vec backing
                    // view, so the allocation and its pointer remain valid for the
                    // lifetime of the NumPy array. Array mutation cannot write through
                    // this shared allocation: data_mut_f32() uses Arc::get_mut(),
                    // which returns None while this owner clone exists, and
                    // make_owned() detaches shared storage before mutation.
                    let arr = unsafe {
                        PyArrayDyn::<f32>::borrow_from_array(&view, owner)
                    }
                    .into_any();
                    arr.call_method1("setflags", (false,))?;
                    return Ok(arr);
                }
                _ => {}
            }
        }

        // A non-contiguous copy=False fallback gathers directly into one Vec,
        // then transfers that Vec to NumPy.
        if !copy && !self.is_contiguous() {
            if self.is_f32() {
                let arr = collect_array_f32(self).into_pyarray(py);
                let reshaped = arr.reshape(numpy::ndarray::IxDyn(&self.shape))?;
                return Ok(reshaped.into_any());
            } else {
                let arr = collect_array_f64(self).into_pyarray(py);
                let reshaped = arr.reshape(numpy::ndarray::IxDyn(&self.shape))?;
                return Ok(reshaped.into_any());
            }
        }

        // Non-contiguous views are materialized once, then their new buffer is
        // moved into NumPy. Contiguous arrays preserve the historical ToPyArray
        // behavior: a writable, independent NumPy-owned allocation.
        if !self.is_contiguous() {
            let contiguous = self.to_contiguous();
            if contiguous.is_f32() {
                let data = match contiguous.storage {
                    crate::array::core::ArrayStorage::InlineF32(values, len) => {
                        values[..len].to_vec()
                    }
                    crate::array::core::ArrayStorage::HeapF32(arc) => {
                        std::sync::Arc::try_unwrap(arc)
                            .unwrap_or_else(|shared| (*shared).clone())
                    }
                    _ => unreachable!("float32 Array has float64 storage"),
                };
                let arr = data.into_pyarray(py);
                let reshaped = arr.reshape(numpy::ndarray::IxDyn(&self.shape))?;
                Ok(reshaped.into_any())
            } else {
                let data = match contiguous.storage {
                    crate::array::core::ArrayStorage::Inline(values, len) => {
                        values[..len].to_vec()
                    }
                    crate::array::core::ArrayStorage::Heap(arc) => {
                        std::sync::Arc::try_unwrap(arc)
                            .unwrap_or_else(|shared| (*shared).clone())
                    }
                    _ => unreachable!("float64 Array has float32 storage"),
                };
                let arr = data.into_pyarray(py);
                let reshaped = arr.reshape(numpy::ndarray::IxDyn(&self.shape))?;
                Ok(reshaped.into_any())
            }
        } else if self.is_f32() {
            let arr = self.data_f32().to_pyarray(py);
            let reshaped = arr.reshape(numpy::ndarray::IxDyn(&self.shape))?;
            Ok(reshaped.into_any())
        } else {
            let arr = self.data().to_pyarray(py);
            let reshaped = arr.reshape(numpy::ndarray::IxDyn(&self.shape))?;
            Ok(reshaped.into_any())
        }
    }

    /// Consume this Array and export its buffer to NumPy.
    ///
    /// Heap storage is moved into NumPy without copying when this Array is the
    /// sole owner. Shared heap storage and inline storage require one copy.
    /// The Array is left empty after the operation.
    pub fn to_numpy_zc<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let is_f32 = self.is_f32();
        let shape = self.shape.clone();
        let len = self.len();

        // Only a full, contiguous heap allocation can be transferred directly.
        // Views, offset slices, inline buffers, and shared allocations are copied
        // once into a Vec, which is then moved into NumPy.
        let can_transfer_heap = self.is_contiguous()
            && self.offset == 0
            && (if is_f32 {
                matches!(
                    &self.storage,
                    crate::array::core::ArrayStorage::HeapF32(values) if values.len() == len
                )
            } else {
                matches!(
                    &self.storage,
                    crate::array::core::ArrayStorage::Heap(values) if values.len() == len
                )
            });

        let empty = if is_f32 {
            Self::from_flat_f32(vec![], vec![0, 0])
        } else {
            Self::from_flat(vec![], vec![0, 0])
        };

        if is_f32 {
            let data = if can_transfer_heap {
                let taken = std::mem::replace(self, empty);
                match taken.storage {
                    crate::array::core::ArrayStorage::HeapF32(arc) => {
                        std::sync::Arc::try_unwrap(arc)
                            .unwrap_or_else(|shared| (*shared).clone())
                    }
                    _ => unreachable!("float32 heap transfer requires HeapF32 storage"),
                }
            } else {
                let data = collect_array_f32(self);
                *self = empty;
                data
            };
            let arr = data.into_pyarray(py);
            let reshaped = arr.reshape(numpy::ndarray::IxDyn(&shape))?;
            Ok(reshaped.into_any())
        } else {
            let data = if can_transfer_heap {
                let taken = std::mem::replace(self, empty);
                match taken.storage {
                    crate::array::core::ArrayStorage::Heap(arc) => {
                        std::sync::Arc::try_unwrap(arc)
                            .unwrap_or_else(|shared| (*shared).clone())
                    }
                    _ => unreachable!("float64 heap transfer requires Heap storage"),
                }
            } else {
                let data = collect_array_f64(self);
                *self = empty;
                data
            };
            let arr = data.into_pyarray(py);
            let reshaped = arr.reshape(numpy::ndarray::IxDyn(&shape))?;
            Ok(reshaped.into_any())
        }
    }

    /// Import from numpy ndarray (optimized)
    #[staticmethod]
    pub fn from_numpy<'py>(arr: &Bound<'py, PyAny>) -> PyResult<Array> {
        // Check numpy dtype using Python attribute introspection
        let is_f32 = arr
            .getattr("dtype")
            .ok()
            .and_then(|dt| dt.getattr("str").ok())
            .and_then(|s| s.extract::<String>().ok())
            .map(|s| s.contains("float32") || s == "<f4" || s == ">f4" || s == "=f4")
            .unwrap_or(false);

        if is_f32 {
            // Ensure it's a contiguous f32 array (copy if needed)
            let np = arr.py().import("numpy")?;
            let contig: Bound<'_, PyAny> = np.call_method1(
                "ascontiguousarray",
                (arr, np.call_method1("dtype", ("float32",))?)
            ).unwrap_or_else(|_| arr.clone());
            if let Ok(np_arr_f32) = contig.extract::<PyReadonlyArrayDyn<f32>>() {
                let shape = np_arr_f32.shape().to_vec();
                let slice = np_arr_f32.as_slice()
                    .map_err(|_| pyo3::exceptions::PyValueError::new_err("NumPy array must be contiguous"))?;
                return Ok(Array::from_flat_f32(slice.to_vec(), shape));
            }
        }

        // Default: read as f64
        let np = arr.py().import("numpy")?;
        let contig: Bound<'_, PyAny> = np.call_method1(
            "ascontiguousarray",
            (arr, np.call_method1("dtype", ("float64",))?)
        ).unwrap_or_else(|_| arr.clone());
        let np_arr: PyReadonlyArrayDyn<f64> = contig.extract()
            .or_else(|_| arr.extract())?;
        let shape = np_arr.shape().to_vec();
        let slice = np_arr.as_slice()
            .map_err(|_| pyo3::exceptions::PyValueError::new_err("NumPy array must be contiguous"))?;
        Ok(Array::from_flat(slice.to_vec(), shape))
    }

    /// __array__ protocol — lets np.array(arr) work directly
    /// NumPy 2.x passes dtype=None, copy=None as keyword args
    #[pyo3(signature = (dtype=None, copy=None))]
    pub fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let arr = self.to_numpy(py, true)?;
        // If a specific dtype was requested, cast
        if let Some(dt) = dtype {
            let kwargs = PyDict::new(py);
            kwargs.set_item("dtype", dt)?;
            if let Some(c) = copy {
                kwargs.set_item("copy", c)?;
            }
            let np = py.import("numpy")?;
            return Ok(np.call_method("asarray", (&arr,), Some(&kwargs))?.into_any());
        }
        Ok(arr)
    }

    // ── Pandas ────────────────────────────────────────────────────────────

    /// Export to pandas DataFrame (2-D only)
    #[pyo3(signature = (columns=None))]
    pub fn to_dataframe<'py>(
        &self,
        py: Python<'py>,
        columns: Option<Vec<String>>
    ) -> PyResult<Bound<'py, PyAny>> {
        if self.ndim() != 2 {
            return Err(pyo3::exceptions::PyValueError::new_err("Only 2-D arrays can become DataFrames"));
        }
        let pd = py.import("pandas")?;
        let np_arr = self.to_numpy(py, true)?;
        let kwargs = PyDict::new(py);
        if let Some(cols) = columns {
            kwargs.set_item("columns", cols)?;
        }
        Ok(pd.call_method("DataFrame", (np_arr,), Some(&kwargs))?.into_any())
    }

    /// Import from pandas DataFrame → Array
    #[staticmethod]
    pub fn from_dataframe<'py>(df: &Bound<'py, PyAny>) -> PyResult<Array> {
        let values = df.call_method0("to_numpy")?;
        Array::from_numpy(&values)
    }

    /// Export to pandas Series (1-D, uses first row or flat)
    #[pyo3(signature = (name=None))]
    pub fn to_series<'py>(
        &self,
        py: Python<'py>,
        name: Option<String>
    ) -> PyResult<Bound<'py, PyAny>> {
        let pd = py.import("pandas")?;
        let contiguous = self.to_contiguous();
        let flat: Vec<f64> = contiguous.data().to_vec();
        let py_list = flat.into_pyobject(py)?;
        let kwargs = PyDict::new(py);
        if let Some(n) = name {
            kwargs.set_item("name", n)?;
        }
        Ok(pd.call_method("Series", (py_list,), Some(&kwargs))?.into_any())
    }

    // ── PyTorch ───────────────────────────────────────────────────────────

    /// Export to torch.Tensor (via NumPy — single memcpy, no N Python floats)
    pub fn to_torch<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let torch = py.import("torch")?;
        let np_arr = self.to_numpy(py, true)?;
        // torch.from_numpy() shares memory; .clone() detaches from NumPy
        let tensor = torch.call_method1("from_numpy", (&np_arr,))?;
        Ok(tensor.call_method0("clone")?.into_any())
    }

    /// Import from torch.Tensor -> Array
    #[staticmethod]
    pub fn from_torch<'py>(tensor: &Bound<'py, PyAny>) -> PyResult<Array> {
        // Extract shape and flat data via Python calls
        // This avoids the numpy Rust crate entirely, sidestepping version mismatches
        let shape_obj = tensor.getattr("shape")?;
        let shape: Vec<usize> = shape_obj.extract()?;
        let flat_list = tensor.call_method0("detach")?
            .call_method0("cpu")?
            .call_method0("flatten")?
            .call_method0("tolist")?;
        let data: Vec<f64> = flat_list.extract()?;
        Ok(Array::from_flat(data, shape))
    }

    // ── DLPack ────────────────────────────────────────────────────────────

    /// DLPack protocol support (zero-copy for Torch/JAX/etc)
    #[pyo3(signature = (_stream=None))]
    pub fn __dlpack__<'py>(&self, py: Python<'py>, _stream: Option<Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
        // Export via numpy's dlpack for now to ensure standard compliance
        let np_arr = self.to_numpy(py, true)?;
        np_arr.call_method0("__dlpack__")
    }

    pub fn __dlpack_device__<'py>(&self, _py: Python<'py>) -> PyResult<(i32, i32)> {
        Ok((1, 0)) // (kDLCPU, device_id=0)
    }

    // ── JAX ───────────────────────────────────────────────────────────────

    /// Export to jax.numpy array (via NumPy — single memcpy, no N Python floats)
    pub fn to_jax<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let jnp = py.import("jax.numpy")?;
        let np_arr = self.to_numpy(py, true)?;
        // jnp.asarray accepts NumPy arrays with efficient transfer
        Ok(jnp.call_method1("asarray", (&np_arr,))?.into_any())
    }

    /// Import from jax array → Array
    #[staticmethod]
    pub fn from_jax<'py>(arr: &Bound<'py, PyAny>) -> PyResult<Array> {
        let py = arr.py();
        let np = py.import("numpy")?;
        let np_arr = np.call_method1("asarray", (arr,))?;
        Array::from_numpy(&np_arr)
    }

    // ── Scikit-learn compatible ───────────────────────────────────────────

    /// Returns (n_samples, n_features) tuple — sklearn convention
    pub fn sklearn_shape(&self) -> (usize, usize) {
        (self.nrows(), self.ncols())
    }

    /// Validate sklearn array (2-D, finite, no NaN)
    pub fn validate_sklearn(&self) -> PyResult<()> {
        if self.ndim() != 2 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "sklearn requires 2-D array"));
        }
        let contiguous = self.to_contiguous();
        if contiguous.data().iter().any(|x| x.is_nan() || x.is_infinite()) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Array contains NaN or Inf values"));
        }
        Ok(())
    }

    // ── Generic Python list round-trip ────────────────────────────────────

    /// to_list() already defined in core.rs
    /// from_list() already defined in core.rs

    /// Export as flat Python list (avoids nested list overhead)
    pub fn to_flat_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let contiguous = self.to_contiguous();
        let v: Vec<f64> = contiguous.data().to_vec();
        Ok(PyList::new(py, v)?.into_any())
    }
}