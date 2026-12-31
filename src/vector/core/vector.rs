//! The `Vector` type definition, its Python iterator (`VectorIter`), and
//! construction methods.

use numpy::{PyUntypedArrayMethods, PyReadonlyArrayDyn, PyArray1};
use pyo3::prelude::*;
use pyo3::types::PyList;
use rayon::prelude::*;
use std::sync::Arc;

use crate::array::Array;
use super::storage::VectorStorage;
use super::{INLINE_MAX, PAR_THRESHOLD, SAFE_ALLOC_LIMIT};
use ::rand::prelude::*;
use ::rand::rngs::StdRng;
use ::rand::SeedableRng;
use ::rand_distr::{Distribution, StandardNormal};
use super::vector_int::VectorInt;
use super::bool_vector::VectorBool;

/// A high-performance, parallelized 1D numeric container.
///
/// `Vector` is optimized for linear scans and high-speed element-wise math.
/// It uses a tiered storage engine to bypass heap allocations for small
/// data vectors (<32 elements), ensuring L1-cache speed.
///
/// Performance:
///     Heavy loops run in parallel via Rayon, releasing the Python GIL:
///     transcendentals (sin, exp) at >= 8,192 elements, cheap arithmetic
///     (add, abs, pow) at >= 32,768 elements (matching Array).
///
/// Storage Model:
///     - Inline: Small vectors reside on the Rust stack.
///     - Heap: Large vectors use thread-safe shared memory (Arc).
///       Mutation (via __setitem__) uses Copy-on-Write semantics.
///
/// # Examples
/// ```python
/// from rmath import Vector
/// v = Vector.range(1_000_000)
/// print(v.mean())
/// ```
#[pyclass(module = "rmath.vector")]
#[derive(Clone)]
pub struct Vector {
    pub storage: VectorStorage,
}

// ---------------------------------------------------------------------------
// VectorIter — enables `for x in v:` from Python
//
// IterSource separates the two storage cases so that:
//   Heap vectors  → Arc::clone in __iter__ (O(1), no memcopy, no allocation)
//   Inline vectors → copy ≤32 f64 = ≤256 bytes in __iter__ (unavoidable)
//
// __next__ yields plain f64 → Python float.
// Yielding Scalar would cost one additional PyObject allocation per element
// (~170 ns × N), which on a 100k-element vector adds ~17 ms for nothing.
// Users who need Scalar can wrap: sc.Scalar(x)
// ---------------------------------------------------------------------------

// Not a #[pyclass] — internal enum, lives inside VectorIter only.
enum IterSource {
    Inline([f64; INLINE_MAX], usize),
    Heap(Arc<Vec<f64>>),
    VirtualRange { start: f64, step: f64, count: usize },
    Projected { mapping: Arc<dyn Fn(usize) -> f64 + Send + Sync>, count: usize },
}

#[pyclass(module = "rmath")]
pub struct VectorIter {
    source: IterSource,
    pos: usize,
}

#[pymethods]
impl VectorIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self) -> Option<f64> {
        let val = match &self.source {
            IterSource::Inline(buf, n) => {
                if self.pos >= *n { return None; }
                buf[self.pos]
            }
            IterSource::Heap(arc) => {
                if self.pos >= arc.len() { return None; }
                arc[self.pos]
            }
            IterSource::VirtualRange { start, step, count } => {
                if self.pos >= *count { return None; }
                *start + self.pos as f64 * *step
            }
            IterSource::Projected { mapping, count } => {
                if self.pos >= *count { return None; }
                mapping(self.pos)
            }
        };
        self.pos += 1;
        Some(val)
    }
}

#[pymethods]
impl Vector {
    pub fn __iter__(&self) -> VectorIter {
        match &self.storage {
            VectorStorage::Heap(arc) => VectorIter {
                source: IterSource::Heap(Arc::clone(arc)),
                pos: 0,
            },
            VectorStorage::Inline(arr, n) => {
                let mut buf = [0.0_f64; INLINE_MAX];
                buf[..*n].copy_from_slice(&arr[..*n]);
                VectorIter {
                    source: IterSource::Inline(buf, *n),
                    pos: 0,
                }
            }
            VectorStorage::VirtualRange { start, step, count } => VectorIter {
                source: IterSource::VirtualRange { start: *start, step: *step, count: *count },
                pos: 0,
            },
            VectorStorage::Projected { mapping, count } => VectorIter {
                source: IterSource::Projected { mapping: Arc::clone(mapping), count: *count },
                pos: 0,
            },
        }
    }
}

#[pymethods]
impl Vector {
    // -----------------------------------------------------------------------
    // Construction
    // -----------------------------------------------------------------------

    /// Create a new Vector from a sequence of floats or an Array.
    ///
    /// Accepts any Python sequence (list, tuple) or an RMath Array
    /// (if the array is 1-D or 2-D with one dimension of size 1).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([1.0, 2.0, 3.0])
    ///     Vector([1.0, 2.0, 3.0])
    #[new]
    #[pyo3(signature = (data = None))]
    pub fn py_new(data: Option<Bound<'_, PyAny>>) -> PyResult<Self> {
        let Some(data) = data else {
            return Ok(Vector::new(Vec::new()));
        };
        // Fast path 1: NumPy contiguous array (single native memcpy)
        if let Ok(np_arr) = crate::np_guard::extract_np::<PyReadonlyArrayDyn<f64>>(&data) {
            let shape = np_arr.shape();
            if shape.iter().filter(|&&d| d > 1).count() > 1 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Cannot create 1D Vector from multi-dimensional array",
                ));
            }
            if let Ok(slice) = np_arr.as_slice() {
                return Ok(Vector::new(slice.to_vec()));
            }
        }

        // Fast path 2: If passing another Vector
        if let Ok(v) = data.extract::<PyRef<Vector>>() {
            return Ok(v.clone());
        }

        // Other rmath vectors convert here rather than one Python object at a time.
        if let Ok(v) = data.extract::<PyRef<VectorInt>>() {
            return Ok(v.to_f64());
        }
        if let Ok(mask) = data.extract::<PyRef<VectorBool>>() {
            let words = mask.words();
            let values = (0..mask.__len__())
                .into_par_iter()
                .map(|i| ((words[i >> 6] >> (i & 63)) & 1) as f64)
                .collect();
            return Ok(Vector::new(values));
        }

        // Fast path 3: If passing an Array, convert if 1-D or 2-D (1xN/Nx1)
        if let Ok(a) = data.extract::<PyRef<Array>>() {
            if a.ndim() > 2 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Cannot create Vector from N-D array (ndim > 2)",
                ));
            }
            return Ok(Vector::new(a.flat_f64().into_owned()));
        }

        // Fast path 4: If passing a Vector32
        if let Ok(v32) = data.extract::<PyRef<crate::vector::core::Vector32>>() {
            return Ok(v32.to_f64());
        }

        // Fast path 5: plain Python list of floats — direct unbox,
        // skips per-element pyo3 protocol checks on the common path.
        if let Ok(list) = data.downcast::<PyList>() {
            let n = list.len();
            let ptr = list.as_ptr();
            let mut out: Vec<f64> = Vec::with_capacity(n);
            let mut all_float = true;
            unsafe {
                for i in 0..n {
                    // `PyList_GET_ITEM` / `PyFloat_AS_DOUBLE` are CPython-only
                    // macros that do not exist in the stable (limited) ABI, so
                    // under abi3 they must go through the equivalent functions.
                    // `PyList_GetItem` bounds-checks and borrows; `i` is always
                    // in range here, and the element is type-checked below
                    // before `PyFloat_AsDouble` reads it.
                    let it = pyo3::ffi::PyList_GetItem(ptr, i as pyo3::ffi::Py_ssize_t);
                    if it.is_null() {
                        // Unreachable (i < len).  `PyList_GetItem` sets an
                        // IndexError on failure, so drop it rather than leaving
                        // a pending exception behind for the caller.
                        pyo3::ffi::PyErr_Clear();
                        all_float = false;
                        break;
                    }
                    if pyo3::ffi::PyFloat_Check(it) == 0 {
                        all_float = false;
                        break;
                    }
                    out.push(pyo3::ffi::PyFloat_AsDouble(it));
                }
            }
            if all_float {
                return Ok(Vector::new(out));
            }
            // mixed element types (ints, objects): fall through to standard path
        }

        // Standard list/sequence path
        let d: Vec<f64> = data.extract()?;
        Ok(Vector::new(d))
    }

    /// Data type of vector elements (always `"float64"`).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([1, 2, 3]).dtype
    ///     'float64'
    #[getter]
    pub fn dtype(&self) -> &str {
        "float64"
    }

    /// Convert to float32 (Vector32). Data is narrowed with possible precision loss.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([1.5, 2.5]).to_f32()
    ///     >>> v.dtype
    ///     'float32'
    pub fn to_f32(&self) -> crate::vector::core::Vector32 {
        self.with_slice(|s| {
            let f32_vec: Vec<f32> = s.iter().map(|&x| x as f32).collect();
            crate::vector::core::Vector32::new(f32_vec)
        })
    }

    /// Convert to float64 (identity conversion for Vector).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([1.5, 2.5]).to_f64()
    ///     >>> v.dtype
    ///     'float64'
    pub fn to_f64(&self) -> Self {
        self.clone()
    }

    /// Create a Vector from any buffer-protocol compliant Python object.
    #[staticmethod]
    pub fn from_buffer(buffer: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::py_new(Some(buffer.clone()))
    }

    /// Create a Vector filled with zeros.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector.zeros(3)
    ///     Vector([0.0, 0.0, 0.0])
    #[staticmethod]
    pub fn zeros(n: usize) -> PyResult<Self> {
        crate::alloc::check_vector_len(n)?;
        Ok({
        Vector::zeros_internal(n)
        })
    }

    /// Create a Vector filled with ones.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector.ones(3)
    ///     Vector([1.0, 1.0, 1.0])
    #[staticmethod]
    pub fn ones(n: usize) -> PyResult<Self> {
        crate::alloc::check_vector_len(n)?;
        Ok({
        Vector::ones_internal(n)
        })
    }

    /// Create a Vector filled with a specific value.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector.full(3, 42.0)
    ///     Vector([42.0, 42.0, 42.0])
    #[staticmethod]
    pub fn full(n: usize, val: f64) -> PyResult<Self> {
        crate::alloc::check_vector_len(n)?;
        Ok({
        Vector::full_internal(n, val)
        })
    }

    /// Create a Vector of `n` uniform random values in [0, 1).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> len(Vector.random(5))
    ///     5
    #[staticmethod]
    #[pyo3(signature = (n, seed = None))]
    pub fn random(n: usize, seed: Option<u64>) -> PyResult<Self> {
        crate::alloc::check_fits::<f64>(n)?;
        Ok(vector_rand(n, seed)?)
    }

    /// Create a Vector of `n` standard-normal (Z ~ N(0,1)) samples.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> len(Vector.randn(5))
    ///     5
    #[staticmethod]
    #[pyo3(signature = (n, seed = None))]
    pub fn randn(n: usize, seed: Option<u64>) -> PyResult<Self> {
        crate::alloc::check_fits::<f64>(n)?;
        Ok(vector_randn(n, seed)?)
    }

    /// Create a reproducible uniform-random Vector using a fixed seed.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector.rand_seeded(3, 42)
    ///     Vector([0.52655741, 0.54272521, 0.6364651], dtype=float64)
    #[staticmethod]
    pub fn rand_seeded(n: usize, seed: u64) -> PyResult<Self> {
        crate::alloc::check_fits::<f64>(n)?;
        Ok(vector_rand_seeded(n, seed))
    }

    /// Create a Vector with a range of values.
    ///
    /// Usage: `Vector.arange(stop)` or `Vector.arange(start, stop, step)`.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector.arange(5)
    ///     Vector([0.0, 1.0, 2.0, 3.0, 4.0])
    ///     >>> Vector.arange(1, 4, 0.5)
    ///     Vector([1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    #[staticmethod]
    #[pyo3(signature = (start, stop = None, step = 1.0))]
    pub fn arange(start: f64, stop: Option<f64>, step: f64) -> Self {
        let (s, e) = match stop {
            Some(v) => (start, v),
            None => (0.0, start),
        };
        if step == 0.0 {
            return Vector::new(vec![]);
        }
        let n_f = ((e - s) / step).ceil();
        if n_f <= 0.0 {
            return Vector::new(vec![]);
        }
        let n = n_f as usize;

        // VIRTUAL RANGE ALGORITHM:
        // If the range is large, we use a virtual representation to prevent system-wide
        // freezes and OOM errors. This uses 24 bytes instead of GBs of RAM.
        if n > PAR_THRESHOLD {
            return Vector {
                storage: VectorStorage::VirtualRange {
                    start: s,
                    step,
                    count: n,
                },
            };
        }

        // Standard path for small ranges
        let data: Vec<f64> = (0..n).map(|i| s + i as f64 * step).collect();
        Vector::new(data)
    }

    /// Create a range Vector: `range(stop)` or `range(start, stop, step)`.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector.range(5)
    ///     Vector([0.0, 1.0, 2.0, 3.0, 4.0], dtype=float64)
    ///     >>> Vector.range(0, 10, 2)
    ///     Vector([0.0, 2.0, 4.0, 6.0, 8.0], dtype=float64)
    #[staticmethod]
    #[pyo3(name = "range", signature = (start, stop = None, step = 1.0))]
    pub fn range_py(start: f64, stop: Option<f64>, step: f64) -> Self {
        Self::arange(start, stop, step)
    }

    /// Create a Vector with `num` evenly spaced values from `start` to `stop`.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector.linspace(0, 1, 5)
    ///     Vector([0.0, 0.25, 0.5, 0.75, 1.0])
    #[staticmethod]
    pub fn linspace(start: f64, stop: f64, num: usize) -> PyResult<Self> {
        crate::alloc::check_vector_len(num)?;
        Ok({
        if num == 0 {
            return Ok(Vector::new(vec![]));
        }
        if num == 1 {
            return Ok(Vector::new(vec![start]));
        }
        if num > SAFE_ALLOC_LIMIT {
            panic!("MEMORY PROTECTION: Refusing to allocate linspace for {} elements (~{} GB). Use range() for virtual sequences.", 
                   num, (num * 8) / 1_000_000_000);
        }
        let step = (stop - start) / (num - 1) as f64;
        let data: Vec<f64> = if num >= PAR_THRESHOLD {
            (0..num)
                .into_par_iter()
                .map(|i| start + i as f64 * step)
                .collect()
        } else {
            (0..num).map(|i| start + i as f64 * step).collect()
        };
        Vector::new(data)
        })
    }

    /// Closed-form arithmetic sum of a range.
    ///
    /// Calculates the sum of `arange(start, stop, step)` without allocation.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector.sum_range(100)
    ///     4950.0
    #[staticmethod]
    #[pyo3(signature = (start_or_stop, stop = None, step = 1.0))]
    pub fn sum_range(start_or_stop: f64, stop: Option<f64>, step: f64) -> f64 {
        let (start, stop) = match stop {
            Some(s) => (start_or_stop, s),
            None => (0.0, start_or_stop),
        };
        if step == 0.0 {
            return 0.0;
        }
        let n = ((stop - start) / step).ceil().max(0.0);
        if n <= 0.0 {
            return 0.0;
        }
        let last = start + (n - 1.0) * step;
        (n / 2.0) * (start + last)
    }

}

/// Create a Vector with `num` evenly spaced values from `start` to `stop`.
///
/// If `num` is 1, returns `[start]`. If `num` is 0, returns an empty vector.
///
/// Examples:
///     >>> from rmath.vector import linspace
///     >>> linspace(0, 1, 5)
///     Vector([0.0, 0.25, 0.5, 0.75, 1.0])
#[pyfunction]
pub fn linspace(start: f64, stop: f64, num: usize) -> PyResult<Vector> {
    Vector::linspace(start, stop, num)
}

/// Element dtype for the module-level fill constructors.
enum FillDType {
    F64,
    F32,
    I64,
    I32,
}

fn check_fill(n: usize, kind: &FillDType) -> PyResult<()> {
    match kind {
        FillDType::F64 => crate::alloc::check_vector_len(n),
        _ => crate::alloc::check_fits::<i64>(n),
    }
}

/// Parse a fill-constructor dtype argument. `None` means `"float64"`.
/// Accepts the same aliases as `astype`; unknown strings raise `ValueError`
/// instead of silently falling back to the default container.
fn parse_fill_dtype(dtype: Option<&str>) -> PyResult<FillDType> {
    match dtype {
        None => Ok(FillDType::F64),
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "float64" | "f64" | "float" | "double" => Ok(FillDType::F64),
            "float32" | "f32" | "single" => Ok(FillDType::F32),
            "int64" | "i64" | "int" => Ok(FillDType::I64),
            "int32" | "i32" => Ok(FillDType::I32),
            other => Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Unsupported dtype: '{}'. Choose 'float64', 'float32', 'int64', or 'int32'",
                other
            ))),
        },
    }
}

/// Create a new Vector of length `n` filled with zeros.
///
/// Optimized for zero-allocation when `n <= 32`.
/// `dtype` selects the container: `"float64"` (default), `"float32"`
/// (returns `Vector32`), `"int64"` (returns `VectorInt`), or `"int32"`
/// (returns `VectorInt32`). Unknown dtypes raise `ValueError`.
#[pyfunction]
#[pyo3(signature = (n, dtype = None))]
pub fn zeros(n: usize, dtype: Option<&str>) -> PyResult<PyObject> {
    let kind = parse_fill_dtype(dtype)?;
    check_fill(n, &kind)?;
    Ok(Python::with_gil(|py| match kind {
        FillDType::F64 => Vector::zeros_internal(n).into_py(py),
        FillDType::F32 => crate::vector::core::Vector32::zeros_internal(n).into_py(py),
        FillDType::I64 => crate::vector::core::VectorInt::zeros_internal(n).into_py(py),
        FillDType::I32 => crate::vector::core::VectorInt32::zeros_internal(n).into_py(py),
    }))
}

/// Create a new Vector of length `n` filled with ones.
///
/// Optimized for zero-allocation when `n <= 32`.
/// `dtype` selects the container: `"float64"` (default), `"float32"`
/// (returns `Vector32`), `"int64"` (returns `VectorInt`), or `"int32"`
/// (returns `VectorInt32`). Unknown dtypes raise `ValueError`.
#[pyfunction]
#[pyo3(signature = (n, dtype = None))]
pub fn ones(n: usize, dtype: Option<&str>) -> PyResult<PyObject> {
    let kind = parse_fill_dtype(dtype)?;
    check_fill(n, &kind)?;
    Ok(Python::with_gil(|py| match kind {
        FillDType::F64 => Vector::ones_internal(n).into_py(py),
        FillDType::F32 => crate::vector::core::Vector32::full_internal(n, 1.0_f32).into_py(py),
        FillDType::I64 => crate::vector::core::VectorInt::ones_internal(n).into_py(py),
        FillDType::I32 => crate::vector::core::VectorInt32::ones_internal(n).into_py(py),
    }))
}

/// Create a new Vector of length `n` filled with a specific value.
///
/// Optimized for zero-allocation when `n <= 32`.
/// If val is an integer, returns VectorInt; if float, returns Vector.
/// Non-numeric values raise `TypeError`.
#[pyfunction]
#[pyo3(signature = (n, val))]
pub fn full(n: usize, val: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    Python::with_gil(|py| {
        if let Ok(i) = val.extract::<i64>() {
            crate::alloc::check_fits::<i64>(n)?;
            Ok(VectorInt::full_internal(n, i).into_py(py))
        } else if let Ok(f) = val.extract::<f64>() {
            crate::alloc::check_vector_len(n)?;
            Ok(Vector::full_internal(n, f).into_py(py))
        } else {
            Err(pyo3::exceptions::PyTypeError::new_err(
                "full() val must be an int or float",
            ))
        }
    })
}

#[pyfunction]
#[pyo3(signature = (start_or_stop, stop = None, step = 1.0))]
pub fn sum_range(start_or_stop: f64, stop: Option<f64>, step: f64) -> f64 {
    Vector::sum_range(start_or_stop, stop, step)
}

// ---------------------------------------------------------------------------
// Constructors
// ---------------------------------------------------------------------------

/// Create a Vector with a range of values.
///
/// Usage: `arange(stop)` or `arange(start, stop, step)`.
///
/// Examples:
///     >>> from rmath.vector import arange
///     >>> arange(1, 5)
///     Vector([1.0, 2.0, 3.0, 4.0])
#[pyfunction]
#[pyo3(signature = (start, stop = None, step = None))]
pub fn arange(
    start: &Bound<'_, PyAny>,
    stop: Option<&Bound<'_, PyAny>>,
    step: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyObject> {
    vector_range(start, stop, step)
}

#[pyfunction(name = "range")]
#[pyo3(signature = (start, stop = None, step = None))]
pub fn vector_range(
    start: &Bound<'_, PyAny>,
    stop: Option<&Bound<'_, PyAny>>,
    step: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyObject> {
    Python::with_gil(|py| {
        // Detect if all arguments are integers
        let all_int = start.extract::<i64>().is_ok()
            && stop.as_ref().map_or(true, |s| s.extract::<i64>().is_ok())
            && step.as_ref().map_or(true, |s| s.extract::<i64>().is_ok());

        if all_int {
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
            Ok(VectorInt::new(out).into_py(py))
        } else {
            let s = start.extract::<f64>()?;
            let e = match &stop {
                Some(x) => x.extract::<f64>()?,
                None => 0.0,
            };
            let st = match &step {
                Some(x) => x.extract::<f64>()?,
                None => 1.0,
            };
            if st == 0.0 {
                return Err(pyo3::exceptions::PyValueError::new_err("step cannot be zero"));
            }
            let (start_val, stop_val) = if stop.is_some() { (s, e) } else { (0.0, s) };
            Ok(Vector::arange(start_val, Some(stop_val), st).into_py(py))
        }
    })
}

// ---------------------------------------------------------------------------
// Random constructors
// ---------------------------------------------------------------------------

/// Uniform random vector in [0, 1).
///
/// Examples:
///     >>> from rmath.vector import rand
///     >>> v = rand(100)
#[pyfunction(name = "rand", signature = (n, seed = None))]
pub fn vector_rand(n: usize, seed: Option<u64>) -> PyResult<Vector> {
    crate::alloc::check_fits::<f64>(n)?;
    let seed = seed.or_else(crate::rng::next_global_seed);
    Ok(Vector::new(crate::rng::fill_f64(n, &crate::rng::Dist::Uniform01, seed)))
}

/// Standard-normal random vector (mean=0, std=1).
///
/// Examples:
///     >>> from rmath.vector import randn
///     >>> v = randn(100)
#[pyfunction(name = "randn", signature = (n, seed = None))]
pub fn vector_randn(n: usize, seed: Option<u64>) -> PyResult<Vector> {
    crate::alloc::check_fits::<f64>(n)?;
    let seed = seed.or_else(crate::rng::next_global_seed);
    Ok(Vector::new(crate::rng::fill_f64(n, &crate::rng::Dist::Normal01, seed)))
}

/// Seeded uniform random vector — reproducible AND parallel.
#[pyfunction]
pub fn rand_seeded(n: usize, seed: u64) -> PyResult<Vector> {
    crate::alloc::check_fits::<f64>(n)?;
    Ok(vector_rand_seeded(n, seed))
}

/// Seeded standard-normal random vector — reproducible AND parallel.
#[pyfunction]
pub fn randn_seeded(n: usize, seed: u64) -> PyResult<Vector> {
    crate::alloc::check_fits::<f64>(n)?;
    Ok(Vector::new(crate::rng::fill_f64(n, &crate::rng::Dist::Normal01, Some(seed))))
}

/// Internal — callable from core.rs without PyO3 overhead.
pub fn vector_rand_seeded(n: usize, seed: u64) -> Vector {
    Vector::new(crate::rng::fill_f64(n, &crate::rng::Dist::Uniform01, Some(seed)))
}
