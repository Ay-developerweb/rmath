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
    pub fn py_new(data: Bound<'_, PyAny>) -> PyResult<Self> {
        // Fast path 1: NumPy contiguous array (single native memcpy)
        if let Ok(np_arr) = data.extract::<PyReadonlyArrayDyn<f64>>() {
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

        // Fast path 3: If passing an Array, convert if 1-D or 2-D (1xN/Nx1)
        if let Ok(a) = data.extract::<PyRef<Array>>() {
            if a.ndim() > 2 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Cannot create Vector from N-D array (ndim > 2)",
                ));
            }
            return Ok(Vector::new(a.data().to_vec()));
        }

        // Fast path 4: If passing a Vector32
        if let Ok(v32) = data.extract::<PyRef<crate::vector::vector32::Vector32>>() {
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
                    let it = pyo3::ffi::PyList_GET_ITEM(ptr, i as pyo3::ffi::Py_ssize_t);
                    if pyo3::ffi::PyFloat_Check(it) == 0 {
                        all_float = false;
                        break;
                    }
                    out.push(pyo3::ffi::PyFloat_AS_DOUBLE(it));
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
    pub fn to_f32(&self) -> crate::vector::vector32::Vector32 {
        self.with_slice(|s| {
            let f32_vec: Vec<f32> = s.iter().map(|&x| x as f32).collect();
            crate::vector::vector32::Vector32::new(f32_vec)
        })
    }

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
                    Ok(crate::vector::vector_int::VectorInt::new(int_vec).into_py(py))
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

    /// Create a Vector from any buffer-protocol compliant Python object.
    #[staticmethod]
    pub fn from_buffer(buffer: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::py_new(buffer.clone())
    }

    /// Create a Vector filled with zeros.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector.zeros(3)
    ///     Vector([0.0, 0.0, 0.0])
    #[staticmethod]
    pub fn zeros(n: usize) -> Self {
        Vector::zeros_internal(n)
    }

    /// Create a Vector filled with ones.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector.ones(3)
    ///     Vector([1.0, 1.0, 1.0])
    #[staticmethod]
    pub fn ones(n: usize) -> Self {
        Vector::ones_internal(n)
    }

    /// Create a Vector filled with a specific value.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector.full(3, 42.0)
    ///     Vector([42.0, 42.0, 42.0])
    #[staticmethod]
    pub fn full(n: usize, val: f64) -> Self {
        Vector::full_internal(n, val)
    }

    /// Create a Vector of `n` uniform random values in [0, 1).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> len(Vector.random(5))
    ///     5
    #[staticmethod]
    pub fn random(n: usize) -> Self {
        crate::vector::ops::vector_rand(n)
    }

    /// Create a Vector of `n` standard-normal (Z ~ N(0,1)) samples.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> len(Vector.randn(5))
    ///     5
    #[staticmethod]
    pub fn randn(n: usize) -> Self {
        crate::vector::ops::vector_randn(n)
    }

    /// Create a reproducible uniform-random Vector using a fixed seed.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector.rand_seeded(3, 42)
    ///     Vector([0.52655741, 0.54272521, 0.6364651], dtype=float64)
    #[staticmethod]
    pub fn rand_seeded(n: usize, seed: u64) -> Self {
        crate::vector::ops::vector_rand_seeded(n, seed)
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
    pub fn linspace(start: f64, stop: f64, num: usize) -> Self {
        if num == 0 {
            return Vector::new(vec![]);
        }
        if num == 1 {
            return Vector::new(vec![start]);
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
