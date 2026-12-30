//! Python-side conversion: repr, string conversion, equality, callbacks.

use pyo3::prelude::*;
use pyo3::types::PyList;
use std::sync::Arc;

use crate::array::Array;
use crate::vector::core::{Vector, Vector32, VectorBool, VectorInt, VectorInt32};
use crate::vector::core::bool_vector::{
    Cmp, pack_f32_scalar, pack_f32_zip, pack_f64_scalar, pack_f64_zip, pack_pred,
    pack_i32_scalar, pack_i32_zip, pack_i32_zip_i64, pack_i64_scalar, pack_i64_zip,
    pack_i64_zip_i32,
};
use crate::vector::core::float_list_from;
use crate::vector::core::{INLINE_MAX, SAFE_ALLOC_LIMIT, VectorStorage, VectorStorage32};
use crate::vector::core::vector32::INLINE_MAX_F32;
use crate::vector::core::vector_int::{VectorStorageInt, INLINE_MAX_I64};
use crate::vector::core::vector_int32::{VectorStorageInt32, INLINE_MAX_I32};

#[pymethods]
impl Vector {
    // -----------------------------------------------------------------------
    // Functional ops (Python callbacks)
    // -----------------------------------------------------------------------

    /// Apply a Python callable elementwise: ``out[i] = f(self[i])``.
    ///
    /// Slower than native kernels (re-enters Python per element) but flexible;
    /// intended for small/medium vectors and ad-hoc transforms.
    pub fn map(&self, _py: Python<'_>, f: &Bound<'_, PyAny>) -> PyResult<Vector> {
        let data: Vec<f64> = self.with_slice(|sl| sl.to_vec());
        let mut out = Vec::with_capacity(data.len());
        for &x in &data {
            out.push(f.call1((x,))?.extract::<f64>()?);
        }
        Ok(Vector::from_arc(Arc::new(out)))
    }

    /// Apply a binary Python callable pairwise: ``out[i] = f(a[i], b[i])``.
    ///
    /// Accepts a Vector or any float sequence as ``other``. Raises
    /// ``ValueError`` on length mismatch.
    pub fn zip_map(
        &self,
        _py: Python<'_>,
        other: &Bound<'_, PyAny>,
        f: &Bound<'_, PyAny>,
    ) -> PyResult<Vector> {
        let b: Vec<f64> = if let Ok(v) = other.extract::<PyRef<Vector>>() {
            v.with_slice(|sl| sl.to_vec())
        } else if let Ok(seq) = other.extract::<Vec<f64>>() {
            seq
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "Expected Vector or Sequence[float]",
            ));
        };
        let a: Vec<f64> = self.with_slice(|sl| sl.to_vec());
        if a.len() != b.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Vectors must have the same length: {} vs {}",
                a.len(),
                b.len()
            )));
        }
        let mut out = Vec::with_capacity(a.len());
        for i in 0..a.len() {
            out.push(f.call1((a[i], b[i]))?.extract::<f64>()?);
        }
        Ok(Vector::from_arc(Arc::new(out)))
    }

}

#[pymethods]
impl Vector {
    // -----------------------------------------------------------------------
    // Equality
    // -----------------------------------------------------------------------

    /// Elementwise equality → VectorBool mask.
    pub fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_f64(self, other, Cmp::Eq).map(Into::into)
    }

    /// Elementwise ``self < other`` → VectorBool mask.
    pub fn __lt__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_f64(self, other, Cmp::Lt).map(Into::into)
    }
    /// Elementwise ``self <= other`` → VectorBool mask.
    pub fn __le__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_f64(self, other, Cmp::Le).map(Into::into)
    }
    /// Elementwise ``self > other`` → VectorBool mask.
    pub fn __gt__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_f64(self, other, Cmp::Gt).map(Into::into)
    }
    /// Elementwise ``self >= other`` → VectorBool mask.
    pub fn __ge__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_f64(self, other, Cmp::Ge).map(Into::into)
    }
    /// Elementwise ``self != other`` → VectorBool mask.
    ///
    /// Explicit because Python's derived ``__ne__`` (``not __eq__``) on a
    /// mask-returning ``__eq__`` would always be a single negated bit.
    pub fn __ne__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_f64(self, other, Cmp::Ne).map(Into::into)
    }

}

#[pymethods]
impl Vector {
    // -----------------------------------------------------------------------
    // Conversion
    // -----------------------------------------------------------------------

    /// Convert Vector elements to a Python list.
    pub fn to_list<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        crate::alloc::check_vector_len(self.len_internal())?;
        self.with_slice(|s| float_list_from(py, s))
    }
    /// Alias for `to_list()`.
    pub fn tolist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        self.to_list(py)
    }

    /// Create a zero-copy LazyPipeline from this Vector.
    ///
    /// Useful for chaining multiple operations without intermediate allocations.
    pub fn lazy(&self) -> crate::scalar::LazyPipeline {
        match &self.storage {
            VectorStorage::Heap(arc) => crate::scalar::from_shared_buffer(Arc::clone(arc)),
            VectorStorage::Inline(arr, n) => {
                crate::scalar::from_shared_buffer(Arc::new(arr[..*n].to_vec()))
            }
            VectorStorage::VirtualRange { start, step, count } => {
                if *count > SAFE_ALLOC_LIMIT {
                    panic!("MEMORY PROTECTION: Refusing to create lazy pipeline for range of {} elements (~{} GB).", 
                           count, (*count * 8) / 1_000_000_000);
                }
                let data: Vec<f64> = (0..*count).map(|i| start + i as f64 * step).collect();
                crate::scalar::from_shared_buffer(Arc::new(data))
            }
            VectorStorage::Projected { mapping, count } => {
                if *count > SAFE_ALLOC_LIMIT {
                    panic!("MEMORY PROTECTION: Refusing to create lazy pipeline for projected vector of {} elements (~{} GB).", 
                           count, (*count * 8) / 1_000_000_000);
                }
                let data: Vec<f64> = (0..*count).map(|i| mapping(i)).collect();
                crate::scalar::from_shared_buffer(Arc::new(data))
            }
        }
    }

    /// Consume this Vector into an Array without copying data (zero-copy for Heap sole owner).
    ///
    /// If the Vector's storage is Heap with sole ownership (`Arc::strong_count == 1`),
    /// the buffer is moved directly into the new Array. Otherwise, data is copied.
    ///
    /// After this call, the Vector becomes empty (shape [0]).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector.range(1_000_000)
    ///     >>> a = v.into_array()
    ///     >>> a.shape
    ///     [1000000]
    pub fn into_array(&mut self) -> Array {
        let data = match std::mem::replace(
            &mut self.storage,
            VectorStorage::Inline([0.0; INLINE_MAX], 0),
        ) {
            VectorStorage::Heap(arc) => match Arc::try_unwrap(arc) {
                Ok(vec) => vec,
                Err(arc) => arc.to_vec(),
            },
            VectorStorage::Inline(arr, n) => arr[..n].to_vec(),
            VectorStorage::VirtualRange { start, step, count } => {
                (0..count).map(|i| start + i as f64 * step).collect()
            }
            VectorStorage::Projected { mapping, count } => {
                (0..count).map(|i| mapping(i)).collect()
            }
        };
        let n = data.len();
        Array::from_flat(data, vec![n])
    }

    /// Internal: copy data to Vec (for benchmarking).
    pub fn copy_to_vec(&self) -> Vec<f64> {
        self.with_slice(|s| s.to_vec())
    }

}

#[pymethods]
impl Vector32 {
    /// Copy underlying data to a plain Vec<f32> (useful for benchmarking / interop).
    pub fn copy_to_vec(&self) -> Vec<f32> {
        self.with_slice(|s| s.to_vec())
    }

    /// Return a LazyPipeline over this vector's data (promoted to f64 for pipeline compatibility).
    pub fn lazy(&self) -> crate::scalar::LazyPipeline {
        let data_f64: Vec<f64> = self.with_slice(|s| s.iter().map(|&x| x as f64).collect());
        crate::scalar::from_shared_buffer(Arc::new(data_f64))
    }
}

#[pymethods]
impl Vector32 {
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
}

#[pymethods]
impl Vector32 {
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
}

#[pymethods]
impl VectorInt {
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
        if self.len_internal() != other.len_internal() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "zip_map: length mismatch: {} vs {}",
                self.len_internal(),
                other.len_internal()
            )));
        }
        self.with_slice(|a| {
            other.with_slice(|b| {
                let out: Vec<i64> = a.iter().zip(b.iter())
                    .map(|(&x, &y)| f.call1((x, y))?.extract::<i64>())
                    .collect::<PyResult<Vec<i64>>>()?;
                Ok(VectorInt::new(out))
            })
        })
    }
}
#[pymethods]
impl VectorInt32 {
    // ── Functional ──────────────────────────────────────────────────────────

    pub fn map(&self, f: &Bound<'_, PyAny>) -> PyResult<VectorInt32> {
        self.with_slice(|s| {
            let out: Vec<i32> = s.iter()
                .map(|&x| f.call1((x,))?.extract::<i32>())
                .collect::<PyResult<Vec<i32>>>()?;
            Ok(VectorInt32::new(out))
        })
    }

    pub fn zip_map(&self, other: &VectorInt32, f: &Bound<'_, PyAny>) -> PyResult<VectorInt32> {
        if self.len_internal() != other.len_internal() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "zip_map: length mismatch: {} vs {}",
                self.len_internal(),
                other.len_internal()
            )));
        }
        self.with_slice(|a| {
            other.with_slice(|b| {
                let out: Vec<i32> = a.iter().zip(b.iter())
                    .map(|(&x, &y)| f.call1((x, y))?.extract::<i32>())
                    .collect::<PyResult<Vec<i32>>>()?;
                Ok(VectorInt32::new(out))
            })
        })
    }
}


#[pymethods]
impl VectorInt {
    pub fn to_list(&self) -> Vec<i64> { self.to_list_internal() }

    pub fn tolist(&self) -> Vec<i64> { self.to_list_internal() }
}
#[pymethods]
impl VectorInt32 {
    pub fn to_list(&self) -> Vec<i32> { self.to_list_internal() }

    pub fn tolist(&self) -> Vec<i32> { self.to_list_internal() }
}


#[pymethods]
impl VectorInt {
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

    /// Copy underlying data to a plain Vec<i64> (useful for benchmarking / interop).
    pub fn copy_to_vec(&self) -> Vec<i64> {
        self.with_slice(|s| s.to_vec())
    }

    /// Return a LazyPipeline over this vector's data (promoted to f64 for pipeline compatibility).
    pub fn lazy(&self) -> crate::scalar::LazyPipeline {
        let data_f64: Vec<f64> = self.with_slice(|s| s.iter().map(|&x| x as f64).collect());
        crate::scalar::from_shared_buffer(Arc::new(data_f64))
    }

    /// Consume this VectorInt into an Array (promoted to float64).
    ///
    /// After this call, the VectorInt becomes empty (shape [0]).
    pub fn into_array(&mut self) -> Array {
        let data_i64 = match std::mem::replace(
            &mut self.storage,
            VectorStorageInt::Inline([0; INLINE_MAX_I64], 0),
        ) {
            VectorStorageInt::Heap(arc) => match Arc::try_unwrap(arc) {
                Ok(vec) => vec,
                Err(arc) => arc.to_vec(),
            },
            VectorStorageInt::Inline(arr, n) => arr[..n].to_vec(),
        };
        let data: Vec<f64> = data_i64.into_iter().map(|x| x as f64).collect();
        let n = data.len();
        Array::from_flat(data, vec![n])
    }
}
#[pymethods]
impl VectorInt32 {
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

    /// Copy underlying data to a plain Vec<i32> (useful for benchmarking / interop).
    pub fn copy_to_vec(&self) -> Vec<i32> {
        self.with_slice(|s| s.to_vec())
    }

    /// Return a LazyPipeline over this vector's data (promoted to f64 for pipeline compatibility).
    pub fn lazy(&self) -> crate::scalar::LazyPipeline {
        let data_f64: Vec<f64> = self.with_slice(|s| s.iter().map(|&x| x as f64).collect());
        crate::scalar::from_shared_buffer(Arc::new(data_f64))
    }

    /// Consume this VectorInt32 into an Array (promoted to float64).
    ///
    /// After this call, the VectorInt32 becomes empty (shape [0]).
    pub fn into_array(&mut self) -> Array {
        let data_i64 = match std::mem::replace(
            &mut self.storage,
            VectorStorageInt32::Inline([0; INLINE_MAX_I32], 0),
        ) {
            VectorStorageInt32::Heap(arc) => match Arc::try_unwrap(arc) {
                Ok(vec) => vec,
                Err(arc) => arc.to_vec(),
            },
            VectorStorageInt32::Inline(arr, n) => arr[..n].to_vec(),
        };
        let data: Vec<f64> = data_i64.into_iter().map(|x| x as f64).collect();
        let n = data.len();
        Array::from_flat(data, vec![n])
    }
}

// ── Elementwise ordered comparisons ────────────────────────────────────────
//
// `< <= > >= == !=` compare elementwise and return a VectorBool mask
// (bit-packed, 1 bit/element). Any operand involving a float promotes to
// f64 (numpy semantics); int-int operands compare in i64 (exact, lossless).
// Length mismatch raises ``ValueError("length mismatch")``, junk operands
// raise ``TypeError`` — mirroring the pre-existing ``Vector.__eq__``.

// All arms operate on native slices with per-element casts — never a
// whole-vector ``to_f64``/``to_i64`` temp copy. The conversions are plain
// ``x as f64`` / ``x as i64`` per element, so results are bit-identical to
// converting the whole vector up front.

#[inline]
fn check_len(a: usize, b: usize) -> PyResult<()> {
    if a != b {
        return Err(pyo3::exceptions::PyValueError::new_err("length mismatch"));
    }
    Ok(())
}


fn cmp_f64(
    this: &Vector,
    other: &Bound<'_, PyAny>,
    op: Cmp,
) -> PyResult<VectorBool> {
    if let Ok(s) = other.extract::<f64>() {
        return Ok(this.with_slice(|sl| pack_f64_scalar(sl, op, s)));
    }
    if let Ok(v) = other.extract::<PyRef<Vector>>() {
        check_len(this.len_internal(), v.len_internal())?;
        return Ok(this.with_slice(|s1| v.with_slice(|s2| pack_f64_zip(s1, s2, op))));
    }
    if let Ok(v) = other.extract::<PyRef<Vector32>>() {
        check_len(this.len_internal(), v.len_internal())?;
        return Ok(this.with_slice(|s1| {
            v.with_slice(|s2| pack_pred(s1.len(), |i| op.f64(s1[i], s2[i] as f64)))
        }));
    }
    if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
        check_len(this.len_internal(), v.len_internal())?;
        return Ok(this.with_slice(|s1| {
            v.with_slice(|s2| pack_pred(s1.len(), |i| op.f64(s1[i], s2[i] as f64)))
        }));
    }
    if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
        check_len(this.len_internal(), v.len_internal())?;
        return Ok(this.with_slice(|s1| {
            v.with_slice(|s2| pack_pred(s1.len(), |i| op.f64(s1[i], s2[i] as f64)))
        }));
    }
    if let Ok(v) = other.extract::<PyRef<VectorBool>>() {
        check_len(this.len_internal(), v.len_internal())?;
        let words = v.words();
        return Ok(this.with_slice(|s1| {
            pack_pred(s1.len(), |i| {
                op.f64(s1[i], if words[i >> 6] >> (i & 63) & 1 != 0 { 1.0 } else { 0.0 })
            })
        }));
    }
    if let Ok(seq) = other.extract::<Vec<f64>>() {
        check_len(this.len_internal(), seq.len())?;
        return Ok(this.with_slice(|s1| pack_f64_zip(s1, seq.as_slice(), op)));
    }
    Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector"))
}

fn cmp_f32(
    this: &Vector32,
    other: &Bound<'_, PyAny>,
    op: Cmp,
) -> PyResult<VectorBool> {
    if let Ok(s) = other.extract::<f64>() {
        return Ok(this.with_slice(|sl| pack_f32_scalar(sl, op, s)));
    }
    if let Ok(v) = other.extract::<PyRef<Vector32>>() {
        check_len(this.len_internal(), v.len_internal())?;
        return Ok(this.with_slice(|s1| v.with_slice(|s2| pack_f32_zip(s1, s2, op))));
    }
    if let Ok(v) = other.extract::<PyRef<Vector>>() {
        check_len(this.len_internal(), v.len_internal())?;
        return Ok(this.with_slice(|s1| {
            v.with_slice(|s2| pack_pred(s1.len(), |i| op.f64(s1[i] as f64, s2[i])))
        }));
    }
    if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
        check_len(this.len_internal(), v.len_internal())?;
        return Ok(this.with_slice(|s1| {
            v.with_slice(|s2| pack_pred(s1.len(), |i| op.f64(s1[i] as f64, s2[i] as f64)))
        }));
    }
    if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
        check_len(this.len_internal(), v.len_internal())?;
        return Ok(this.with_slice(|s1| {
            v.with_slice(|s2| pack_pred(s1.len(), |i| op.f64(s1[i] as f64, s2[i] as f64)))
        }));
    }
    if let Ok(v) = other.extract::<PyRef<VectorBool>>() {
        check_len(this.len_internal(), v.len_internal())?;
        let words = v.words();
        return Ok(this.with_slice(|s1| {
            pack_pred(s1.len(), |i| {
                op.f64(s1[i] as f64, if words[i >> 6] >> (i & 63) & 1 != 0 { 1.0 } else { 0.0 })
            })
        }));
    }
    if let Ok(seq) = other.extract::<Vec<f64>>() {
        check_len(this.len_internal(), seq.len())?;
        return Ok(this.with_slice(|s1| {
            pack_pred(s1.len(), |i| op.f64(s1[i] as f64, seq[i]))
        }));
    }
    Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector"))
}

fn cmp_int(
    this: &VectorInt,
    other: &Bound<'_, PyAny>,
    op: Cmp,
) -> PyResult<VectorBool> {
    if let Ok(s) = other.extract::<i64>() {
        return Ok(this.with_slice(|sl| pack_i64_scalar(sl, op, s)));
    }
    if let Ok(s) = other.extract::<f64>() {
        return Ok(this.with_slice(|sl| {
            pack_pred(sl.len(), |i| op.f64(sl[i] as f64, s))
        }));
    }
    if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
        check_len(this.len_internal(), v.len_internal())?;
        return Ok(this.with_slice(|s1| v.with_slice(|s2| pack_i64_zip(s1, s2, op))));
    }
    if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
        check_len(this.len_internal(), v.len_internal())?;
        return Ok(this.with_slice(|s1| v.with_slice(|s2| pack_i64_zip_i32(s1, s2, op))));
    }
    if let Ok(v) = other.extract::<PyRef<Vector>>() {
        check_len(this.len_internal(), v.len_internal())?;
        return Ok(this.with_slice(|s1| {
            v.with_slice(|s2| pack_pred(s1.len(), |i| op.f64(s1[i] as f64, s2[i])))
        }));
    }
    if let Ok(v) = other.extract::<PyRef<Vector32>>() {
        check_len(this.len_internal(), v.len_internal())?;
        return Ok(this.with_slice(|s1| {
            v.with_slice(|s2| pack_pred(s1.len(), |i| op.f64(s1[i] as f64, s2[i] as f64)))
        }));
    }
    if let Ok(v) = other.extract::<PyRef<VectorBool>>() {
        check_len(this.len_internal(), v.len_internal())?;
        let words = v.words();
        return Ok(this.with_slice(|s1| {
            pack_pred(s1.len(), |i| {
                op.i64(s1[i], if words[i >> 6] >> (i & 63) & 1 != 0 { 1 } else { 0 })
            })
        }));
    }
    if let Ok(seq) = other.extract::<Vec<i64>>() {
        check_len(this.len_internal(), seq.len())?;
        return Ok(this.with_slice(|s1| pack_i64_zip(s1, seq.as_slice(), op)));
    }
    if let Ok(seq) = other.extract::<Vec<f64>>() {
        check_len(this.len_internal(), seq.len())?;
        return Ok(this.with_slice(|s1| {
            pack_pred(s1.len(), |i| op.f64(s1[i] as f64, seq[i]))
        }));
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "Expected int, float, or VectorInt",
    ))
}

fn cmp_i32(
    this: &VectorInt32,
    other: &Bound<'_, PyAny>,
    op: Cmp,
) -> PyResult<VectorBool> {
    if let Ok(s) = other.extract::<i64>() {
        return Ok(this.with_slice(|sl| pack_i32_scalar(sl, op, s)));
    }
    if let Ok(s) = other.extract::<f64>() {
        return Ok(this.with_slice(|sl| {
            pack_pred(sl.len(), |i| op.f64(sl[i] as f64, s))
        }));
    }
    if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
        check_len(this.len_internal(), v.len_internal())?;
        return Ok(this.with_slice(|s1| v.with_slice(|s2| pack_i32_zip(s1, s2, op))));
    }
    if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
        check_len(this.len_internal(), v.len_internal())?;
        return Ok(this.with_slice(|s1| v.with_slice(|s2| pack_i32_zip_i64(s1, s2, op))));
    }
    if let Ok(v) = other.extract::<PyRef<Vector>>() {
        check_len(this.len_internal(), v.len_internal())?;
        return Ok(this.with_slice(|s1| {
            v.with_slice(|s2| pack_pred(s1.len(), |i| op.f64(s1[i] as f64, s2[i])))
        }));
    }
    if let Ok(v) = other.extract::<PyRef<Vector32>>() {
        check_len(this.len_internal(), v.len_internal())?;
        return Ok(this.with_slice(|s1| {
            v.with_slice(|s2| pack_pred(s1.len(), |i| op.f64(s1[i] as f64, s2[i] as f64)))
        }));
    }
    if let Ok(v) = other.extract::<PyRef<VectorBool>>() {
        check_len(this.len_internal(), v.len_internal())?;
        let words = v.words();
        return Ok(this.with_slice(|s1| {
            pack_pred(s1.len(), |i| {
                op.i64(s1[i] as i64, if words[i >> 6] >> (i & 63) & 1 != 0 { 1 } else { 0 })
            })
        }));
    }
    if let Ok(seq) = other.extract::<Vec<i64>>() {
        check_len(this.len_internal(), seq.len())?;
        return Ok(this.with_slice(|s1| pack_i32_zip_i64(s1, seq.as_slice(), op)));
    }
    if let Ok(seq) = other.extract::<Vec<f64>>() {
        check_len(this.len_internal(), seq.len())?;
        return Ok(this.with_slice(|s1| {
            pack_pred(s1.len(), |i| op.f64(s1[i] as f64, seq[i]))
        }));
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "Expected int, float, or VectorInt",
    ))
}

#[pymethods]
impl Vector32 {
    /// Elementwise ``self < other`` → VectorBool mask.
    pub fn __lt__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_f32(self, other, Cmp::Lt).map(Into::into)
    }
    /// Elementwise ``self <= other`` → VectorBool mask.
    pub fn __le__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_f32(self, other, Cmp::Le).map(Into::into)
    }
    /// Elementwise ``self > other`` → VectorBool mask.
    pub fn __gt__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_f32(self, other, Cmp::Gt).map(Into::into)
    }
    /// Elementwise ``self >= other`` → VectorBool mask.
    pub fn __ge__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_f32(self, other, Cmp::Ge).map(Into::into)
    }
    /// Elementwise ``self == other`` → VectorBool mask.
    pub fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_f32(self, other, Cmp::Eq).map(Into::into)
    }
    /// Elementwise ``self != other`` → VectorBool mask.
    pub fn __ne__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_f32(self, other, Cmp::Ne).map(Into::into)
    }
}

#[pymethods]
impl VectorInt {
    /// Elementwise ``self < other`` → VectorBool mask.
    pub fn __lt__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_int(self, other, Cmp::Lt).map(Into::into)
    }
    /// Elementwise ``self <= other`` → VectorBool mask.
    pub fn __le__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_int(self, other, Cmp::Le).map(Into::into)
    }
    /// Elementwise ``self > other`` → VectorBool mask.
    pub fn __gt__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_int(self, other, Cmp::Gt).map(Into::into)
    }
    /// Elementwise ``self >= other`` → VectorBool mask.
    pub fn __ge__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_int(self, other, Cmp::Ge).map(Into::into)
    }
    /// Elementwise ``self == other`` → VectorBool mask.
    pub fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_int(self, other, Cmp::Eq).map(Into::into)
    }
    /// Elementwise ``self != other`` → VectorBool mask.
    pub fn __ne__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_int(self, other, Cmp::Ne).map(Into::into)
    }
}

#[pymethods]
impl VectorInt32 {
    /// Elementwise ``self < other`` → VectorBool mask.
    pub fn __lt__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_i32(self, other, Cmp::Lt).map(Into::into)
    }
    /// Elementwise ``self <= other`` → VectorBool mask.
    pub fn __le__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_i32(self, other, Cmp::Le).map(Into::into)
    }
    /// Elementwise ``self > other`` → VectorBool mask.
    pub fn __gt__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_i32(self, other, Cmp::Gt).map(Into::into)
    }
    /// Elementwise ``self >= other`` → VectorBool mask.
    pub fn __ge__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_i32(self, other, Cmp::Ge).map(Into::into)
    }
    /// Elementwise ``self == other`` → VectorBool mask.
    pub fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_i32(self, other, Cmp::Eq).map(Into::into)
    }
    /// Elementwise ``self != other`` → VectorBool mask.
    pub fn __ne__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_i32(self, other, Cmp::Ne).map(Into::into)
    }
}

