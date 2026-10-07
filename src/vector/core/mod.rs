use crate::array::Array;
use pyo3::prelude::*;
use pyo3::types::{PyList, PySlice};
use numpy::{PyUntypedArrayMethods, PyReadonlyArrayDyn, PyArray1};
use rayon::prelude::*;
use std::sync::Arc;

mod storage;
mod vector;

pub use storage::VectorStorage;
pub use vector::{Vector, VectorIter};

use super::predicates::{fast_filter_bool_mask, fast_filter_f64_mask};

/// Build a Python list of floats with one preallocated allocation and no
/// per-element pyo3 object plumbing (preallocated + PyFloat_FromDouble).
#[inline]
pub(crate) fn float_list_from<'py>(py: Python<'py>, data: &[f64]) -> PyResult<Bound<'py, PyList>> {
    use pyo3::ffi;
    let n = data.len();
    unsafe {
        let ptr = ffi::PyList_New(n as ffi::Py_ssize_t);
        if ptr.is_null() {
            return Err(PyErr::fetch(py));
        }
        for (i, &x) in data.iter().enumerate() {
            let f = ffi::PyFloat_FromDouble(x);
            if f.is_null() {
                ffi::Py_DECREF(ptr);
                return Err(PyErr::fetch(py));
            }
            ffi::PyList_SET_ITEM(ptr, i as ffi::Py_ssize_t, f);
        }
        let obj = Bound::<PyAny>::from_owned_ptr(py, ptr);
        obj.downcast_into::<PyList>()
            .map_err(|_| pyo3::exceptions::PySystemError::new_err("float_list_from: list build failed"))
    }
}

// ---------------------------------------------------------------------------
// Parallelism thresholds (empirically calibrated, tuneable)
//
//   INLINE_MAX  : vectors at or below this count use stack storage and
//                 purely serial scalar loops.  32 f64 = 256 bytes, fits in
//                 L1 cache.  Never touch Rayon.
//
//   PAR_THRESHOLD : vectors at or above this count use Rayon par_iter.
//                 Below this, serial iteration beats Rayon due to the
//                 thread-wake cost (measured 10-40us) for the light
//                 scans/maps/sorts routed here. Aligned at 32_768 with
//                 kernels::PAR_THRESHOLD and ELEM_PAR_THRESHOLD; heavy
//                 transcendentals bypass this via simd_trig batches.
// ---------------------------------------------------------------------------
pub(crate) const INLINE_MAX: usize = 32;
pub(crate) const PAR_THRESHOLD: usize = 32_768;
// Cheap elementwise arithmetic (~1ns/element): below this count the Rayon
// wake (measured 10-40us) costs more than the parallel work. Matches
// kernels::PAR_THRESHOLD / Array elementwise so both backends switch at
// the same size.
pub(crate) const ELEM_PAR_THRESHOLD: usize = 32_768;
pub(crate) const SAFE_ALLOC_LIMIT: usize = 250_000_000; // ~2GB safety limit

/// Fast bit-level transformation converting f64 into sortable u64 with total IEEE-754 ordering.
#[inline(always)]
pub fn f64_to_sortable_u64(val: f64) -> u64 {
    let bits = val.to_bits();
    if (bits & 0x8000_0000_0000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000_0000_0000
    }
}

// 8-lane min/max kernels (same tuning as array::ops::fast_min_f64):
// independent lanes keep the chain dependency-free, const trip count lets
// LLVM vectorize the NaN test to compare+movemask.
#[inline(always)]
pub(crate) fn fast_min_slice(s: &[f64]) -> f64 {
    if s.is_empty() {
        return f64::INFINITY;
    }
    let mut chunks = s.chunks_exact(8);
    let mut m0 = f64::INFINITY;
    let mut m1 = f64::INFINITY;
    let mut m2 = f64::INFINITY;
    let mut m3 = f64::INFINITY;
    let mut m4 = f64::INFINITY;
    let mut m5 = f64::INFINITY;
    let mut m6 = f64::INFINITY;
    let mut m7 = f64::INFINITY;
    let mut has_nan = false;
    for c in &mut chunks {
        if c[0] < m0 { m0 = c[0]; }
        if c[1] < m1 { m1 = c[1]; }
        if c[2] < m2 { m2 = c[2]; }
        if c[3] < m3 { m3 = c[3]; }
        if c[4] < m4 { m4 = c[4]; }
        if c[5] < m5 { m5 = c[5]; }
        if c[6] < m6 { m6 = c[6]; }
        if c[7] < m7 { m7 = c[7]; }
        let arr: &[f64; 8] = c.try_into().unwrap();
        has_nan |= arr.iter().any(|&v| v.is_nan());
    }
    let mut min_val = if m0 < m1 { m0 } else { m1 };
    let min_23 = if m2 < m3 { m2 } else { m3 };
    let min_45 = if m4 < m5 { m4 } else { m5 };
    let min_67 = if m6 < m7 { m6 } else { m7 };
    min_val = if min_val < min_23 { min_val } else { min_23 };
    let min_47 = if min_45 < min_67 { min_45 } else { min_67 };
    min_val = if min_val < min_47 { min_val } else { min_47 };
    for &rem in chunks.remainder() {
        if rem < min_val { min_val = rem; }
        has_nan |= rem.is_nan();
    }
    if has_nan { f64::NAN } else { min_val }
}

#[inline(always)]
pub(crate) fn fast_max_slice(s: &[f64]) -> f64 {
    if s.is_empty() {
        return f64::NEG_INFINITY;
    }
    let mut chunks = s.chunks_exact(8);
    let mut m0 = f64::NEG_INFINITY;
    let mut m1 = f64::NEG_INFINITY;
    let mut m2 = f64::NEG_INFINITY;
    let mut m3 = f64::NEG_INFINITY;
    let mut m4 = f64::NEG_INFINITY;
    let mut m5 = f64::NEG_INFINITY;
    let mut m6 = f64::NEG_INFINITY;
    let mut m7 = f64::NEG_INFINITY;
    let mut has_nan = false;
    for c in &mut chunks {
        if c[0] > m0 { m0 = c[0]; }
        if c[1] > m1 { m1 = c[1]; }
        if c[2] > m2 { m2 = c[2]; }
        if c[3] > m3 { m3 = c[3]; }
        if c[4] > m4 { m4 = c[4]; }
        if c[5] > m5 { m5 = c[5]; }
        if c[6] > m6 { m6 = c[6]; }
        if c[7] > m7 { m7 = c[7]; }
        let arr: &[f64; 8] = c.try_into().unwrap();
        has_nan |= arr.iter().any(|&v| v.is_nan());
    }
    let mut max_val = if m0 > m1 { m0 } else { m1 };
    let max_23 = if m2 > m3 { m2 } else { m3 };
    let max_45 = if m4 > m5 { m4 } else { m5 };
    let max_67 = if m6 > m7 { m6 } else { m7 };
    max_val = if max_val > max_23 { max_val } else { max_23 };
    let max_47 = if max_45 > max_67 { max_45 } else { max_67 };
    max_val = if max_val > max_47 { max_val } else { max_47 };
    for &rem in chunks.remainder() {
        if rem > max_val { max_val = rem; }
        has_nan |= rem.is_nan();
    }
    if has_nan { f64::NAN } else { max_val }
}

// ---------------------------------------------------------------------------
// Internal Rust API — no PyO3 annotations, used by ops.rs and pipeline bridge
// ---------------------------------------------------------------------------
impl Vector {
    // --- Construction helpers ---

    pub fn new(data: Vec<f64>) -> Self {
        let n = data.len();
        if n <= INLINE_MAX {
            let mut arr = [0.0_f64; INLINE_MAX];
            arr[..n].copy_from_slice(&data);
            Vector {
                storage: VectorStorage::Inline(arr, n),
            }
        } else {
            Vector {
                storage: VectorStorage::Heap(Arc::new(data)),
            }
        }
    }

    pub fn from_arc(arc: Arc<Vec<f64>>) -> Self {
        let n = arc.len();
        if n <= INLINE_MAX {
            let mut arr = [0.0_f64; INLINE_MAX];
            arr[..n].copy_from_slice(&arc);
            Vector {
                storage: VectorStorage::Inline(arr, n),
            }
        } else {
            Vector {
                storage: VectorStorage::Heap(arc),
            }
        }
    }

    pub fn zeros_internal(n: usize) -> Self {
        if n <= INLINE_MAX {
            Vector {
                storage: VectorStorage::Inline([0.0; INLINE_MAX], n),
            }
        } else {
            if n > SAFE_ALLOC_LIMIT {
                panic!(
                    "MEMORY PROTECTION: Refusing to allocate zeros for {} elements (~{} GB).",
                    n,
                    (n * 8) / 1_000_000_000
                );
            }
            Vector::new(vec![0.0; n])
        }
    }

    pub fn ones_internal(n: usize) -> Self {
        if n <= INLINE_MAX {
            let mut arr = [0.0_f64; INLINE_MAX];
            arr[..n].fill(1.0);
            Vector {
                storage: VectorStorage::Inline(arr, n),
            }
        } else {
            if n > SAFE_ALLOC_LIMIT {
                panic!(
                    "MEMORY PROTECTION: Refusing to allocate ones for {} elements (~{} GB).",
                    n,
                    (n * 8) / 1_000_000_000
                );
            }
            Vector::new(vec![1.0; n])
        }
    }

    pub fn full_internal(n: usize, val: f64) -> Self {
        if n <= INLINE_MAX {
            let mut arr = [0.0_f64; INLINE_MAX];
            arr[..n].fill(val);
            Vector {
                storage: VectorStorage::Inline(arr, n),
            }
        } else {
            if n > SAFE_ALLOC_LIMIT {
                panic!("MEMORY PROTECTION: Refusing to allocate filled vector for {} elements (~{} GB).", 
                       n, (n * 8) / 1_000_000_000);
            }
            Vector::new(vec![val; n])
        }
    }

    // --- Slice access ---

    #[inline(always)]
    pub fn len_internal(&self) -> usize {
        match &self.storage {
            VectorStorage::Inline(_, n) => *n,
            VectorStorage::Heap(v) => v.len(),
            VectorStorage::VirtualRange { count, .. } => *count,
            VectorStorage::Projected { count, .. } => *count,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len_internal() == 0
    }

    /// Borrow the underlying slice, run f, return result.
    ///
    /// WARNING: For VirtualRange storage, this triggers "Materialization"
    /// into a temporary heap buffer. If the range exceeds SAFE_ALLOC_LIMIT,
    /// it will raise a protection error to prevent system freezing.
    #[inline(always)]
    pub fn with_slice<R, F: FnOnce(&[f64]) -> R>(&self, f: F) -> R {
        match &self.storage {
            VectorStorage::Inline(arr, n) => f(&arr[..*n]),
            VectorStorage::Heap(v) => f(v.as_slice()),
            VectorStorage::VirtualRange { start, step, count } => {
                if *count > SAFE_ALLOC_LIMIT {
                    panic!("MEMORY PROTECTION: Refusing to materialize a range of {} elements (~{} GB). This would freeze your computer. Use functional reductions (mean, sum) which support virtual vectors.", 
                           count, (*count * 8) / 1_000_000_000);
                }
                let data: Vec<f64> = (0..*count).map(|i| start + i as f64 * step).collect();
                f(&data)
            }
            VectorStorage::Projected { mapping, count } => {
                if *count > SAFE_ALLOC_LIMIT {
                    panic!("MEMORY PROTECTION: Refusing to materialize a projected vector of {} elements (~{} GB).", 
                           count, (*count * 8) / 1_000_000_000);
                }
                let data: Vec<f64> = (0..*count).map(|i| mapping(i)).collect();
                f(&data)
            }
        }
    }

    /// Internal "get" that bypasses slice materialization.
    #[inline(always)]
    pub fn get_internal(&self, i: usize) -> f64 {
        match &self.storage {
            VectorStorage::Inline(arr, _) => arr[i],
            VectorStorage::Heap(arc) => arc[i],
            VectorStorage::VirtualRange { start, step, .. } => start + i as f64 * step,
            VectorStorage::Projected { mapping, .. } => mapping(i),
        }
    }

    // --- Elementwise map — respects tiers ---
    //
    // Inline: pure scalar loop, stays Inline if result fits.
    // Heap small (< PAR_THRESHOLD): serial iterator.
    // Heap large (>= PAR_THRESHOLD): Rayon par_iter.
    pub fn map_internal<F>(&self, f: F) -> Vector
    where
        F: Fn(f64) -> f64 + Sync + Send + 'static,
    {
        self.map_with_threshold(PAR_THRESHOLD, f)
    }

    /// `map_internal` with an explicit parallel threshold. Cheap elementwise
    /// ops pass `ELEM_PAR_THRESHOLD`; transcendentals keep `PAR_THRESHOLD`.
    pub(crate) fn map_with_threshold<F>(&self, thr: usize, f: F) -> Vector
    where
        F: Fn(f64) -> f64 + Sync + Send + 'static,
    {
        match &self.storage {
            VectorStorage::Inline(arr, n) => {
                let mut out = [0.0_f64; INLINE_MAX];
                for i in 0..*n {
                    out[i] = f(arr[i]);
                }
                Vector {
                    storage: VectorStorage::Inline(out, *n),
                }
            }
            VectorStorage::Heap(v) => {
                let n = v.len();
                if n > SAFE_ALLOC_LIMIT {
                    let v_arc = Arc::clone(v);
                    let f_arc = Arc::new(f);
                    return Vector {
                        storage: VectorStorage::Projected {
                            mapping: Arc::new(move |i| f_arc(v_arc[i])),
                            count: n,
                        },
                    };
                }
                let data: Vec<f64> = if n >= thr {
                    let mut out: Vec<f64> = Vec::with_capacity(n);
                    unsafe { out.set_len(n); }
                    let chunk_size = (n / (rayon::current_num_threads() * 4)).max(4096);
                    out.par_chunks_mut(chunk_size)
                        .zip(v.par_chunks(chunk_size))
                        .for_each(|(dst, src)| {
                            let len = dst.len();
                            let p_d = dst.as_mut_ptr();
                            let p_s = src.as_ptr();
                            let mut i = 0;
                            while i + 8 <= len {
                                unsafe {
                                    *p_d.add(i) = f(*p_s.add(i));
                                    *p_d.add(i + 1) = f(*p_s.add(i + 1));
                                    *p_d.add(i + 2) = f(*p_s.add(i + 2));
                                    *p_d.add(i + 3) = f(*p_s.add(i + 3));
                                    *p_d.add(i + 4) = f(*p_s.add(i + 4));
                                    *p_d.add(i + 5) = f(*p_s.add(i + 5));
                                    *p_d.add(i + 6) = f(*p_s.add(i + 6));
                                    *p_d.add(i + 7) = f(*p_s.add(i + 7));
                                }
                                i += 8;
                            }
                            while i < len {
                                unsafe {
                                    *p_d.add(i) = f(*p_s.add(i));
                                }
                                i += 1;
                            }
                        });
                    out
                } else {
                    v.iter().map(|&x| f(x)).collect()
                };
                Vector::from_arc(Arc::new(data))
            }
            VectorStorage::VirtualRange { start, step, count } => {
                let n = *count;
                let s = *start;
                let st = *step;
                if n > SAFE_ALLOC_LIMIT {
                    let f_arc = Arc::new(f);
                    return Vector {
                        storage: VectorStorage::Projected {
                            mapping: Arc::new(move |i| f_arc(s + i as f64 * st)),
                            count: n,
                        },
                    };
                }
                let data: Vec<f64> = if n >= thr {
                    (0..n)
                        .into_par_iter()
                        .map(|i| f(s + (i as f64 * st)))
                        .collect()
                } else {
                    (0..n).map(|i| f(s + (i as f64 * st))).collect()
                };
                Vector::from_arc(Arc::new(data))
            }
            VectorStorage::Projected { mapping, count } => {
                let n = *count;
                let m_arc = Arc::clone(mapping);
                let f_arc = Arc::new(f);
                Vector {
                    storage: VectorStorage::Projected {
                        mapping: Arc::new(move |i| f_arc(m_arc(i))),
                        count: n,
                    },
                }
            }
        }
    }

    /// Elementwise binary operation on two vectors of equal length.
    pub fn zip_map_internal<F>(&self, other: &Vector, f: F) -> PyResult<Vector>
    where
        F: Fn(f64, f64) -> f64 + Sync + Send + 'static,
    {
        let n = self.len_internal();
        if n != other.len_internal() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Vectors must have the same length: {} vs {}",
                n,
                other.len_internal()
            )));
        }
        if n > SAFE_ALLOC_LIMIT {
            let v1 = self.clone();
            let v2 = other.clone();
            let f_arc = Arc::new(f);
            return Ok(Vector {
                storage: VectorStorage::Projected {
                    mapping: Arc::new(move |i| f_arc(v1.get_internal(i), v2.get_internal(i))),
                    count: n,
                },
            });
        }
        let data = self.with_slice(|s1| {
            other.with_slice(|s2| {
                let mut out: Vec<f64> = Vec::with_capacity(n);
                unsafe { out.set_len(n); }
                if n >= ELEM_PAR_THRESHOLD {
                    let chunk_size = (n / (rayon::current_num_threads() * 4)).max(4096);
                    out.par_chunks_mut(chunk_size)
                        .zip(s1.par_chunks(chunk_size))
                        .zip(s2.par_chunks(chunk_size))
                        .for_each(|((dst, c1), c2)| {
                            let len = dst.len();
                            let p_d = dst.as_mut_ptr();
                            let p_a = c1.as_ptr();
                            let p_b = c2.as_ptr();
                            let mut i = 0;
                            while i + 8 <= len {
                                unsafe {
                                    *p_d.add(i) = f(*p_a.add(i), *p_b.add(i));
                                    *p_d.add(i + 1) = f(*p_a.add(i + 1), *p_b.add(i + 1));
                                    *p_d.add(i + 2) = f(*p_a.add(i + 2), *p_b.add(i + 2));
                                    *p_d.add(i + 3) = f(*p_a.add(i + 3), *p_b.add(i + 3));
                                    *p_d.add(i + 4) = f(*p_a.add(i + 4), *p_b.add(i + 4));
                                    *p_d.add(i + 5) = f(*p_a.add(i + 5), *p_b.add(i + 5));
                                    *p_d.add(i + 6) = f(*p_a.add(i + 6), *p_b.add(i + 6));
                                    *p_d.add(i + 7) = f(*p_a.add(i + 7), *p_b.add(i + 7));
                                }
                                i += 8;
                            }
                            while i < len {
                                unsafe {
                                    *p_d.add(i) = f(*p_a.add(i), *p_b.add(i));
                                }
                                i += 1;
                            }
                        });
                } else {
                    let p_d = out.as_mut_ptr();
                    let p_a = s1.as_ptr();
                    let p_b = s2.as_ptr();
                    let mut i = 0;
                    while i + 8 <= n {
                        unsafe {
                            *p_d.add(i) = f(*p_a.add(i), *p_b.add(i));
                            *p_d.add(i + 1) = f(*p_a.add(i + 1), *p_b.add(i + 1));
                            *p_d.add(i + 2) = f(*p_a.add(i + 2), *p_b.add(i + 2));
                            *p_d.add(i + 3) = f(*p_a.add(i + 3), *p_b.add(i + 3));
                            *p_d.add(i + 4) = f(*p_a.add(i + 4), *p_b.add(i + 4));
                            *p_d.add(i + 5) = f(*p_a.add(i + 5), *p_b.add(i + 5));
                            *p_d.add(i + 6) = f(*p_a.add(i + 6), *p_b.add(i + 6));
                            *p_d.add(i + 7) = f(*p_a.add(i + 7), *p_b.add(i + 7));
                        }
                        i += 8;
                    }
                    while i < n {
                        unsafe {
                            *p_d.add(i) = f(*p_a.add(i), *p_b.add(i));
                        }
                        i += 1;
                    }
                }
                out
            })
        });
        Ok(Vector::new(data))
    }

    /// Ensure the vector is in mutable storage (Inline or unique Heap buffer).
    /// If storage is VirtualRange or Projected, materializes it into Heap.
    /// If storage is Heap with Arc refcount > 1, make_mut clones it once (COW).
    pub fn ensure_mut_slice<R, F: FnOnce(&mut [f64]) -> R>(&mut self, f: F) -> R {
        match &mut self.storage {
            VectorStorage::Inline(arr, n) => f(&mut arr[..*n]),
            VectorStorage::Heap(arc) => {
                let vec_mut = Arc::make_mut(arc);
                f(vec_mut.as_mut_slice())
            }
            VectorStorage::VirtualRange { start, step, count } => {
                let n = *count;
                let s = *start;
                let st = *step;
                let data: Vec<f64> = (0..n).map(|i| s + i as f64 * st).collect();
                let mut arc = Arc::new(data);
                let res = {
                    let vec_mut = Arc::make_mut(&mut arc);
                    f(vec_mut.as_mut_slice())
                };
                self.storage = VectorStorage::Heap(arc);
                res
            }
            VectorStorage::Projected { mapping, count } => {
                let n = *count;
                let data: Vec<f64> = (0..n).map(|i| mapping(i)).collect();
                let mut arc = Arc::new(data);
                let res = {
                    let vec_mut = Arc::make_mut(&mut arc);
                    f(vec_mut.as_mut_slice())
                };
                self.storage = VectorStorage::Heap(arc);
                res
            }
        }
    }

    pub fn add_assign_scalar(&mut self, val: f64) {
        let n = self.len_internal();
        self.ensure_mut_slice(|s| {
            if n >= ELEM_PAR_THRESHOLD {
                let chunk_size = (n / (rayon::current_num_threads() * 4)).max(4096);
                s.par_chunks_mut(chunk_size).for_each(|chunk| {
                    let len = chunk.len();
                    let p = chunk.as_mut_ptr();
                    let mut i = 0;
                    while i + 8 <= len {
                        unsafe {
                            *p.add(i) += val;
                            *p.add(i + 1) += val;
                            *p.add(i + 2) += val;
                            *p.add(i + 3) += val;
                            *p.add(i + 4) += val;
                            *p.add(i + 5) += val;
                            *p.add(i + 6) += val;
                            *p.add(i + 7) += val;
                        }
                        i += 8;
                    }
                    while i < len {
                        unsafe {
                            *p.add(i) += val;
                        }
                        i += 1;
                    }
                });
            } else {
                let mut i = 0;
                let p = s.as_mut_ptr();
                while i + 8 <= n {
                    unsafe {
                        *p.add(i) += val;
                        *p.add(i + 1) += val;
                        *p.add(i + 2) += val;
                        *p.add(i + 3) += val;
                        *p.add(i + 4) += val;
                        *p.add(i + 5) += val;
                        *p.add(i + 6) += val;
                        *p.add(i + 7) += val;
                    }
                    i += 8;
                }
                while i < n {
                    unsafe {
                        *p.add(i) += val;
                    }
                    i += 1;
                }
            }
        });
    }

    pub fn sub_assign_scalar(&mut self, val: f64) {
        self.add_assign_scalar(-val);
    }

    pub fn mul_assign_scalar(&mut self, val: f64) {
        let n = self.len_internal();
        self.ensure_mut_slice(|s| {
            if n >= ELEM_PAR_THRESHOLD {
                let chunk_size = (n / (rayon::current_num_threads() * 4)).max(4096);
                s.par_chunks_mut(chunk_size).for_each(|chunk| {
                    let len = chunk.len();
                    let p = chunk.as_mut_ptr();
                    let mut i = 0;
                    while i + 8 <= len {
                        unsafe {
                            *p.add(i) *= val;
                            *p.add(i + 1) *= val;
                            *p.add(i + 2) *= val;
                            *p.add(i + 3) *= val;
                            *p.add(i + 4) *= val;
                            *p.add(i + 5) *= val;
                            *p.add(i + 6) *= val;
                            *p.add(i + 7) *= val;
                        }
                        i += 8;
                    }
                    while i < len {
                        unsafe {
                            *p.add(i) *= val;
                        }
                        i += 1;
                    }
                });
            } else {
                let mut i = 0;
                let p = s.as_mut_ptr();
                while i + 8 <= n {
                    unsafe {
                        *p.add(i) *= val;
                        *p.add(i + 1) *= val;
                        *p.add(i + 2) *= val;
                        *p.add(i + 3) *= val;
                        *p.add(i + 4) *= val;
                        *p.add(i + 5) *= val;
                        *p.add(i + 6) *= val;
                        *p.add(i + 7) *= val;
                    }
                    i += 8;
                }
                while i < n {
                    unsafe {
                        *p.add(i) *= val;
                    }
                    i += 1;
                }
            }
        });
    }

    pub fn div_assign_scalar(&mut self, val: f64) {
        self.mul_assign_scalar(1.0 / val);
    }

    pub fn add_assign_vec(&mut self, other: &Vector) -> PyResult<()> {
        let n = self.len_internal();
        if n != other.len_internal() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Vectors must have the same length: {} vs {}",
                n,
                other.len_internal()
            )));
        }
        other.with_slice(|s2| {
            self.ensure_mut_slice(|s1| {
                if n >= ELEM_PAR_THRESHOLD {
                    let chunk_size = (n / (rayon::current_num_threads() * 4)).max(4096);
                    s1.par_chunks_mut(chunk_size)
                        .zip(s2.par_chunks(chunk_size))
                        .for_each(|(c1, c2)| {
                            let len = c1.len();
                            let p1 = c1.as_mut_ptr();
                            let p2 = c2.as_ptr();
                            let mut i = 0;
                            while i + 8 <= len {
                                unsafe {
                                    *p1.add(i) += *p2.add(i);
                                    *p1.add(i + 1) += *p2.add(i + 1);
                                    *p1.add(i + 2) += *p2.add(i + 2);
                                    *p1.add(i + 3) += *p2.add(i + 3);
                                    *p1.add(i + 4) += *p2.add(i + 4);
                                    *p1.add(i + 5) += *p2.add(i + 5);
                                    *p1.add(i + 6) += *p2.add(i + 6);
                                    *p1.add(i + 7) += *p2.add(i + 7);
                                }
                                i += 8;
                            }
                            while i < len {
                                unsafe {
                                    *p1.add(i) += *p2.add(i);
                                }
                                i += 1;
                            }
                        });
                } else {
                    let mut i = 0;
                    let p1 = s1.as_mut_ptr();
                    let p2 = s2.as_ptr();
                    while i + 8 <= n {
                        unsafe {
                            *p1.add(i) += *p2.add(i);
                            *p1.add(i + 1) += *p2.add(i + 1);
                            *p1.add(i + 2) += *p2.add(i + 2);
                            *p1.add(i + 3) += *p2.add(i + 3);
                            *p1.add(i + 4) += *p2.add(i + 4);
                            *p1.add(i + 5) += *p2.add(i + 5);
                            *p1.add(i + 6) += *p2.add(i + 6);
                            *p1.add(i + 7) += *p2.add(i + 7);
                        }
                        i += 8;
                    }
                    while i < n {
                        unsafe {
                            *p1.add(i) += *p2.add(i);
                        }
                        i += 1;
                    }
                }
            })
        });
        Ok(())
    }

    pub fn sub_assign_vec(&mut self, other: &Vector) -> PyResult<()> {
        let n = self.len_internal();
        if n != other.len_internal() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Vectors must have the same length: {} vs {}",
                n,
                other.len_internal()
            )));
        }
        other.with_slice(|s2| {
            self.ensure_mut_slice(|s1| {
                if n >= ELEM_PAR_THRESHOLD {
                    let chunk_size = (n / (rayon::current_num_threads() * 4)).max(4096);
                    s1.par_chunks_mut(chunk_size)
                        .zip(s2.par_chunks(chunk_size))
                        .for_each(|(c1, c2)| {
                            let len = c1.len();
                            let p1 = c1.as_mut_ptr();
                            let p2 = c2.as_ptr();
                            let mut i = 0;
                            while i + 8 <= len {
                                unsafe {
                                    *p1.add(i) -= *p2.add(i);
                                    *p1.add(i + 1) -= *p2.add(i + 1);
                                    *p1.add(i + 2) -= *p2.add(i + 2);
                                    *p1.add(i + 3) -= *p2.add(i + 3);
                                    *p1.add(i + 4) -= *p2.add(i + 4);
                                    *p1.add(i + 5) -= *p2.add(i + 5);
                                    *p1.add(i + 6) -= *p2.add(i + 6);
                                    *p1.add(i + 7) -= *p2.add(i + 7);
                                }
                                i += 8;
                            }
                            while i < len {
                                unsafe {
                                    *p1.add(i) -= *p2.add(i);
                                }
                                i += 1;
                            }
                        });
                } else {
                    let mut i = 0;
                    let p1 = s1.as_mut_ptr();
                    let p2 = s2.as_ptr();
                    while i + 8 <= n {
                        unsafe {
                            *p1.add(i) -= *p2.add(i);
                            *p1.add(i + 1) -= *p2.add(i + 1);
                            *p1.add(i + 2) -= *p2.add(i + 2);
                            *p1.add(i + 3) -= *p2.add(i + 3);
                            *p1.add(i + 4) -= *p2.add(i + 4);
                            *p1.add(i + 5) -= *p2.add(i + 5);
                            *p1.add(i + 6) -= *p2.add(i + 6);
                            *p1.add(i + 7) -= *p2.add(i + 7);
                        }
                        i += 8;
                    }
                    while i < n {
                        unsafe {
                            *p1.add(i) -= *p2.add(i);
                        }
                        i += 1;
                    }
                }
            })
        });
        Ok(())
    }

    pub fn mul_assign_vec(&mut self, other: &Vector) -> PyResult<()> {
        let n = self.len_internal();
        if n != other.len_internal() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Vectors must have the same length: {} vs {}",
                n,
                other.len_internal()
            )));
        }
        other.with_slice(|s2| {
            self.ensure_mut_slice(|s1| {
                if n >= ELEM_PAR_THRESHOLD {
                    let chunk_size = (n / (rayon::current_num_threads() * 4)).max(4096);
                    s1.par_chunks_mut(chunk_size)
                        .zip(s2.par_chunks(chunk_size))
                        .for_each(|(c1, c2)| {
                            let len = c1.len();
                            let p1 = c1.as_mut_ptr();
                            let p2 = c2.as_ptr();
                            let mut i = 0;
                            while i + 8 <= len {
                                unsafe {
                                    *p1.add(i) *= *p2.add(i);
                                    *p1.add(i + 1) *= *p2.add(i + 1);
                                    *p1.add(i + 2) *= *p2.add(i + 2);
                                    *p1.add(i + 3) *= *p2.add(i + 3);
                                    *p1.add(i + 4) *= *p2.add(i + 4);
                                    *p1.add(i + 5) *= *p2.add(i + 5);
                                    *p1.add(i + 6) *= *p2.add(i + 6);
                                    *p1.add(i + 7) *= *p2.add(i + 7);
                                }
                                i += 8;
                            }
                            while i < len {
                                unsafe {
                                    *p1.add(i) *= *p2.add(i);
                                }
                                i += 1;
                            }
                        });
                } else {
                    let mut i = 0;
                    let p1 = s1.as_mut_ptr();
                    let p2 = s2.as_ptr();
                    while i + 8 <= n {
                        unsafe {
                            *p1.add(i) *= *p2.add(i);
                            *p1.add(i + 1) *= *p2.add(i + 1);
                            *p1.add(i + 2) *= *p2.add(i + 2);
                            *p1.add(i + 3) *= *p2.add(i + 3);
                            *p1.add(i + 4) *= *p2.add(i + 4);
                            *p1.add(i + 5) *= *p2.add(i + 5);
                            *p1.add(i + 6) *= *p2.add(i + 6);
                            *p1.add(i + 7) *= *p2.add(i + 7);
                        }
                        i += 8;
                    }
                    while i < n {
                        unsafe {
                            *p1.add(i) *= *p2.add(i);
                        }
                        i += 1;
                    }
                }
            })
        });
        Ok(())
    }

    pub fn div_assign_vec(&mut self, other: &Vector) -> PyResult<()> {
        let n = self.len_internal();
        if n != other.len_internal() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Vectors must have the same length: {} vs {}",
                n,
                other.len_internal()
            )));
        }
        other.with_slice(|s2| {
            self.ensure_mut_slice(|s1| {
                if n >= ELEM_PAR_THRESHOLD {
                    let chunk_size = (n / (rayon::current_num_threads() * 4)).max(4096);
                    s1.par_chunks_mut(chunk_size)
                        .zip(s2.par_chunks(chunk_size))
                        .for_each(|(c1, c2)| {
                            let len = c1.len();
                            let p1 = c1.as_mut_ptr();
                            let p2 = c2.as_ptr();
                            let mut i = 0;
                            while i + 8 <= len {
                                unsafe {
                                    *p1.add(i) /= *p2.add(i);
                                    *p1.add(i + 1) /= *p2.add(i + 1);
                                    *p1.add(i + 2) /= *p2.add(i + 2);
                                    *p1.add(i + 3) /= *p2.add(i + 3);
                                    *p1.add(i + 4) /= *p2.add(i + 4);
                                    *p1.add(i + 5) /= *p2.add(i + 5);
                                    *p1.add(i + 6) /= *p2.add(i + 6);
                                    *p1.add(i + 7) /= *p2.add(i + 7);
                                }
                                i += 8;
                            }
                            while i < len {
                                unsafe {
                                    *p1.add(i) /= *p2.add(i);
                                }
                                i += 1;
                            }
                        });
                } else {
                    let mut i = 0;
                    let p1 = s1.as_mut_ptr();
                    let p2 = s2.as_ptr();
                    while i + 8 <= n {
                        unsafe {
                            *p1.add(i) /= *p2.add(i);
                            *p1.add(i + 1) /= *p2.add(i + 1);
                            *p1.add(i + 2) /= *p2.add(i + 2);
                            *p1.add(i + 3) /= *p2.add(i + 3);
                            *p1.add(i + 4) /= *p2.add(i + 4);
                            *p1.add(i + 5) /= *p2.add(i + 5);
                            *p1.add(i + 6) /= *p2.add(i + 6);
                            *p1.add(i + 7) /= *p2.add(i + 7);
                        }
                        i += 8;
                    }
                    while i < n {
                        unsafe {
                            *p1.add(i) /= *p2.add(i);
                        }
                        i += 1;
                    }
                }
            })
        });
        Ok(())
    }

    pub fn map_inplace<F>(&mut self, f: F)
    where
        F: Fn(f64) -> f64 + Sync + Send,
    {
        let n = self.len_internal();
        self.ensure_mut_slice(|s| {
            if n >= PAR_THRESHOLD {
                s.par_iter_mut().for_each(|x| *x = f(*x));
            } else {
                for x in s.iter_mut() {
                    *x = f(*x);
                }
            }
        });
    }

    pub fn sin_assign(&mut self) {
        self.ensure_mut_slice(|s| super::kernels::apply_kernel_inplace(s, super::kernels::fast_sin));
    }

    pub fn cos_assign(&mut self) {
        self.ensure_mut_slice(|s| super::kernels::apply_kernel_inplace(s, super::kernels::fast_cos));
    }

    pub fn exp_assign(&mut self) {
        self.ensure_mut_slice(|s| super::kernels::apply_kernel_inplace(s, super::kernels::fast_exp));
    }

    pub fn sqrt_assign(&mut self) {
        self.ensure_mut_slice(|s| super::kernels::apply_kernel_inplace(s, super::kernels::fast_sqrt));
    }

    pub fn abs_assign(&mut self) {
        self.map_inplace(|x| x.abs());
    }

    pub fn clamp_assign(&mut self, min: f64, max: f64) {
        self.map_inplace(|x| x.clamp(min, max));
    }

    // --- Reduction helpers (serial for small, parallel for large) ---

    pub fn reduce_serial<T, F, G>(&self, init: T, fold: F, _combine: G) -> T
    where
        T: Copy,
        F: Fn(T, f64) -> T,
        G: Fn(T, T) -> T,
    {
        self.with_slice(|s| s.iter().fold(init, |acc, &x| fold(acc, x)))
    }

    /// Kahan compensated sum for numerical accuracy on large vectors.
    /// Error is O(ε) rather than O(N·ε) for naive summation.
    ///
    /// Optimization: If the vector is a VirtualRange, uses the O(1) closed-form formula.
    pub fn kahan_sum(&self) -> f64 {
        match &self.storage {
            VectorStorage::VirtualRange { start, step, count } => {
                let n = *count as f64;
                if n == 0.0 {
                    return 0.0;
                }
                let last = start + (n - 1.0) * step;
                (n / 2.0) * (start + last)
            }
            VectorStorage::Projected { mapping, count } => {
                let n = *count;
                if n >= PAR_THRESHOLD {
                    (0..n)
                        .into_par_iter()
                        .fold(
                            || (0.0_f64, 0.0_f64), // (sum, comp)
                            |(mut sum, mut comp), i| {
                                let x = mapping(i);
                                let y = x - comp;
                                let t = sum + y;
                                comp = (t - sum) - y;
                                sum = t;
                                (sum, comp)
                            },
                        )
                        .reduce(
                            || (0.0, 0.0),
                            |(s1, c1), (s2, c2)| {
                                let mut sum = s1;
                                let mut comp = c1;
                                
                                // Add s2
                                let y = s2 - comp;
                                let t = sum + y;
                                comp = (t - sum) - y;
                                sum = t;
                                
                                // Add c2
                                let y = c2 - comp;
                                let t = sum + y;
                                comp = (t - sum) - y;
                                sum = t;
                                
                                (sum, comp)
                            },
                        )
                        .0
                } else {
                    let mut sum = 0.0_f64;
                    let mut comp = 0.0_f64;
                    for i in 0..n {
                        let x = mapping(i);
                        let y = x - comp;
                        let t = sum + y;
                        comp = (t - sum) - y;
                        sum = t;
                    }
                    sum
                }
            }
            _ => {
                self.with_slice(|s| {
                    let n = s.len();
                    // Inner: naive unrolled adds (auto-vectorizes). Compensation
                    // happens only over the (few) chunk sums, so precision stays
                    // ~Kahan-level while the hot loop stays SIMD-friendly.
                    if n >= PAR_THRESHOLD {
                        let chunk =
                            (n + rayon::current_num_threads() - 1) / rayon::current_num_threads();
                        let chunk_sums: Vec<f64> = s
                            .par_chunks(chunk.max(1))
                            .map(|c| {
                                let cn = c.len();
                                let mut sum = 0.0_f64;
                                let mut i = 0;
                                let p = c.as_ptr();
                                while i + 4 <= cn {
                                    unsafe {
                                        sum += p.add(i).read() + p.add(i + 1).read()
                                            + p.add(i + 2).read() + p.add(i + 3).read();
                                    }
                                    i += 4;
                                }
                                while i < cn {
                                    unsafe { sum += p.add(i).read(); }
                                    i += 1;
                                }
                                sum
                            })
                            .collect();
                        // Serial Kahan over chunk sums
                        let mut sum = 0.0_f64;
                        let mut comp = 0.0_f64;
                        for x in chunk_sums {
                            let y = x - comp;
                            let t = sum + y;
                            comp = (t - sum) - y;
                            sum = t;
                        }
                        sum
                    } else {
                        let mut sum = 0.0_f64;
                        let mut i = 0;
                        let p = s.as_ptr();
                        while i + 4 <= n {
                            unsafe {
                                sum += p.add(i).read() + p.add(i + 1).read()
                                    + p.add(i + 2).read() + p.add(i + 3).read();
                            }
                            i += 4;
                        }
                        while i < n {
                            unsafe { sum += p.add(i).read(); }
                            i += 1;
                        }
                        sum
                    }
                })
            }
        }
    }

    /// Welford single-pass mean and M2 (for variance).
    /// Returns (mean, M2, count).
    pub fn welford(&self) -> (f64, f64, usize) {
        match &self.storage {
            VectorStorage::Projected { mapping, count } => {
                let n = *count;
                if n >= PAR_THRESHOLD {
                    let (mean, m2, count) = (0..n)
                        .into_par_iter()
                        .fold(
                            || (0.0, 0.0, 0usize),
                            |(mut mean, mut m2, mut c), i| {
                                c += 1;
                                let x = mapping(i);
                                let delta = x - mean;
                                mean += delta / c as f64;
                                m2 += delta * (x - mean);
                                (mean, m2, c)
                            },
                        )
                        .reduce(
                            || (0.0, 0.0, 0),
                            |(m1, s1, n1), (m2, s2, n2)| {
                                if n1 == 0 { return (m2, s2, n2); }
                                if n2 == 0 { return (m1, s1, n1); }
                                let n = (n1 + n2) as f64;
                                let delta = m2 - m1;
                                let m = (n1 as f64 * m1 + n2 as f64 * m2) / n;
                                let s = s1 + s2 + delta * delta * (n1 as f64 * n2 as f64) / n;
                                (m, s, n1 + n2)
                            },
                        );
                    (mean, m2, count)
                } else {
                    let mut mean = 0.0_f64;
                    let mut m2 = 0.0_f64;
                    let mut count = 0_usize;
                    for i in 0..n {
                        count += 1;
                        let x = mapping(i);
                        let delta = x - mean;
                        mean += delta / count as f64;
                        m2 += delta * (x - mean);
                    }
                    (mean, m2, count)
                }
            }
            _ => self.with_slice(|s| {
                let mut mean = 0.0_f64;
                let mut m2 = 0.0_f64;
                let mut count = 0_usize;
                for &x in s {
                    count += 1;
                    let delta = x - mean;
                    mean += delta / count as f64;
                    m2 += delta * (x - mean);
                }
                (mean, m2, count)
            }),
        }
    }
    pub fn moments(&self) -> (f64, f64, usize) {
        let (m, m2, n) = self.welford();
        if n < 2 {
            return (m, 0.0, n);
        }
        (m, (m2 / (n as f64 - 1.0)).sqrt(), n)
    }

    /// Two-pass companion for variance: sum of squared deviations from `mean`.
    /// Parallel above PAR_THRESHOLD; unrolled inner loops (auto-vectorizes).
    fn sum_sq_dev(&self, mean: f64) -> f64 {
        match &self.storage {
            VectorStorage::Projected { mapping, count } => {
                let n = *count;
                if n >= PAR_THRESHOLD {
                    (0..n)
                        .into_par_iter()
                        .map(|i| { let d = mapping(i) - mean; d * d })
                        .sum()
                } else {
                    (0..n).map(|i| { let d = mapping(i) - mean; d * d }).sum()
                }
            }
            _ => self.with_slice(|s| {
                let n = s.len();
                if n >= PAR_THRESHOLD {
                    let chunk =
                        (n + rayon::current_num_threads() - 1) / rayon::current_num_threads();
                    s.par_chunks(chunk.max(1))
                        .map(|c| {
                            let cn = c.len();
                            let mut sum = 0.0_f64;
                            let mut i = 0;
                            let p = c.as_ptr();
                            while i + 4 <= cn {
                                unsafe {
                                    let d0 = p.add(i).read() - mean;
                                    let d1 = p.add(i + 1).read() - mean;
                                    let d2 = p.add(i + 2).read() - mean;
                                    let d3 = p.add(i + 3).read() - mean;
                                    sum += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                                }
                                i += 4;
                            }
                            while i < cn {
                                unsafe {
                                    let d0 = p.add(i).read() - mean;
                                    sum += d0 * d0;
                                }
                                i += 1;
                            }
                            sum
                        })
                        .sum()
                } else {
                    let mut sum = 0.0_f64;
                    let mut i = 0;
                    let p = s.as_ptr();
                    while i + 4 <= n {
                        unsafe {
                            let d0 = p.add(i).read() - mean;
                            let d1 = p.add(i + 1).read() - mean;
                            let d2 = p.add(i + 2).read() - mean;
                            let d3 = p.add(i + 3).read() - mean;
                            sum += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                        }
                        i += 4;
                    }
                    while i < n {
                        unsafe {
                            let d0 = p.add(i).read() - mean;
                            sum += d0 * d0;
                        }
                        i += 1;
                    }
                    sum
                }
            }),
        }
    }

    // -----------------------------------------------------------------------
    // Core reductions & stats — internal Rust API (no GIL required)
    //
    // These methods contain the actual computation.  The #[pymethods] block
    // exposes thin wrappers that release the GIL and delegate here.
    // Rust callers (stats, ops, inferential) call these directly.
    // -----------------------------------------------------------------------

    /// Calculate the sum using Kahan compensation for high precision.
    ///
    /// Single-pass execution, parallelized for large vectors.
    pub fn sum(&self) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        self.kahan_sum()
    }

    pub fn prod(&self) -> f64 {
        if self.is_empty() {
            return 1.0;
        }
        match &self.storage {
            VectorStorage::Projected { mapping, count } => {
                let n = *count;
                if n >= PAR_THRESHOLD {
                    (0..n).into_par_iter().map(|i| mapping(i)).product()
                } else {
                    (0..n).map(|i| mapping(i)).product()
                }
            }
            _ => self.with_slice(|s| {
                if s.len() >= PAR_THRESHOLD {
                    s.par_iter().cloned().reduce(|| 1.0, |a, b| a * b)
                } else {
                    s.iter().cloned().product()
                }
            }),
        }
    }

    pub fn min(&self) -> f64 {
        if self.is_empty() {
            return f64::NAN;
        }
        // NaN anywhere => result NaN.
        let nan_min = |a: f64, b: f64| if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) };
        match &self.storage {
            VectorStorage::Projected { mapping, count } => {
                let n = *count;
                if n >= PAR_THRESHOLD {
                    (0..n).into_par_iter().map(|i| mapping(i)).reduce(|| f64::INFINITY, nan_min)
                } else {
                    (0..n).map(|i| mapping(i)).fold(f64::INFINITY, nan_min)
                }
            }
            _ => self.with_slice(|s| {
                // 32_768 (array::PAR_THRESHOLD): below this rayon wake latency
                // dominates the ~1ns/elem kernel (measured 4-5x loss at 10k).
                if s.len() >= 32_768 {
                    let n = s.len();
                    let chunk =
                        (n + rayon::current_num_threads() - 1) / rayon::current_num_threads();
                    s.par_chunks(chunk.max(1))
                        .map(fast_min_slice)
                        .reduce(|| f64::INFINITY, nan_min)
                } else {
                    fast_min_slice(s)
                }
            }),
        }
    }

    pub fn max(&self) -> f64 {
        if self.is_empty() {
            return f64::NAN;
        }
        let nan_max = |a: f64, b: f64| if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) };
        match &self.storage {
            VectorStorage::Projected { mapping, count } => {
                let n = *count;
                if n >= PAR_THRESHOLD {
                    (0..n).into_par_iter().map(|i| mapping(i)).reduce(|| f64::NEG_INFINITY, nan_max)
                } else {
                    (0..n).map(|i| mapping(i)).fold(f64::NEG_INFINITY, nan_max)
                }
            }
            _ => self.with_slice(|s| {
                // 32_768 (array::PAR_THRESHOLD): below this rayon wake latency
                // dominates the ~1ns/elem kernel (measured 4-5x loss at 10k).
                if s.len() >= 32_768 {
                    let n = s.len();
                    let chunk =
                        (n + rayon::current_num_threads() - 1) / rayon::current_num_threads();
                    s.par_chunks(chunk.max(1))
                        .map(fast_max_slice)
                        .reduce(|| f64::NEG_INFINITY, nan_max)
                } else {
                    fast_max_slice(s)
                }
            }),
        }
    }

    pub fn argmin(&self) -> isize {
        if self.is_empty() {
            return -1;
        }
        // If any NaN is present, return the FIRST NaN's index.
        match &self.storage {
            VectorStorage::Projected { mapping, count } => {
                let n = *count;
                if n >= PAR_THRESHOLD {
                    (0..n)
                        .into_par_iter()
                        .map(|i| (i, mapping(i)))
                        .reduce(
                            || (usize::MAX, f64::INFINITY),
                            |(i1, v1), (i2, v2)| {
                                let n1 = v1.is_nan();
                                let n2 = v2.is_nan();
                                if n1 || n2 {
                                    if n1 && n2 {
                                        if i2 < i1 { (i2, v2) } else { (i1, v1) }
                                    } else if n1 { (i1, v1) } else { (i2, v2) }
                                } else if v2 < v1 { (i2, v2) } else { (i1, v1) }
                            },
                        )
                        .0 as isize
                } else {
                    let mut min_val = f64::INFINITY;
                    let mut min_idx = 0;
                    let mut first_nan: Option<usize> = None;
                    for i in 0..n {
                        let v = mapping(i);
                        if v.is_nan() {
                            if first_nan.is_none() {
                                first_nan = Some(i);
                            }
                        } else if v < min_val {
                            min_val = v;
                            min_idx = i;
                        }
                    }
                    match first_nan {
                        Some(i) => i as isize,
                        None => min_idx as isize,
                    }
                }
            }
            _ => self.with_slice(|s| {
                let n = s.len();
                // Single pass: track first NaN + best strict-improvement candidate.
                // Ties keep the lowest index (matches np.argmax first-occurrence).
                let scan = |c: &[f64], base: usize| -> (usize, f64, usize) {
                    let mut nan = usize::MAX;
                    let mut val = f64::INFINITY;
                    let mut idx = usize::MAX;
                    for (j, &v) in c.iter().enumerate() {
                        if v.is_nan() {
                            if nan == usize::MAX {
                                nan = base + j;
                            }
                        } else if idx == usize::MAX || v < val {
                            val = v;
                            idx = base + j;
                        }
                    }
                    (nan, val, idx)
                };
                let (nan, _, idx) = if n >= PAR_THRESHOLD {
                    let chunk =
                        (n + rayon::current_num_threads() - 1) / rayon::current_num_threads();
                    let cs = chunk.max(1);
                    s.par_chunks(cs)
                        .enumerate()
                        .map(|(ci, c)| scan(c, ci * cs))
                        .reduce(
                            || (usize::MAX, f64::INFINITY, usize::MAX),
                            |(n1, v1, i1), (n2, v2, i2)| {
                                if n1 != usize::MAX || n2 != usize::MAX {
                                    (n1.min(n2), f64::INFINITY, usize::MAX)
                                } else if v2 < v1 {
                                    (n2, v2, i2)
                                } else if v1 < v2 {
                                    (n1, v1, i1)
                                } else {
                                    (n1, v1, i1.min(i2))
                                }
                            },
                        )
                } else {
                    scan(s, 0)
                };
                if nan != usize::MAX {
                    nan as isize
                } else if idx == usize::MAX {
                    -1
                } else {
                    idx as isize
                }
            }),
        }
    }

    pub fn argmax(&self) -> isize {
        if self.is_empty() {
            return -1;
        }
        match &self.storage {
            VectorStorage::Projected { mapping, count } => {
                let n = *count;
                if n >= PAR_THRESHOLD {
                    (0..n)
                        .into_par_iter()
                        .map(|i| (i, mapping(i)))
                        .reduce(
                            || (usize::MAX, f64::NEG_INFINITY),
                            |(i1, v1), (i2, v2)| {
                                let n1 = v1.is_nan();
                                let n2 = v2.is_nan();
                                if n1 || n2 {
                                    if n1 && n2 {
                                        if i2 < i1 { (i2, v2) } else { (i1, v1) }
                                    } else if n1 { (i1, v1) } else { (i2, v2) }
                                } else if v2 > v1 { (i2, v2) } else { (i1, v1) }
                            },
                        )
                        .0 as isize
                } else {
                    let mut max_val = f64::NEG_INFINITY;
                    let mut max_idx = 0;
                    let mut first_nan: Option<usize> = None;
                    for i in 0..n {
                        let v = mapping(i);
                        if v.is_nan() {
                            if first_nan.is_none() {
                                first_nan = Some(i);
                            }
                        } else if v > max_val {
                            max_val = v;
                            max_idx = i;
                        }
                    }
                    match first_nan {
                        Some(i) => i as isize,
                        None => max_idx as isize,
                    }
                }
            }
            _ => self.with_slice(|s| {
                let n = s.len();
                let scan = |c: &[f64], base: usize| -> (usize, f64, usize) {
                    let mut nan = usize::MAX;
                    let mut val = f64::NEG_INFINITY;
                    let mut idx = usize::MAX;
                    for (j, &v) in c.iter().enumerate() {
                        if v.is_nan() {
                            if nan == usize::MAX {
                                nan = base + j;
                            }
                        } else if idx == usize::MAX || v > val {
                            val = v;
                            idx = base + j;
                        }
                    }
                    (nan, val, idx)
                };
                let (nan, _, idx) = if n >= PAR_THRESHOLD {
                    let chunk =
                        (n + rayon::current_num_threads() - 1) / rayon::current_num_threads();
                    let cs = chunk.max(1);
                    s.par_chunks(cs)
                        .enumerate()
                        .map(|(ci, c)| scan(c, ci * cs))
                        .reduce(
                            || (usize::MAX, f64::NEG_INFINITY, usize::MAX),
                            |(n1, v1, i1), (n2, v2, i2)| {
                                if n1 != usize::MAX || n2 != usize::MAX {
                                    (n1.min(n2), f64::NEG_INFINITY, usize::MAX)
                                } else if v2 > v1 {
                                    (n2, v2, i2)
                                } else if v1 > v2 {
                                    (n1, v1, i1)
                                } else {
                                    (n1, v1, i1.min(i2))
                                }
                            },
                        )
                } else {
                    scan(s, 0)
                };
                if nan != usize::MAX {
                    nan as isize
                } else if idx == usize::MAX {
                    -1
                } else {
                    idx as isize
                }
            }),
        }
    }

    pub fn variance(&self) -> f64 {
        let n = self.len_internal();
        if n < 2 {
            return f64::NAN;
        }
        let mean = self.sum() / n as f64;
        self.sum_sq_dev(mean) / (n - 1) as f64
    }

    pub fn pop_variance(&self) -> f64 {
        let n = self.len_internal();
        if n == 0 {
            return f64::NAN;
        }
        let mean = self.sum() / n as f64;
        self.sum_sq_dev(mean) / n as f64
    }

    pub fn std_dev(&self) -> f64 {
        self.variance().sqrt()
    }
    pub fn pop_std_dev(&self) -> f64 {
        self.pop_variance().sqrt()
    }

    pub fn median(&self) -> f64 {
        let n = self.len_internal();
        if n == 0 {
            return f64::NAN;
        }
        let mut s = self.with_slice(|sl| sl.to_vec());
        let cmp = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
        // NaN input: fall back to the historical sort path (behavior-preserving).
        let has_nan = if n >= PAR_THRESHOLD {
            let chunk =
                (n + rayon::current_num_threads() - 1) / rayon::current_num_threads();
            s.par_chunks(chunk.max(1))
                .any(|c| c.iter().any(|x| x.is_nan()))
        } else {
            s.iter().any(|x| x.is_nan())
        };
        if has_nan {
            s.sort_unstable_by(cmp);
            if n % 2 == 1 {
                s[n / 2]
            } else {
                (s[n / 2 - 1] + s[n / 2]) / 2.0
            }
        } else if n % 2 == 1 {
            let (_, mid, _) = s.select_nth_unstable_by(n / 2, cmp);
            *mid
        } else {
            s.select_nth_unstable_by(n / 2, cmp);
            s[..n / 2].select_nth_unstable_by(n / 2 - 1, cmp);
            (s[n / 2 - 1] + s[n / 2]) / 2.0
        }
    }

    pub fn percentile_internal(&self, q: f64) -> PyResult<f64> {
        if q < 0.0 || q > 100.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "q must be in [0, 100]",
            ));
        }
        let n = self.len_internal();
        if n == 0 {
            return Ok(f64::NAN);
        }
        let mut s = self.with_slice(|sl| sl.to_vec());
        s.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let pos = (q / 100.0) * (n - 1) as f64;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - lo as f64;
        Ok(s[lo] + frac * (s[hi] - s[lo]))
    }

    /// Calculate the arithmetic mean.
    ///
    /// Returns `NaN` for empty vectors.
    pub fn mean(&self) -> f64 {
        let n = self.len_internal();
        if n == 0 {
            return f64::NAN;
        }
        self.sum() / n as f64
    }

    /// Calculate the Euclidean (L2) norm: sqrt(sum(x²)).
    ///
    /// Optimized with manual loop unrolling and parallelization.
    pub fn norm(&self) -> f64 {
        match &self.storage {
            VectorStorage::Projected { mapping, count } => {
                let n = *count;
                if n == 0 { return 0.0; }
                let sum: f64 = if n >= PAR_THRESHOLD {
                    (0..n).into_par_iter().map(|i| { let x = mapping(i); x * x }).sum()
                } else {
                    (0..n).map(|i| { let x = mapping(i); x * x }).sum()
                };
                sum.sqrt()
            }
            _ => self.with_slice(|s| {
                let n = s.len();
                if n == 0 {
                    return 0.0;
                }
                let sqsum = |c: &[f64]| -> f64 {
                    let cn = c.len();
                    let mut sum = 0.0_f64;
                    let mut i = 0;
                    let p = c.as_ptr();
                    while i + 8 <= cn {
                        unsafe {
                            sum += p.add(i).read() * p.add(i).read()
                                + p.add(i + 1).read() * p.add(i + 1).read()
                                + p.add(i + 2).read() * p.add(i + 2).read()
                                + p.add(i + 3).read() * p.add(i + 3).read()
                                + p.add(i + 4).read() * p.add(i + 4).read()
                                + p.add(i + 5).read() * p.add(i + 5).read()
                                + p.add(i + 6).read() * p.add(i + 6).read()
                                + p.add(i + 7).read() * p.add(i + 7).read();
                        }
                        i += 8;
                    }
                    while i < cn {
                        unsafe {
                            sum += p.add(i).read() * p.add(i).read();
                        }
                        i += 1;
                    }
                    sum
                };
                let sum = if n >= PAR_THRESHOLD {
                    let chunk =
                        (n + rayon::current_num_threads() - 1) / rayon::current_num_threads();
                    s.par_chunks(chunk.max(1)).map(sqsum).sum::<f64>()
                } else {
                    sqsum(s)
                };
                sum.sqrt()
            }),
        }
    }

    pub fn norm_l1(&self) -> f64 {
        match &self.storage {
            VectorStorage::Projected { mapping, count } => {
                let n = *count;
                if n >= PAR_THRESHOLD {
                    (0..n).into_par_iter().map(|i| mapping(i).abs()).sum()
                } else {
                    (0..n).map(|i| mapping(i).abs()).sum()
                }
            }
            _ => self.with_slice(|s| {
                let n = s.len();
                let l1sum = |c: &[f64]| -> f64 {
                    let cn = c.len();
                    let mut sum = 0.0_f64;
                    let mut i = 0;
                    let p = c.as_ptr();
                    while i + 8 <= cn {
                        unsafe {
                            sum += p.add(i).read().abs()
                                + p.add(i + 1).read().abs()
                                + p.add(i + 2).read().abs()
                                + p.add(i + 3).read().abs()
                                + p.add(i + 4).read().abs()
                                + p.add(i + 5).read().abs()
                                + p.add(i + 6).read().abs()
                                + p.add(i + 7).read().abs();
                        }
                        i += 8;
                    }
                    while i < cn {
                        unsafe {
                            sum += p.add(i).read().abs();
                        }
                        i += 1;
                    }
                    sum
                };
                if n >= PAR_THRESHOLD {
                    let chunk =
                        (n + rayon::current_num_threads() - 1) / rayon::current_num_threads();
                    s.par_chunks(chunk.max(1)).map(l1sum).sum()
                } else {
                    l1sum(s)
                }
            }),
        }
    }

    pub fn norm_inf(&self) -> f64 {
        // max|x|: NaN anywhere => NaN (matches np.max(np.abs(x))).
        let nan_max = |a: f64, b: f64| if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) };
        match &self.storage {
            VectorStorage::Projected { mapping, count } => {
                let n = *count;
                if n >= PAR_THRESHOLD {
                    (0..n).into_par_iter().map(|i| mapping(i).abs()).reduce(|| 0.0, nan_max)
                } else {
                    (0..n).map(|i| mapping(i).abs()).fold(0.0, nan_max)
                }
            }
            _ => self.with_slice(|s| s.iter().map(|x| x.abs()).fold(0.0_f64, nan_max)),
        }
    }

    pub fn norm_lp(&self, p: f64) -> f64 {
        match &self.storage {
            VectorStorage::Projected { mapping, count } => {
                let n = *count;
                let sum: f64 = if n >= PAR_THRESHOLD {
                    (0..n).into_par_iter().map(|i| mapping(i).abs().powf(p)).sum()
                } else {
                    (0..n).map(|i| mapping(i).abs().powf(p)).sum()
                };
                sum.powf(1.0 / p)
            }
            _ => self.with_slice(|s| {
                let sum: f64 = s.iter().map(|x| x.abs().powf(p)).sum();
                sum.powf(1.0 / p)
            }),
        }
    }

    pub fn dot(&self, other: &Vector) -> PyResult<f64> {
        let n = self.len_internal();
        if n != other.len_internal() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "dot: Vectors must have the same length: {} vs {}",
                n,
                other.len_internal()
            )));
        }
        Ok(self.with_slice(|s1| {
            other.with_slice(|s2| {
                let n = s1.len();
                let inner = |a: &[f64], b: &[f64]| -> f64 {
                    let cn = a.len();
                    let mut s0 = 0.0_f64;
                    let mut s1 = 0.0_f64;
                    let mut s2 = 0.0_f64;
                    let mut s3 = 0.0_f64;
                    let mut i = 0;
                    // 4 independent accumulator chains: no serial recurrence,
                    // so LLVM vectorizes the strip instead of hiding behind
                    // add latency. SAFETY: i+8 <= cn per iteration; tail
                    // checks i < cn; both slices share length cn.
                    let p1 = a.as_ptr();
                    let p2 = b.as_ptr();
                    while i + 8 <= cn {
                        unsafe {
                            s0 += p1.add(i).read() * p2.add(i).read();
                            s1 += p1.add(i + 1).read() * p2.add(i + 1).read();
                            s2 += p1.add(i + 2).read() * p2.add(i + 2).read();
                            s3 += p1.add(i + 3).read() * p2.add(i + 3).read();
                            s0 += p1.add(i + 4).read() * p2.add(i + 4).read();
                            s1 += p1.add(i + 5).read() * p2.add(i + 5).read();
                            s2 += p1.add(i + 6).read() * p2.add(i + 6).read();
                            s3 += p1.add(i + 7).read() * p2.add(i + 7).read();
                        }
                        i += 8;
                    }
                    while i < cn {
                        unsafe {
                            s0 += p1.add(i).read() * p2.add(i).read();
                        }
                        i += 1;
                    }
                    (s0 + s1) + (s2 + s3)
                };
                if n >= PAR_THRESHOLD {
                    let chunk =
                        (n + rayon::current_num_threads() - 1) / rayon::current_num_threads();
                    let cs = chunk.max(1);
                    s1.par_chunks(cs)
                        .zip(s2.par_chunks(cs))
                        .map(|(a, b)| inner(a, b))
                        .sum()
                } else {
                    inner(s1, s2)
                }
            })
        }))
    }

    pub fn sort_asc(&self) -> Vector {
        let n = self.len_internal();
        let mut v = self.with_slice(|s| s.to_vec());
        if n >= PAR_THRESHOLD {
            v.par_sort_unstable_by_key(|&x| f64_to_sortable_u64(x));
        } else {
            v.sort_unstable_by_key(|&x| f64_to_sortable_u64(x));
        }
        Vector::new(v)
    }

    pub fn sort_desc_internal(&self) -> Vector {
        let n = self.len_internal();
        let mut v = self.with_slice(|s| s.to_vec());
        if n >= PAR_THRESHOLD {
            v.par_sort_unstable_by(|&a, &b| f64_to_sortable_u64(b).cmp(&f64_to_sortable_u64(a)));
        } else {
            v.sort_unstable_by(|&a, &b| f64_to_sortable_u64(b).cmp(&f64_to_sortable_u64(a)));
        }
        Vector::new(v)
    }

    pub fn argsort(&self) -> Vec<usize> {
        let n = self.len_internal();
        let mut idx: Vec<usize> = (0..n).collect();
        self.with_slice(|s| {
            if n >= PAR_THRESHOLD {
                idx.par_sort_unstable_by_key(|&i| f64_to_sortable_u64(s[i]));
            } else {
                idx.sort_unstable_by_key(|&i| f64_to_sortable_u64(s[i]));
            }
        });
        idx
    }

    pub fn topk_internal(&self, k: usize, largest: bool) -> PyResult<(Vector, Vec<usize>)> {
        let n = self.len_internal();
        if k > n {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "k ({}) cannot be greater than vector length ({})",
                k, n
            )));
        }
        if k == 0 {
            return Ok((Vector::zeros_internal(0), vec![]));
        }
        let mut indices: Vec<usize> = (0..n).collect();
        self.with_slice(|s| {
            if largest {
                indices.select_nth_unstable_by(k - 1, |&a, &b| {
                    f64_to_sortable_u64(s[b]).cmp(&f64_to_sortable_u64(s[a]))
                });
                indices.truncate(k);
                indices.sort_unstable_by(|&a, &b| {
                    f64_to_sortable_u64(s[b]).cmp(&f64_to_sortable_u64(s[a]))
                });
            } else {
                indices.select_nth_unstable_by(k - 1, |&a, &b| {
                    f64_to_sortable_u64(s[a]).cmp(&f64_to_sortable_u64(s[b]))
                });
                indices.truncate(k);
                indices.sort_unstable_by(|&a, &b| {
                    f64_to_sortable_u64(s[a]).cmp(&f64_to_sortable_u64(s[b]))
                });
            }
        });
        let values = self.with_slice(|s| {
            let mut v = Vec::with_capacity(k);
            for &i in &indices {
                v.push(s[i]);
            }
            v
        });
        Ok((Vector::new(values), indices))
    }

    pub fn add_scalar(&self, s: f64) -> Vector {
        self.map_internal(move |x| x + s)
    }
    pub fn sub_scalar(&self, s: f64) -> Vector {
        self.map_internal(move |x| x - s)
    }
    pub fn mul_scalar(&self, s: f64) -> Vector {
        self.map_internal(move |x| x * s)
    }
    pub fn div_scalar(&self, s: f64) -> PyResult<Vector> {
        if s == 0.0 {
            return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
                "division by zero",
            ));
        }
        Ok(self.map_internal(move |x| x / s))
    }
}

// ---------------------------------------------------------------------------
// Python-exposed methods
// ---------------------------------------------------------------------------
#[pymethods]
impl Vector {
}


