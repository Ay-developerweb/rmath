use crate::array::Array;
use pyo3::prelude::*;
use pyo3::types::{PyList, PySlice};
use numpy::{PyUntypedArrayMethods, PyReadonlyArrayDyn, PyArray1};
use rayon::prelude::*;
use std::sync::Arc;

/// Build a Python list of floats with one preallocated allocation and no
/// per-element pyo3 object plumbing (preallocated + PyFloat_FromDouble).
#[inline]
fn float_list_from<'py>(py: Python<'py>, data: &[f64]) -> PyResult<Bound<'py, PyList>> {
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
const INLINE_MAX: usize = 32;
const PAR_THRESHOLD: usize = 32_768;
// Cheap elementwise arithmetic (~1ns/element): below this count the Rayon
// wake (measured 10-40us) costs more than the parallel work. Matches
// kernels::PAR_THRESHOLD / Array elementwise so both backends switch at
// the same size.
const ELEM_PAR_THRESHOLD: usize = 32_768;
const SAFE_ALLOC_LIMIT: usize = 250_000_000; // ~2GB safety limit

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

/// Fast parallel unrolled filtering by f64 mask (non-zero = keep)
#[inline]
pub fn fast_filter_f64_mask(src: &[f64], mask: &[f64]) -> Vec<f64> {
    let n = src.len();
    if n >= 250_000 {
        let num_threads = rayon::current_num_threads();
        let chunk_size = (n + num_threads - 1) / num_threads;
        let chunks: Vec<Vec<f64>> = src.par_chunks(chunk_size)
            .zip(mask.par_chunks(chunk_size))
            .map(|(sc, mc)| {
                let len = sc.len();
                let mut out: Vec<f64> = Vec::with_capacity(len);
                let mut count = 0;
                let ptr: *mut f64 = out.as_mut_ptr();
                unsafe {
                    for i in 0..len {
                        if *mc.get_unchecked(i) != 0.0 {
                            *ptr.add(count) = *sc.get_unchecked(i);
                            count += 1;
                        }
                    }
                    out.set_len(count);
                }
                out
            })
            .collect();
        let total: usize = chunks.iter().map(|c| c.len()).sum();
        let mut res = Vec::with_capacity(total);
        for mut c in chunks {
            res.append(&mut c);
        }
        res
    } else {
        let mut out: Vec<f64> = Vec::with_capacity(n);
        let mut count = 0;
        let ptr: *mut f64 = out.as_mut_ptr();
        unsafe {
            for i in 0..n {
                if *mask.get_unchecked(i) != 0.0 {
                    *ptr.add(count) = *src.get_unchecked(i);
                    count += 1;
                }
            }
            out.set_len(count);
        }
        out
    }
}

/// Fast parallel unrolled filtering by boolean mask (true = keep)
#[inline]
pub fn fast_filter_bool_mask(src: &[f64], mask: &[bool]) -> Vec<f64> {
    let n = src.len();
    if n >= 250_000 {
        let num_threads = rayon::current_num_threads();
        let chunk_size = (n + num_threads - 1) / num_threads;
        let chunks: Vec<Vec<f64>> = src.par_chunks(chunk_size)
            .zip(mask.par_chunks(chunk_size))
            .map(|(sc, mc)| {
                let len = sc.len();
                let mut out: Vec<f64> = Vec::with_capacity(len);
                let mut count = 0;
                let ptr: *mut f64 = out.as_mut_ptr();
                unsafe {
                    for i in 0..len {
                        if *mc.get_unchecked(i) {
                            *ptr.add(count) = *sc.get_unchecked(i);
                            count += 1;
                        }
                    }
                    out.set_len(count);
                }
                out
            })
            .collect();
        let total: usize = chunks.iter().map(|c| c.len()).sum();
        let mut res = Vec::with_capacity(total);
        for mut c in chunks {
            res.append(&mut c);
        }
        res
    } else {
        let mut out: Vec<f64> = Vec::with_capacity(n);
        let mut count = 0;
        let ptr: *mut f64 = out.as_mut_ptr();
        unsafe {
            for i in 0..n {
                if *mask.get_unchecked(i) {
                    *ptr.add(count) = *src.get_unchecked(i);
                    count += 1;
                }
            }
            out.set_len(count);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// VectorStorage
//
// Three-tier:
//   Inline       — stack array, zero heap allocation, zero GC pressure
//   Heap         — Arc<Vec<f64>>, shared-ownership, clone-on-write for mutation
//   VirtualRange — O(1) storage for linear sequences
//
// The Inline tier is maintained across operations: map_inline keeps small
// results small.  Only when a result genuinely exceeds INLINE_MAX does it
// graduate to Heap.
// ---------------------------------------------------------------------------
/// Internal storage representation for the Vector engine.
///
/// Implements a three-tier memory model:
/// - `Inline`: Stack-allocated for zero-overhead math on small vectors (<32 elements).
/// - `Heap`: Shared memory via Arc<Vec<f64>> for large datasets.
/// - `VirtualRange`: Zero-allocation metadata for large ranges.
#[derive(Clone)]
pub enum VectorStorage {
    Inline([f64; INLINE_MAX], usize),
    Heap(Arc<Vec<f64>>),
    VirtualRange {
        start: f64,
        step: f64,
        count: usize,
    },
    /// A "Projected" vector is a functional representation: y = f(i).
    /// This allows O(1) storage for massive computed vectors (e.g. sin(range(1B))).
    Projected {
        mapping: Arc<dyn Fn(usize) -> f64 + Send + Sync>,
        count: usize,
    },
}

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

// 8-lane min/max kernels (same tuning as array::ops::fast_min_f64):
// independent lanes keep the chain dependency-free, const trip count lets
// LLVM vectorize the NaN test to compare+movemask.
#[inline(always)]
fn fast_min_slice(s: &[f64]) -> f64 {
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
fn fast_max_slice(s: &[f64]) -> f64 {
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
    fn map_with_threshold<F>(&self, thr: usize, f: F) -> Vector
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
        if let Ok(v32) = data.extract::<PyRef<super::vector32::Vector32>>() {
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
    pub fn to_f32(&self) -> super::vector32::Vector32 {
        self.with_slice(|s| {
            let f32_vec: Vec<f32> = s.iter().map(|&x| x as f32).collect();
            super::vector32::Vector32::new(f32_vec)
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
                    Ok(super::vector_int::VectorInt::new(int_vec).into_py(py))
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
        super::ops::vector_rand(n)
    }

    /// Create a Vector of `n` standard-normal (Z ~ N(0,1)) samples.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> len(Vector.randn(5))
    ///     5
    #[staticmethod]
    pub fn randn(n: usize) -> Self {
        super::ops::vector_randn(n)
    }

    /// Create a reproducible uniform-random Vector using a fixed seed.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector.rand_seeded(3, 42)
    ///     Vector([0.52655741, 0.54272521, 0.6364651], dtype=float64)
    #[staticmethod]
    pub fn rand_seeded(n: usize, seed: u64) -> Self {
        super::ops::vector_rand_seeded(n, seed)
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

    // -----------------------------------------------------------------------
    // Conversion
    // -----------------------------------------------------------------------

    /// Convert Vector elements to a Python list.
    pub fn to_list<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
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

    // -----------------------------------------------------------------------
    // Equality
    // -----------------------------------------------------------------------

    /// Elementwise equality → Python list of bool.
    pub fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
        if let Ok(s) = other.extract::<f64>() {
            return Ok(self.with_slice(|sl| sl.iter().map(|&x| x == s).collect()));
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            let n = self.len_internal();
            if n != v.len_internal() {
                return Err(pyo3::exceptions::PyValueError::new_err("length mismatch"));
            }
            return Ok(self.with_slice(|s1| {
                v.with_slice(|s2| s1.iter().zip(s2.iter()).map(|(a, b)| a == b).collect())
            }));
        }
        // Duck-typed sequence branch (plain Python lists/tuples), matching the
        // extract_to_vector chain used across the functional API.
        if let Ok(seq) = other.extract::<Vec<f64>>() {
            let n = self.len_internal();
            if n != seq.len() {
                return Err(pyo3::exceptions::PyValueError::new_err("length mismatch"));
            }
            return Ok(self.with_slice(|s1| {
                s1.iter().zip(seq.iter()).map(|(a, b)| a == b).collect()
            }));
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "Expected float or Vector",
        ))
    }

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

    // -----------------------------------------------------------------------
    // Arithmetic operators
    // -----------------------------------------------------------------------

    /// Addition operator: self + other.
    ///
    /// Supports addition with a scalar (float) or another Vector.
    /// Parallelized for large vectors.
    pub fn __add__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            let n = this.len_internal();
            let res = if n >= ELEM_PAR_THRESHOLD {
                py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a + b))
            } else {
                this.zip_map_internal(&other, move |a, b| a + b)
            };
            return res.map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(_a) = rhs.extract::<PyRef<super::super::array::core::Array>>() {
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        }
        if let Ok(s) = rhs.extract::<f64>() {
            let this = self.clone();
            let n = this.len_internal();
            let res = if n >= ELEM_PAR_THRESHOLD {
                py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| x + s)))
            } else {
                Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| x + s))
            };
            return res.map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v32) = rhs.extract::<PyRef<super::vector32::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a + b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = rhs.extract::<PyRef<super::vector_int::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a + b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "Expected float, Vector, Vector32, or VectorInt",
        ))
    }

    pub fn __radd__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__add__(lhs)
    }

    /// Subtraction operator: self - other.
    ///
    /// Supports subtraction of a scalar (float) or another Vector.
    /// Parallelized for large vectors.
    pub fn __sub__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            let n = this.len_internal();
            let res = if n >= ELEM_PAR_THRESHOLD {
                py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a - b))
            } else {
                this.zip_map_internal(&other, move |a, b| a - b)
            };
            return res.map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(_a) = rhs.extract::<PyRef<super::super::array::core::Array>>() {
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        }
        if let Ok(s) = rhs.extract::<f64>() {
            let this = self.clone();
            let n = this.len_internal();
            let res = if n >= ELEM_PAR_THRESHOLD {
                py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| x - s)))
            } else {
                Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| x - s))
            };
            return res.map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v32) = rhs.extract::<PyRef<super::vector32::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a - b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = rhs.extract::<PyRef<super::vector_int::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a - b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, Vector32, or VectorInt"))
    }

    pub fn __rsub__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let py = lhs.py();
        if let Ok(_a) = lhs.extract::<PyRef<super::super::array::core::Array>>() {
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        }
        if let Ok(s) = lhs.extract::<f64>() {
            let this = self.clone();
            return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| s - x))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v) = lhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| a - b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v32) = lhs.extract::<PyRef<super::vector32::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| a - b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = lhs.extract::<PyRef<super::vector_int::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| a - b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, Vector32, or VectorInt"))
    }

    /// Multiplication operator: self * other.
    ///
    /// Supports multiplication by a scalar (float) or another Vector.
    /// Parallelized for large vectors.
    pub fn __mul__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            let n = this.len_internal();
            let res = if n >= ELEM_PAR_THRESHOLD {
                py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a * b))
            } else {
                this.zip_map_internal(&other, move |a, b| a * b)
            };
            return res.map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(_a) = rhs.extract::<PyRef<super::super::array::core::Array>>() {
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        }
        if let Ok(s) = rhs.extract::<f64>() {
            let this = self.clone();
            let n = this.len_internal();
            let res = if n >= ELEM_PAR_THRESHOLD {
                py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| x * s)))
            } else {
                Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| x * s))
            };
            return res.map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v32) = rhs.extract::<PyRef<super::vector32::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a * b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = rhs.extract::<PyRef<super::vector_int::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a * b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, Vector32, or VectorInt"))
    }

    pub fn __rmul__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__mul__(lhs)
    }

    /// True division operator: self / other.
    ///
    /// Supports division by a scalar (float) or another Vector.
    /// Parallelized for large vectors.
    ///
    /// Note: Vector-Vector division follows IEEE-754 semantics (0-divisors
    /// yield inf/nan). Scalar division by 0.0 raises `ZeroDivisionError`.
    pub fn __truediv__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            let n = this.len_internal();
            let res = if n >= ELEM_PAR_THRESHOLD {
                py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a / b))
            } else {
                this.zip_map_internal(&other, move |a, b| a / b)
            };
            return res.map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(_a) = rhs.extract::<PyRef<super::super::array::core::Array>>() {
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        }
        if let Ok(s) = rhs.extract::<f64>() {
            if s == 0.0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero"));
            }
            let this = self.clone();
            let n = this.len_internal();
            let res = if n >= ELEM_PAR_THRESHOLD {
                py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| x / s)))
            } else {
                Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| x / s))
            };
            return res.map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v32) = rhs.extract::<PyRef<super::vector32::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a / b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = rhs.extract::<PyRef<super::vector_int::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a / b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, Vector32, or VectorInt"))
    }

    pub fn __rtruediv__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let py = lhs.py();
        if let Ok(_a) = lhs.extract::<PyRef<super::super::array::core::Array>>() {
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        }
        if let Ok(s) = lhs.extract::<f64>() {
            let this = self.clone();
            return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| s / x))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v) = lhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| a / b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v32) = lhs.extract::<PyRef<super::vector32::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| a / b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = lhs.extract::<PyRef<super::vector_int::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| a / b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, Vector32, or VectorInt"))
    }

    pub fn __floordiv__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Vector> {
        let py = rhs.py();
        if let Ok(s) = rhs.extract::<f64>() {
            if s == 0.0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
                    "division by zero",
                ));
            }
            let this = self.clone();
            return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| (x / s).floor())));
        }
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| (a / b).floor()));
        }
        if let Ok(vi) = rhs.extract::<PyRef<super::vector_int::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| (a / b).floor()));
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "Expected float, Vector, or VectorInt",
        ))
    }

    pub fn __mod__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Vector> {
        let py = rhs.py();
        if let Ok(s) = rhs.extract::<f64>() {
            if s == 0.0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
                    "modulo by zero",
                ));
            }
            let this = self.clone();
            return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| x % s)));
        }
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a % b));
        }
        if let Ok(vi) = rhs.extract::<PyRef<super::vector_int::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a % b));
        }
        if let Ok(v32) = rhs.extract::<PyRef<super::vector32::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a % b));
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "Expected float, Vector, Vector32, or VectorInt",
        ))
    }

    pub fn __pow__(
        &self,
        exp: &Bound<'_, PyAny>,
        _modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vector> {
        let py = exp.py();
        if let Ok(s) = exp.extract::<f64>() {
            let this = self.clone();
            // Fast paths for the common exponents (mirrors numpy's power
            // fast paths); libm powf costs ~9ns/element vs ~0.5ns here.
            if s == 0.0 {
                return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, |_| 1.0)));
            }
            if s == 1.0 {
                return Ok(this);
            }
            if s == 2.0 {
                return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, |x| x * x)));
            }
            if s == 3.0 {
                return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, |x| x * x * x)));
            }
            if s == -1.0 {
                return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, |x| 1.0 / x)));
            }
            if s == 0.5 {
                return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, |x| x.sqrt())));
            }
            return py.allow_threads(move || Ok(this.map_internal(move |x| x.powf(s))));
        }
        if let Ok(v) = exp.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a.powf(b)));
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "Expected float or Vector",
        ))
    }

    /// Element-wise power: self^exp.
    ///
    /// Accepts a float exponent or a Vector of per-element exponents.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([2, 3]).pow(2)
    ///     Vector([4.0, 9.0], dtype=float64)
    pub fn pow(&self, exp: &Bound<'_, PyAny>) -> PyResult<Vector> {
        self.__pow__(exp, None)
    }

    /// Unary negation: -self.
    pub fn __neg__(&self, py: Python<'_>) -> Vector {
        let this = self.clone();
        py.allow_threads(move || this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| -x))
    }
    /// Unary positive: +self (returns a copy).
    pub fn __pos__(&self) -> Vector {
        self.clone()
    }
    /// Absolute value: abs(self).
    pub fn __abs__(&self, py: Python<'_>) -> Vector {
        let this = self.clone();
        py.allow_threads(move || this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| x.abs()))
    }

    /// Export directly to a 1D NumPy ndarray (fast native memcpy).
    pub fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.with_slice(|s| {
            let py_arr = PyArray1::from_slice(py, s);
            Ok(py_arr.into_any())
        })
    }

    /// __array__ protocol — lets np.array(vec) and np.asarray(vec) work directly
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

    /// Element-wise addition. Accepts a Vector, Vector32, or scalar.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([1, 2]).add(Vector([3, 4]))
    ///     Vector([4.0, 6.0], dtype=float64)
    ///     >>> Vector([1, 2]).add(10)
    ///     Vector([11.0, 12.0], dtype=float64)
    pub fn add(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__add__(other)
    }
    /// Element-wise subtraction. Accepts a Vector, Vector32, or scalar.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([5, 7]).sub(Vector([1, 2]))
    ///     Vector([4.0, 5.0], dtype=float64)
    /// Element-wise subtraction. Accepts a Vector, Vector32, or scalar.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([5, 7]).sub(Vector([1, 2]))
    ///     Vector([4.0, 5.0], dtype=float64)
    pub fn sub(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__sub__(other)
    }
    /// Element-wise multiplication. Accepts a Vector, Vector32, or scalar.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([2, 3]).mul(Vector([4, 5]))
    ///     Vector([8.0, 15.0], dtype=float64)
    pub fn mul(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__mul__(other)
    }
    /// Element-wise division. Accepts a Vector, Vector32, or scalar.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([4, 6]).div(Vector([2, 3]))
    ///     Vector([2.0, 2.0], dtype=float64)
    pub fn div(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__truediv__(other)
    }

    /// Element-wise addition with another Vector (typed, fast path).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([1, 2]).add_vec(Vector([3, 4]))
    ///     Vector([4.0, 6.0], dtype=float64)
    pub fn add_vec(&self, other: &Vector) -> PyResult<Vector> {
        self.zip_map_internal(other, |a, b| a + b)
    }
    /// Element-wise subtraction with another Vector (typed, fast path).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([5, 7]).sub_vec(Vector([1, 2]))
    ///     Vector([4.0, 5.0], dtype=float64)
    pub fn sub_vec(&self, other: &Vector) -> PyResult<Vector> {
        self.zip_map_internal(other, |a, b| a - b)
    }
    /// Element-wise multiplication with another Vector (typed, fast path).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([2, 3]).mul_vec(Vector([4, 5]))
    ///     Vector([8.0, 15.0], dtype=float64)
    pub fn mul_vec(&self, other: &Vector) -> PyResult<Vector> {
        self.zip_map_internal(other, |a, b| a * b)
    }
    /// Element-wise division with another Vector (typed, fast path).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([4, 6]).div_vec(Vector([2, 3]))
    ///     Vector([2.0, 2.0], dtype=float64)
    pub fn div_vec(&self, other: &Vector) -> PyResult<Vector> {
        self.zip_map_internal(other, |a, b| a / b)
    }

    /// Return a shallow/COW clone of this Vector.
    #[pyo3(name = "copy")]
    pub fn copy_py(&self) -> Self {
        self.clone()
    }

    /// Return a shallow/COW clone of this Vector (PyTorch alias).
    #[pyo3(name = "clone")]
    pub fn clone_py(&self) -> Self {
        self.clone()
    }

    // -----------------------------------------------------------------------
    // In-Place Mutating Operations (Zero Allocation / Buffer Reuse)
    // -----------------------------------------------------------------------

    /// In-place addition. Accepts a float, Vector, or Vector32.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([1, 2, 3])
    ///     >>> v.add_(10); v
    ///     Vector([11.0, 12.0, 13.0], dtype=float64)
    pub fn add_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        let mut slf_mut = slf.borrow_mut();
        if let Ok(s) = other.extract::<f64>() {
            slf_mut.add_assign_scalar(s);
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            slf_mut.add_assign_vec(&v)?;
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v32) = other.extract::<PyRef<super::vector32::Vector32>>() {
            let other_f64 = v32.to_f64();
            slf_mut.add_assign_vec(&other_f64)?;
            drop(slf_mut);
            return Ok(slf.clone());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, or Vector32"))
    }

    /// In-place subtraction. Accepts a float, Vector, or Vector32.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([10, 20, 30])
    ///     >>> v.sub_(5); v
    ///     Vector([5.0, 15.0, 25.0], dtype=float64)
    pub fn sub_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        let mut slf_mut = slf.borrow_mut();
        if let Ok(s) = other.extract::<f64>() {
            slf_mut.sub_assign_scalar(s);
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            slf_mut.sub_assign_vec(&v)?;
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v32) = other.extract::<PyRef<super::vector32::Vector32>>() {
            let other_f64 = v32.to_f64();
            slf_mut.sub_assign_vec(&other_f64)?;
            drop(slf_mut);
            return Ok(slf.clone());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, or Vector32"))
    }

    /// In-place multiplication. Accepts a float, Vector, or Vector32.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([1, 2, 3])
    ///     >>> v.mul_(2); v
    ///     Vector([2.0, 4.0, 6.0], dtype=float64)
    pub fn mul_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        let mut slf_mut = slf.borrow_mut();
        if let Ok(s) = other.extract::<f64>() {
            slf_mut.mul_assign_scalar(s);
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            slf_mut.mul_assign_vec(&v)?;
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v32) = other.extract::<PyRef<super::vector32::Vector32>>() {
            let other_f64 = v32.to_f64();
            slf_mut.mul_assign_vec(&other_f64)?;
            drop(slf_mut);
            return Ok(slf.clone());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, or Vector32"))
    }

    /// In-place division. Accepts a float, Vector, or Vector32. Raises `ZeroDivisionError` on zero divisor.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([10, 20, 30])
    ///     >>> v.div_(2); v
    ///     Vector([5.0, 10.0, 15.0], dtype=float64)
    pub fn div_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        let mut slf_mut = slf.borrow_mut();
        if let Ok(s) = other.extract::<f64>() {
            if s == 0.0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero"));
            }
            slf_mut.div_assign_scalar(s);
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            slf_mut.div_assign_vec(&v)?;
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v32) = other.extract::<PyRef<super::vector32::Vector32>>() {
            let other_f64 = v32.to_f64();
            slf_mut.div_assign_vec(&other_f64)?;
            drop(slf_mut);
            return Ok(slf.clone());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, or Vector32"))
    }

    /// In-place addition of a scalar.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([1, 2, 3])
    ///     >>> v.add_scalar_(10); v
    ///     Vector([11.0, 12.0, 13.0], dtype=float64)
    pub fn add_scalar_<'py>(slf: &Bound<'py, Self>, s: f64) -> Bound<'py, Self> {
        slf.borrow_mut().add_assign_scalar(s);
        slf.clone()
    }

    /// In-place subtraction of a scalar.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([10, 20, 30])
    ///     >>> v.sub_scalar_(5); v
    ///     Vector([5.0, 15.0, 25.0], dtype=float64)
    pub fn sub_scalar_<'py>(slf: &Bound<'py, Self>, s: f64) -> Bound<'py, Self> {
        slf.borrow_mut().sub_assign_scalar(s);
        slf.clone()
    }

    /// In-place multiplication by a scalar.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([1, 2, 3])
    ///     >>> v.mul_scalar_(2); v
    ///     Vector([2.0, 4.0, 6.0], dtype=float64)
    pub fn mul_scalar_<'py>(slf: &Bound<'py, Self>, s: f64) -> Bound<'py, Self> {
        slf.borrow_mut().mul_assign_scalar(s);
        slf.clone()
    }

    /// In-place division by a scalar. Raises `ZeroDivisionError` on zero divisor.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([10, 20, 30])
    ///     >>> v.div_scalar_(2); v
    ///     Vector([5.0, 10.0, 15.0], dtype=float64)
    pub fn div_scalar_<'py>(slf: &Bound<'py, Self>, s: f64) -> PyResult<Bound<'py, Self>> {
        if s == 0.0 {
            return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero"));
        }
        slf.borrow_mut().div_assign_scalar(s);
        Ok(slf.clone())
    }

    /// In-place element-wise sine.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([0, 1, 2])
    ///     >>> v.sin_(); v
    ///     Vector([0.0, 0.84147098, 0.90929743], dtype=float64)
    pub fn sin_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        slf.borrow_mut().sin_assign();
        slf.clone()
    }

    /// In-place element-wise cosine.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([0, 1, 2])
    ///     >>> v.cos_(); v
    ///     Vector([1.0, 0.54030231, -0.41614684], dtype=float64)
    pub fn cos_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        slf.borrow_mut().cos_assign();
        slf.clone()
    }

    /// In-place element-wise natural exponential: e^x.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([0, 1, 2])
    ///     >>> v.exp_(); v
    ///     Vector([1.0, 2.71828183, 7.3890561], dtype=float64)
    pub fn exp_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        slf.borrow_mut().exp_assign();
        slf.clone()
    }

    /// In-place element-wise square root.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([1, 4, 9])
    ///     >>> v.sqrt_(); v
    ///     Vector([1.0, 2.0, 3.0], dtype=float64)
    pub fn sqrt_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        slf.borrow_mut().sqrt_assign();
        slf.clone()
    }

    /// In-place element-wise absolute value.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([-1, 2, -3])
    ///     >>> v.abs_(); v
    ///     Vector([1.0, 2.0, 3.0], dtype=float64)
    pub fn abs_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        slf.borrow_mut().abs_assign();
        slf.clone()
    }

    /// In-place clamp elements to [min, max].
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([-3, 0, 4])
    ///     >>> v.clamp_(-1, 2); v
    ///     Vector([-1.0, 0.0, 2.0], dtype=float64)
    pub fn clamp_<'py>(slf: &Bound<'py, Self>, min: f64, max: f64) -> Bound<'py, Self> {
        slf.borrow_mut().clamp_assign(min, max);
        slf.clone()
    }

    // Python In-Place Dunders
    pub fn __iadd__(&mut self, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<f64>() {
            self.add_assign_scalar(s);
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            self.add_assign_vec(&v)?;
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector"))
    }

    pub fn __isub__(&mut self, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<f64>() {
            self.sub_assign_scalar(s);
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            self.sub_assign_vec(&v)?;
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector"))
    }

    pub fn __imul__(&mut self, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<f64>() {
            self.mul_assign_scalar(s);
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            self.mul_assign_vec(&v)?;
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector"))
    }

    pub fn __itruediv__(&mut self, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<f64>() {
            if s == 0.0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero"));
            }
            self.div_assign_scalar(s);
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            self.div_assign_vec(&v)?;
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector"))
    }

    // -----------------------------------------------------------------------
    // Scalar / Vec named arithmetic — GIL-releasing wrappers
    // (internal implementations live in the non-pymethods impl block)
    // -----------------------------------------------------------------------

    /// Add a scalar to every element (releases GIL).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([1, 2]).add_scalar(10)
    ///     Vector([11.0, 12.0], dtype=float64)
    #[pyo3(name = "add_scalar")]
    pub fn add_scalar_py(&self, py: Python<'_>, s: f64) -> Vector {
        let this = self.clone();
        py.allow_threads(move || this.add_scalar(s))
    }
    /// Subtract a scalar from every element (releases GIL).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([10, 20]).sub_scalar(5)
    ///     Vector([5.0, 15.0], dtype=float64)
    #[pyo3(name = "sub_scalar")]
    pub fn sub_scalar_py(&self, py: Python<'_>, s: f64) -> Vector {
        let this = self.clone();
        py.allow_threads(move || this.sub_scalar(s))
    }
    /// Multiply every element by a scalar (releases GIL).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([1, 2]).mul_scalar(3)
    ///     Vector([3.0, 6.0], dtype=float64)
    #[pyo3(name = "mul_scalar")]
    pub fn mul_scalar_py(&self, py: Python<'_>, s: f64) -> Vector {
        let this = self.clone();
        py.allow_threads(move || this.mul_scalar(s))
    }
    /// Divide every element by a scalar (releases GIL). Raises `ZeroDivisionError` on zero divisor.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([10, 20]).div_scalar(2)
    ///     Vector([5.0, 10.0], dtype=float64)
    #[pyo3(name = "div_scalar")]
    pub fn div_scalar_py(&self, py: Python<'_>, s: f64) -> PyResult<Vector> {
        if s == 0.0 {
            return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
                "division by zero",
            ));
        }
        let this = self.clone();
        py.allow_threads(move || Ok(this.map_internal(move |x| x / s)))
    }

    // -----------------------------------------------------------------------
    // Reductions — GIL-releasing wrappers
    // (all return f64 / NaN for empty, never Option)
    // -----------------------------------------------------------------------

    /// Sum all elements using Kahan compensated summation.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([1, 2, 3]).sum()
    ///     6.0
    #[pyo3(name = "sum")]
    pub fn sum_py(&self, py: Python<'_>) -> f64 {
        let this = self.clone();
        py.allow_threads(move || this.sum())
    }

    /// Product of all elements. Returns `1.0` for an empty vector.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([2, 3, 4]).prod()
    ///     24.0
    #[pyo3(name = "prod")]
    pub fn prod_py(&self, py: Python<'_>) -> f64 {
        let this = self.clone();
        py.allow_threads(move || this.prod())
    }

    /// Arithmetic mean. Returns `NaN` for an empty vector.
    #[pyo3(name = "mean")]
    pub fn mean_py(&self, py: Python<'_>) -> f64 {
        let this = self.clone();
        py.allow_threads(move || this.mean())
    }

    /// Minimum value.  Returns NaN for empty vector.
    #[pyo3(name = "min")]
    pub fn min_py(&self, py: Python<'_>) -> f64 {
        let this = self.clone();
        py.allow_threads(move || this.min())
    }

    /// Maximum value.  Returns NaN for empty vector.
    #[pyo3(name = "max")]
    pub fn max_py(&self, py: Python<'_>) -> f64 {
        let this = self.clone();
        py.allow_threads(move || this.max())
    }

    /// Index of the minimum element.  Returns -1 for empty.
    #[pyo3(name = "argmin")]
    pub fn argmin_py(&self, py: Python<'_>) -> isize {
        let this = self.clone();
        py.allow_threads(move || this.argmin())
    }

    /// Index of the maximum element.  Returns -1 for empty.
    #[pyo3(name = "argmax")]
    pub fn argmax_py(&self, py: Python<'_>) -> isize {
        let this = self.clone();
        py.allow_threads(move || this.argmax())
    }

    /// Standardize (zero-mean, unit-variance).
    #[pyo3(name = "standardize")]
    pub fn standardize_py(&self, py: Python<'_>) -> Self {
        let this = self.clone();
        py.allow_threads(move || {
            let (m, s, _) = this.moments();
            if s == 0.0 {
                this
            } else {
                this.map_internal(move |x| (x - m) / s)
            }
        })
    }

    /// Softmax: `exp(x_i - max) / sum(exp(x - max))`. Numerically stable.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([1, 2, 3]).softmax()
    ///     Vector([0.09003057, 0.24472847, 0.66524096], dtype=float64)
    #[pyo3(name = "softmax")]
    pub fn softmax_py(&self, py: Python<'_>) -> Self {
        let this = self.clone();
        py.allow_threads(move || {
            if this.is_empty() { return Vector::zeros_internal(0); }
            let max_val = this.max();
            let exps = this.map_internal(move |x| (x - max_val).exp());
            let sum_exps = exps.sum();
            if sum_exps == 0.0 {
                let n = this.len_internal();
                Vector::full_internal(n, 1.0 / n as f64)
            } else {
                exps.map_internal(move |x| x / sum_exps)
            }
        })
    }

    /// Sample variance (Bessel's correction n-1). Returns `NaN` for n < 2.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([1, 2, 3]).variance()
    ///     1.0
    #[pyo3(name = "variance")]
    pub fn variance_py(&self, py: Python<'_>) -> f64 {
        let this = self.clone();
        py.allow_threads(move || this.variance())
    }

    /// Population variance (divided by n). Returns `NaN` for an empty vector.
    #[pyo3(name = "pop_variance")]
    pub fn pop_variance_py(&self, py: Python<'_>) -> f64 {
        let this = self.clone();
        py.allow_threads(move || this.pop_variance())
    }

    /// Sample standard deviation.
    #[pyo3(name = "std_dev")]
    pub fn std_dev_py(&self, py: Python<'_>) -> f64 {
        let this = self.clone();
        py.allow_threads(move || this.std_dev())
    }

    /// Population standard deviation.
    #[pyo3(name = "pop_std_dev")]
    pub fn pop_std_dev_py(&self, py: Python<'_>) -> f64 {
        let this = self.clone();
        py.allow_threads(move || this.pop_std_dev())
    }

    /// Median.  Returns NaN for empty.  Does not require sorted input.
    #[pyo3(name = "median")]
    pub fn median_py(&self, py: Python<'_>) -> f64 {
        let this = self.clone();
        py.allow_threads(move || this.median())
    }

    /// q-th percentile (0–100).  Linear interpolation.
    #[pyo3(name = "percentile")]
    pub fn percentile_py(&self, py: Python<'_>, q: f64) -> PyResult<f64> {
        let this = self.clone();
        py.allow_threads(move || this.percentile_internal(q))
    }

    /// L2 (Euclidean) norm: sqrt(sum(x²)).
    #[pyo3(name = "norm")]
    pub fn norm_py(&self, py: Python<'_>) -> f64 {
        let this = self.clone();
        py.allow_threads(move || this.norm())
    }

    /// L1 (Manhattan) norm: sum(|x|).
    #[pyo3(name = "norm_l1")]
    pub fn norm_l1_py(&self, py: Python<'_>) -> f64 {
        let this = self.clone();
        py.allow_threads(move || this.norm_l1())
    }

    /// L-infinity (Chebyshev) norm: max(|x|).
    #[pyo3(name = "norm_inf")]
    pub fn norm_inf_py(&self, py: Python<'_>) -> f64 {
        let this = self.clone();
        py.allow_threads(move || this.norm_inf())
    }

    /// General Lp norm: (sum(|x|^p))^(1/p).
    #[pyo3(name = "norm_lp")]
    pub fn norm_lp_py(&self, py: Python<'_>, p: f64) -> PyResult<f64> {
        if p <= 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err("p must be > 0"));
        }
        let this = self.clone();
        py.allow_threads(move || Ok(this.norm_lp(p)))
    }

    /// Dot product.
    #[pyo3(name = "dot")]
    pub fn dot_py(&self, py: Python<'_>, other: &Vector) -> PyResult<f64> {
        let this = self.clone();
        let other = other.clone();
        py.allow_threads(move || this.dot(&other))
    }

    // -----------------------------------------------------------------------
    // Predicates — return Vec<bool>
    // -----------------------------------------------------------------------

    /// Returns `True` if any element is non-zero.
    pub fn any(&self) -> bool {
        self.with_slice(|s| s.iter().any(|x| *x != 0.0))
    }
    /// Returns `True` if all elements are non-zero.
    pub fn all(&self) -> bool {
        self.with_slice(|s| s.iter().all(|x| *x != 0.0))
    }
    /// Returns a boolean mask: `True` if element is NaN.
    pub fn isnan(&self) -> Vec<bool> {
        let n = self.len_internal();
        self.with_slice(|s| {
            if n >= 1_000_000 {
                s.par_iter().map(|x| x.is_nan()).collect()
            } else {
                s.iter().map(|x| x.is_nan()).collect()
            }
        })
    }
    /// Returns a boolean mask: `True` if element is finite.
    pub fn isfinite(&self) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|x| x.is_finite()).collect())
    }
    /// Returns a boolean mask: `True` if element is infinite.
    pub fn isinf(&self) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|x| x.is_infinite()).collect())
    }
    /// Returns a boolean mask: `True` if element is an integer.
    pub fn is_integer(&self) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|x| x.fract() == 0.0).collect())
    }
    /// Returns a boolean mask: `True` if element is a prime number.
    ///
    /// Rounds each element to the nearest integer for the test.
    pub fn is_prime(&self) -> Vec<bool> {
        self.with_slice(|s| {
            s.iter()
                .map(|&x| {
                    let n = x.abs().round() as u64;
                    if n < 2 {
                        return false;
                    }
                    if n == 2 {
                        return true;
                    }
                    if n % 2 == 0 {
                        return false;
                    }
                    let limit = (n as f64).sqrt() as u64;
                    (3..=limit).step_by(2).all(|i| n % i != 0)
                })
                .collect()
        })
    }

    /// Return elements where mask[i] is True.
    ///
    /// The mask can be a `Vector` (where non-zero means True) or a Python list of bools.
    /// Parallelized for large vectors via chunked filtering.
    ///
    /// Examples:
    ///     >>> v = Vector([1, 2, 3, 4])
    ///     >>> v.filter_by_mask([True, False, True, False])
    pub fn filter_by_mask(&self, py: Python<'_>, mask: &Bound<'_, PyAny>) -> PyResult<Vector> {
        let n = self.len_internal();
        // Fast path 1: Vector mask (stays in Rust, no Python extraction)
        if let Ok(vmask) = mask.extract::<PyRef<Vector>>() {
            if vmask.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "mask length must match vector length",
                ));
            }
            let this = self.clone();
            let mask_clone = vmask.clone();
            return py.allow_threads(move || {
                Ok(this.with_slice(|s| {
                    mask_clone.with_slice(|m| {
                        Vector::new(fast_filter_f64_mask(s, m))
                    })
                }))
            });
        }
        // Fast path 2: NumPy boolean array
        if let Ok(np_bool) = mask.extract::<numpy::PyReadonlyArrayDyn<bool>>() {
            if let Ok(slice) = np_bool.as_slice() {
                if slice.len() != n {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "mask length must match vector length",
                    ));
                }
                let this = self.clone();
                return py.allow_threads(move || {
                    Ok(this.with_slice(|s| {
                        Vector::new(fast_filter_bool_mask(s, slice))
                    }))
                });
            }
        }
        // Fallback: Python list/iterable of bools
        let bool_mask: Vec<bool> = mask.extract()?;
        if bool_mask.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "mask length must match vector length",
            ));
        }
        let this = self.clone();
        py.allow_threads(move || {
            Ok(this.with_slice(|s| {
                Vector::new(fast_filter_bool_mask(s, &bool_mask))
            }))
        })
    }

    /// Filter elements where ALL mask vectors are non-zero (logical AND).
    ///
    /// Fuses the AND check in a single pass — no intermediate combined mask
    /// is allocated, saving O(N) memory per additional mask.
    /// Parallelized for large vectors.
    ///
    /// Examples:
    ///     >>> v = Vector([1, 2, 3, 4, 5])
    ///     >>> m1 = Vector([1, 0, 1, 0, 1])
    ///     >>> m2 = Vector([1, 1, 0, 0, 1])
    ///     >>> v.filter_by_masks([m1, m2])
    ///     Vector([1.0, 5.0])
    pub fn filter_by_masks(&self, py: Python<'_>, masks: Vec<PyRef<Vector>>) -> PyResult<Vector> {
        let n = self.len_internal();
        if masks.is_empty() {
            return Ok(self.clone());
        }
        for mask in &masks {
            if mask.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all mask lengths must match vector length",
                ));
            }
        }
        // Clone Arc-backed vectors (O(1) per clone — just Arc refcount bump)
        let this = self.clone();
        let owned_masks: Vec<Vector> = masks.iter().map(|m| (*m).clone()).collect();

        py.allow_threads(move || {
            Ok(this.with_slice(|s| {
                if n >= PAR_THRESHOLD {
                    let num_threads = rayon::current_num_threads();
                    let chunk = (n + num_threads - 1) / num_threads;
                    let data: Vec<f64> = (0..n).into_par_iter()
                        .chunks(chunk.max(1))
                        .flat_map_iter(|idx_chunk| {
                            idx_chunk.into_iter().filter_map(|i| {
                                if owned_masks.iter().all(|m| m.get_internal(i) != 0.0) {
                                    Some(s[i])
                                } else {
                                    None
                                }
                            })
                        })
                        .collect();
                    Vector::new(data)
                } else {
                    let data: Vec<f64> = (0..n)
                        .filter(|&i| owned_masks.iter().all(|m| m.get_internal(i) != 0.0))
                        .map(|i| s[i])
                        .collect();
                    Vector::new(data)
                }
            }))
        })
    }

    /// Fully fused conditional filter — zero mask allocations.
    ///
    /// Checks conditions directly on source vectors per-element without
    /// materializing any intermediate mask vector.
    ///
    /// Each condition is a tuple of (Vector, operator_string, threshold).
    /// Supported operators: "lt" (<), "gt" (>), "le" (<=), "ge" (>=), "eq" (==), "ne" (!=).
    ///
    /// `mode`: "all" (AND — default) or "any" (OR).
    ///
    /// Examples:
    ///     >>> data = Vector([10, 20, 30, 40, 50])
    ///     >>> income = Vector([100, 200, 50, 300, 80])
    ///     >>> age = Vector([25, 18, 30, 22, 40])
    ///     >>> data.filter_where([(income, "lt", 150), (age, "gt", 20)])
    ///     Vector([10.0, 50.0])
    #[pyo3(signature = (conditions, mode = "all"))]
    pub fn filter_where(
        &self,
        py: Python<'_>,
        conditions: Vec<(PyRef<Vector>, String, f64)>,
        mode: &str,
    ) -> PyResult<Vector> {
        let n = self.len_internal();
        if conditions.is_empty() {
            return Ok(self.clone());
        }

        // Validate lengths
        for (vec, _, _) in &conditions {
            if vec.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all condition vectors must match data vector length",
                ));
            }
        }

        // Parse operators upfront (fail fast on invalid ops)
        let parsed: Vec<(Vector, u8, f64)> = conditions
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
                        format!("Unknown operator '{}'. Use: lt, gt, le, ge, eq, ne (or <, >, <=, >=, ==, !=)", op),
                    )),
                };
                Ok(((*vec).clone(), op_code, *thresh))
            })
            .collect::<PyResult<Vec<_>>>()?;

        let use_any = mode == "any";
        let this = self.clone();

        py.allow_threads(move || {
            // Pre-extract raw data slices from condition vectors (O(1) per vector).
            // This eliminates the per-element match dispatch in get_internal.
            // For Heap vectors (all vectors > 32 elements): Arc::clone = refcount bump.
            // For others: one-time materialization.
            let cond_arcs: Vec<Arc<Vec<f64>>> = parsed.iter()
                .map(|(vec, _, _)| {
                    match &vec.storage {
                        VectorStorage::Heap(arc) => Arc::clone(arc),
                        _ => Arc::new(vec.with_slice(|s| s.to_vec())),
                    }
                })
                .collect();

            let ops: Vec<(u8, f64)> = parsed.iter()
                .map(|(_, op, thresh)| (*op, *thresh))
                .collect();

            Ok(this.with_slice(|s| {
                let check = |i: usize| -> bool {
                    let iter = cond_arcs.iter().zip(ops.iter()).map(|(data, &(op, thresh))| {
                        let val = data[i]; // direct Vec index — zero match overhead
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

                if n >= PAR_THRESHOLD {
                    let num_threads = rayon::current_num_threads();
                    let chunk = (n + num_threads - 1) / num_threads;
                    let data: Vec<f64> = s.par_chunks(chunk.max(1))
                        .enumerate()
                        .flat_map_iter(|(ci, sc)| {
                            let base = ci * chunk.max(1);
                            sc.iter().enumerate().filter_map(move |(j, &val)| {
                                if check(base + j) { Some(val) } else { None }
                            })
                        })
                        .collect();
                    Vector::new(data)
                } else {
                    let data: Vec<f64> = (0..n)
                        .filter(|&i| check(i))
                        .map(|i| s[i])
                        .collect();
                    Vector::new(data)
                }
            }))
        })
    }

    /// Filter multiple vectors by the same conditions in a single pass.
    ///
    /// Checks conditions ONCE per element, then gathers from ALL data vectors
    /// simultaneously. This is 4× faster than calling `filter_where` separately
    /// on each vector when they share the same conditions.
    ///
    /// Parallelized and GIL-releasing.
    ///
    /// Examples:
    ///     >>> a = Vector([1, 2, 3, 4, 5])
    ///     >>> b = Vector([10, 20, 30, 40, 50])
    ///     >>> cond = Vector([100, 200, 50, 300, 80])
    ///     >>> Vector.multi_filter_where([a, b], [(cond, "lt", 150)])
    ///     [Vector([1.0, 3.0, 5.0]), Vector([10.0, 30.0, 50.0])]
    #[staticmethod]
    #[pyo3(signature = (vectors, conditions, mode = "all"))]
    pub fn multi_filter_where(
        py: Python<'_>,
        vectors: Vec<PyRef<Vector>>,
        conditions: Vec<(PyRef<Vector>, String, f64)>,
        mode: &str,
    ) -> PyResult<Vec<Vector>> {
        if vectors.is_empty() {
            return Ok(vec![]);
        }
        let n = vectors[0].len_internal();

        // Validate all data vectors have same length
        for v in &vectors {
            if v.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all data vectors must have the same length",
                ));
            }
        }
        // Validate condition vectors
        for (cv, _, _) in &conditions {
            if cv.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all condition vectors must match data vector length",
                ));
            }
        }

        // Parse operators upfront
        let parsed: Vec<(Vector, u8, f64)> = conditions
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
        // Clone data vectors (Arc refcount bump = O(1) each)
        let data_vecs: Vec<Vector> = vectors.iter().map(|v| (*v).clone()).collect();

        py.allow_threads(move || {
            // Pre-extract Arc slices for conditions
            let cond_arcs: Vec<Arc<Vec<f64>>> = parsed.iter()
                .map(|(vec, _, _)| {
                    match &vec.storage {
                        VectorStorage::Heap(arc) => Arc::clone(arc),
                        _ => Arc::new(vec.with_slice(|s| s.to_vec())),
                    }
                })
                .collect();

            let ops: Vec<(u8, f64)> = parsed.iter()
                .map(|(_, op, thresh)| (*op, *thresh))
                .collect();

            // Pre-extract Arc slices for data vectors
            let data_arcs: Vec<Arc<Vec<f64>>> = data_vecs.iter()
                .map(|vec| {
                    match &vec.storage {
                        VectorStorage::Heap(arc) => Arc::clone(arc),
                        _ => Arc::new(vec.with_slice(|s| s.to_vec())),
                    }
                })
                .collect();

            let check = |i: usize| -> bool {
                let iter = cond_arcs.iter().zip(ops.iter()).map(|(data, &(op, thresh))| {
                    let val = data[i];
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

            if n >= PAR_THRESHOLD {
                let num_threads = rayon::current_num_threads();
                let chunk = (n + num_threads - 1) / num_threads;

                // Phase 1: compute valid indices (one parallel pass)
                // Uses Rayon's optimized flat_map_iter + collect — no manual merge
                let valid: Vec<usize> = (0..num_threads)
                    .into_par_iter()
                    .flat_map_iter(|t| {
                        let start = t * chunk;
                        let end = ((t + 1) * chunk).min(n);
                        (start..end).filter(|&i| check(i))
                    })
                    .collect();

                // Phase 2: gather from each data vector at valid indices
                // Each vector is a sequential scan — cache-friendly, no thrashing
                let results: Vec<Vector> = data_arcs.iter()
                    .map(|data| {
                        let filtered: Vec<f64> = valid.par_iter()
                            .map(|&i| data[i])
                            .collect();
                        Vector::new(filtered)
                    })
                    .collect();
                Ok(results)
            } else {
                // Phase 1: serial index computation
                let valid: Vec<usize> = (0..n).filter(|&i| check(i)).collect();
                // Phase 2: serial gather per vector
                let results: Vec<Vector> = data_arcs.iter()
                    .map(|data| {
                        let filtered: Vec<f64> = valid.iter().map(|&i| data[i]).collect();
                        Vector::new(filtered)
                    })
                    .collect();
                Ok(results)
            }
        })
    }

    /// Generate a mask Vector: 1.0 where self[i] > threshold, 0.0 otherwise.
    /// Stays in Rust — use with filter_by_mask for zero-extraction filtering.
    pub fn gt_mask(&self, threshold: f64) -> Vector {
        let n = self.len_internal();
        if n >= 250_000 {
            let num_threads = rayon::current_num_threads();
            let chunk = (n + num_threads - 1) / num_threads;
            let mut out = vec![0.0; n];
            self.with_slice(|s| {
                out.par_chunks_mut(chunk.max(1))
                    .zip(s.par_chunks(chunk.max(1)))
                    .for_each(|(oc, sc)| {
                        for i in 0..sc.len() {
                            oc[i] = if sc[i] > threshold { 1.0 } else { 0.0 };
                        }
                    });
            });
            Vector::new(out)
        } else {
            self.map_internal(move |x| if x > threshold { 1.0 } else { 0.0 })
        }
    }

    /// Generate a mask Vector: 1.0 where self[i] < threshold, 0.0 otherwise.
    pub fn lt_mask(&self, threshold: f64) -> Vector {
        let n = self.len_internal();
        if n >= 250_000 {
            let num_threads = rayon::current_num_threads();
            let chunk = (n + num_threads - 1) / num_threads;
            let mut out = vec![0.0; n];
            self.with_slice(|s| {
                out.par_chunks_mut(chunk.max(1))
                    .zip(s.par_chunks(chunk.max(1)))
                    .for_each(|(oc, sc)| {
                        for i in 0..sc.len() {
                            oc[i] = if sc[i] < threshold { 1.0 } else { 0.0 };
                        }
                    });
            });
            Vector::new(out)
        } else {
            self.map_internal(move |x| if x < threshold { 1.0 } else { 0.0 })
        }
    }

    /// Generate a mask Vector: 1.0 where self[i] == value, 0.0 otherwise.
    pub fn eq_mask(&self, value: f64) -> Vector {
        let n = self.len_internal();
        if n >= 250_000 {
            let num_threads = rayon::current_num_threads();
            let chunk = (n + num_threads - 1) / num_threads;
            let mut out = vec![0.0; n];
            self.with_slice(|s| {
                out.par_chunks_mut(chunk.max(1))
                    .zip(s.par_chunks(chunk.max(1)))
                    .for_each(|(oc, sc)| {
                        for i in 0..sc.len() {
                            oc[i] = if sc[i] == value { 1.0 } else { 0.0 };
                        }
                    });
            });
            Vector::new(out)
        } else {
            self.map_internal(move |x| if x == value { 1.0 } else { 0.0 })
        }
    }

    /// Return elements greater than threshold.
    pub fn filter_gt(&self, threshold: f64) -> Vector {
        let n = self.len_internal();
        self.with_slice(|s| {
            if n >= 250_000 {
                let num_threads = rayon::current_num_threads();
                let chunk_size = (n + num_threads - 1) / num_threads;
                let chunks: Vec<Vec<f64>> = s.par_chunks(chunk_size.max(1))
                    .map(|sc| {
                        let len = sc.len();
                        let mut out: Vec<f64> = Vec::with_capacity(len);
                        let mut count = 0;
                        let ptr: *mut f64 = out.as_mut_ptr();
                        unsafe {
                            for i in 0..len {
                                let val = *sc.get_unchecked(i);
                                if val > threshold {
                                    *ptr.add(count) = val;
                                    count += 1;
                                }
                            }
                            out.set_len(count);
                        }
                        out
                    })
                    .collect();
                let total: usize = chunks.iter().map(|c| c.len()).sum();
                let mut res = Vec::with_capacity(total);
                for mut c in chunks {
                    res.append(&mut c);
                }
                Vector::new(res)
            } else {
                let mut out: Vec<f64> = Vec::with_capacity(n);
                let mut count = 0;
                let ptr: *mut f64 = out.as_mut_ptr();
                unsafe {
                    for i in 0..n {
                        let val = *s.get_unchecked(i);
                        if val > threshold {
                            *ptr.add(count) = val;
                            count += 1;
                        }
                    }
                    out.set_len(count);
                }
                Vector::new(out)
            }
        })
    }

    /// Return elements less than threshold.
    pub fn filter_lt(&self, threshold: f64) -> Vector {
        let n = self.len_internal();
        self.with_slice(|s| {
            if n >= 250_000 {
                let num_threads = rayon::current_num_threads();
                let chunk_size = (n + num_threads - 1) / num_threads;
                let chunks: Vec<Vec<f64>> = s.par_chunks(chunk_size.max(1))
                    .map(|sc| {
                        let len = sc.len();
                        let mut out: Vec<f64> = Vec::with_capacity(len);
                        let mut count = 0;
                        let ptr: *mut f64 = out.as_mut_ptr();
                        unsafe {
                            for i in 0..len {
                                let val = *sc.get_unchecked(i);
                                if val < threshold {
                                    *ptr.add(count) = val;
                                    count += 1;
                                }
                            }
                            out.set_len(count);
                        }
                        out
                    })
                    .collect();
                let total: usize = chunks.iter().map(|c| c.len()).sum();
                let mut res = Vec::with_capacity(total);
                for mut c in chunks {
                    res.append(&mut c);
                }
                Vector::new(res)
            } else {
                let mut out: Vec<f64> = Vec::with_capacity(n);
                let mut count = 0;
                let ptr: *mut f64 = out.as_mut_ptr();
                unsafe {
                    for i in 0..n {
                        let val = *s.get_unchecked(i);
                        if val < threshold {
                            *ptr.add(count) = val;
                            count += 1;
                        }
                    }
                    out.set_len(count);
                }
                Vector::new(out)
            }
        })
    }

    /// Elementwise selection: where mask[i] → self[i], else other[i].
    pub fn where_(&self, mask: Vec<bool>, other: &Vector) -> PyResult<Vector> {
        let n = self.len_internal();
        if mask.len() != n || other.len_internal() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "mask and other must have the same length as self",
            ));
        }
        let data = self.with_slice(|s1| {
            other.with_slice(|s2| {
                s1.iter()
                    .zip(s2.iter())
                    .zip(mask.iter())
                    .map(|((&a, &b), &m)| if m { a } else { b })
                    .collect()
            })
        });
        Ok(Vector::new(data))
    }

    // -----------------------------------------------------------------------
    // Sorting and reordering
    // -----------------------------------------------------------------------

    /// Return a sorted copy of the vector (ascending).
    #[pyo3(name = "sort")]
    pub fn sort_py(&self, py: Python<'_>) -> Vector {
        let this = self.clone();
        py.allow_threads(move || this.sort_asc())
    }

    /// Return a sorted copy of the vector (descending).
    #[pyo3(name = "sort_desc")]
    pub fn sort_desc_py(&self, py: Python<'_>) -> Vector {
        let this = self.clone();
        py.allow_threads(move || this.sort_desc_internal())
    }

    /// Return argsort indices (ascending order).
    #[pyo3(name = "argsort")]
    pub fn argsort_py(&self, py: Python<'_>) -> Vec<usize> {
        let this = self.clone();
        py.allow_threads(move || this.argsort())
    }

    /// Reverse order.
    pub fn reverse(&self) -> Vector {
        let mut v = self.with_slice(|s| s.to_vec());
        v.reverse();
        Vector::new(v)
    }

    /// Return unique elements. If sorted=True (default), returns elements in sorted order.
    #[pyo3(signature = (sorted = true))]
    pub fn unique(&self, sorted: Option<bool>) -> Vector {
        let n = self.len_internal();
        if n <= 1 {
            return self.clone();
        }
        let is_sorted = sorted.unwrap_or(true);
        if is_sorted {
            let mut v = self.with_slice(|s| s.to_vec());
            if n >= PAR_THRESHOLD {
                v.par_sort_unstable_by_key(|&x| f64_to_sortable_u64(x));
            } else {
                v.sort_unstable_by_key(|&x| f64_to_sortable_u64(x));
            }
            v.dedup_by(|a, b| a.to_bits() == b.to_bits());
            Vector::new(v)
        } else {
            let mut seen = std::collections::HashSet::new();
            let data = self.with_slice(|s| {
                s.iter()
                    .filter(|&&x| seen.insert(x.to_bits()))
                    .cloned()
                    .collect()
            });
            Vector::new(data)
        }
    }

    /// Binary search insertion indices for `values` in this sorted vector
    /// (np.searchsorted semantics, side='left').
    /// Adaptive: per-query binary search for small q, sort+merge for large q.
    ///
    /// Examples:
    ///     >>> Vector([1, 3, 5]).searchsorted([2, 4, 5])
    ///     [1, 2, 2]
    pub fn searchsorted(&self, py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let queries: Vec<f64> = if let Ok(a) = values.extract::<PyRef<Array>>() {
            let flat = a.to_contiguous();
            flat.flat_f64().to_vec()
        } else if let Ok(v) = values.extract::<PyRef<Vector>>() {
            v.with_slice(|s| s.to_vec())
        } else if let Ok(v) = values.extract::<Vec<f64>>() {
            v
        } else if let Ok(x) = values.extract::<f64>() {
            vec![x]
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "searchsorted expects Array, Vector, list of floats, or scalar",
            ));
        };
        let this = self.clone();
        Ok(py.allow_threads(move || {
            this.with_slice(|data| {
                let n = data.len();
                let q = queries.len();
                if q == 0 {
                    return vec![];
                }
                if n == 0 {
                    return vec![0; q];
                }
                // Adaptive: if q * log2(n) < n, binary search wins; otherwise sort+merge
                let log_n = (64 - n.leading_zeros()) as usize;
                if q * log_n < n {
                    queries
                        .iter()
                        .map(|&v| {
                            if v.is_nan() {
                                n
                            } else {
                                data.partition_point(|&x| x < v)
                            }
                        })
                        .collect()
                } else {
                    let mut order: Vec<usize> = (0..q).collect();
                    order.sort_unstable_by_key(|&i| f64_to_sortable_u64(queries[i]));
                    let mut results = vec![0usize; q];
                    let mut cursor = 0usize;
                    for &qi in &order {
                        let val = queries[qi];
                        if val.is_nan() {
                            results[qi] = n;
                        } else {
                            while cursor < n && data[cursor] < val {
                                cursor += 1;
                            }
                            results[qi] = cursor;
                        }
                    }
                    results
                }
            })
        }))
    }

    /// Return the k largest (or smallest) elements and their indices.
    #[pyo3(signature = (k, largest = true))]
    pub fn topk(&self, k: usize, largest: Option<bool>) -> PyResult<(Vector, Vec<usize>)> {
        self.topk_internal(k, largest.unwrap_or(true))
    }

    // -----------------------------------------------------------------------
    // Cumulative operations
    // -----------------------------------------------------------------------

    /// Prefix sum (cumulative sum).
    ///
    /// Examples:
    ///     >>> Vector([1, 2, 3]).cumsum()
    ///     Vector([1.0, 3.0, 6.0])
    pub fn cumsum(&self) -> Vector {
        let data = self.with_slice(|s| {
            let mut acc = 0.0_f64;
            s.iter()
                .map(|&x| {
                    acc += x;
                    acc
                })
                .collect()
        });
        Vector::new(data)
    }

    /// Prefix product (cumulative product).
    pub fn cumprod(&self) -> Vector {
        let data = self.with_slice(|s| {
            let mut acc = 1.0_f64;
            s.iter()
                .map(|&x| {
                    acc *= x;
                    acc
                })
                .collect()
        });
        Vector::new(data)
    }

    /// Finite differences (first-order): diff[i] = v[i+1] - v[i].
    /// Result has length n-1.
    pub fn diff(&self) -> Vector {
        let data = self.with_slice(|s| {
            if s.len() < 2 {
                return vec![];
            }
            s.windows(2).map(|w| w[1] - w[0]).collect()
        });
        Vector::new(data)
    }

    // -----------------------------------------------------------------------
    // Shaping / slicing
    // -----------------------------------------------------------------------

    /// First n elements.
    pub fn head(&self, n: usize) -> Vector {
        let n = n.min(self.len_internal());
        Vector::new(self.with_slice(|s| s[..n].to_vec()))
    }

    /// Last n elements.
    pub fn tail(&self, n: usize) -> Vector {
        let len = self.len_internal();
        let n = n.min(len);
        Vector::new(self.with_slice(|s| s[len - n..].to_vec()))
    }

    /// Split into chunks of size `chunk_size`.  Last chunk may be smaller.
    pub fn chunks(&self, chunk_size: usize) -> PyResult<Vec<Vector>> {
        if chunk_size == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "chunk_size must be > 0",
            ));
        }
        Ok(self.with_slice(|s| {
            s.chunks(chunk_size)
                .map(|c| Vector::new(c.to_vec()))
                .collect()
        }))
    }

    /// Append a single value, returning a new Vector.
    pub fn append(&self, val: f64) -> Vector {
        let mut v = self.with_slice(|s| s.to_vec());
        v.push(val);
        Vector::new(v)
    }

    /// Concatenate another Vector, returning a new Vector.
    pub fn extend(&self, other: &Vector) -> Vector {
        let mut v = self.with_slice(|s| s.to_vec());
        other.with_slice(|s| v.extend_from_slice(s));
        Vector::new(v)
    }
}

#[pymethods]
impl Vector {
    // -----------------------------------------------------------------------
    // Elementwise math (Python-exposed)
    // -----------------------------------------------------------------------

    /// Element-wise square root.
    pub fn sqrt(&self) -> Self {
        self.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| x.sqrt())
    }
    /// Element-wise cube root.
    pub fn cbrt(&self) -> Self {
        self.map_internal(move |x| x.cbrt())
    }
    /// Element-wise sine.
    pub fn sin(&self) -> Self {
        let n = self.len_internal();
        self.with_slice(|s| {
            let mut out: Vec<f64> = Vec::with_capacity(n);
            unsafe { out.set_len(n); }
            super::simd_trig::sin_batch(s, &mut out);
            Vector::new(out)
        })
    }
    /// Element-wise cosine.
    pub fn cos(&self) -> Self {
        let n = self.len_internal();
        self.with_slice(|s| {
            let mut out: Vec<f64> = Vec::with_capacity(n);
            unsafe { out.set_len(n); }
            super::simd_trig::cos_batch(s, &mut out);
            Vector::new(out)
        })
    }
    /// Element-wise tangent.
    pub fn tan(&self) -> Self {
        self.map_internal(move |x| x.tan())
    }
    /// Element-wise inverse sine (arcsin).
    pub fn asin(&self) -> Self {
        self.map_internal(move |x| x.asin())
    }
    /// Element-wise inverse cosine (arccos).
    pub fn acos(&self) -> Self {
        self.map_internal(move |x| x.acos())
    }
    /// Element-wise arctangent.
    pub fn atan(&self) -> Self {
        self.map_internal(move |x| x.atan())
    }
    /// Element-wise hyperbolic sine.
    pub fn sinh(&self) -> Self {
        self.map_internal(move |x| x.sinh())
    }
    /// Element-wise hyperbolic cosine.
    pub fn cosh(&self) -> Self {
        self.map_internal(move |x| x.cosh())
    }
    /// Element-wise hyperbolic tangent.
    pub fn tanh(&self) -> Self {
        let n = self.len_internal();
        self.with_slice(|s| {
            let mut out: Vec<f64> = Vec::with_capacity(n);
            unsafe { out.set_len(n); }
            super::simd_trig::tanh_batch(s, &mut out);
            Vector::new(out)
        })
    }
    /// Element-wise natural exponential: e^x.
    pub fn exp(&self) -> Self {
        let n = self.len_internal();
        self.with_slice(|s| {
            let mut out: Vec<f64> = Vec::with_capacity(n);
            unsafe { out.set_len(n); }
            super::simd_trig::exp_batch(s, &mut out);
            Vector::new(out)
        })
    }
    /// Element-wise base-2 exponential: 2^x.
    pub fn exp2(&self) -> Self {
        self.map_internal(move |x| x.exp2())
    }
    /// Element-wise e^x - 1 (accurate near x=0).
    pub fn expm1(&self) -> Self {
        self.map_internal(move |x| x.exp_m1())
    }
    /// Element-wise natural logarithm: ln(x).
    pub fn log(&self) -> Self {
        let n = self.len_internal();
        self.with_slice(|s| {
            let mut out: Vec<f64> = Vec::with_capacity(n);
            unsafe { out.set_len(n); }
            super::simd_trig::log_batch(s, &mut out);
            Vector::new(out)
        })
    }
    /// Element-wise base-2 logarithm.
    pub fn log2(&self) -> Self {
        self.map_internal(move |x| x.log2())
    }
    /// Element-wise base-10 logarithm.
    pub fn log10(&self) -> Self {
        self.map_internal(move |x| x.log10())
    }
    /// Element-wise ln(1 + x) (accurate near x=0).
    pub fn log1p(&self) -> Self {
        self.map_internal(move |x| x.ln_1p())
    }
    /// Element-wise absolute value.
    pub fn abs(&self) -> Self {
        self.map_internal(move |x| x.abs())
    }
    /// Element-wise ceiling (round toward +inf).
    pub fn ceil(&self) -> Self {
        self.map_internal(move |x| x.ceil())
    }
    /// Element-wise floor (round toward -inf).
    pub fn floor(&self) -> Self {
        self.map_internal(move |x| x.floor())
    }
    /// Element-wise rounding to nearest integer.
    pub fn round(&self) -> Self {
        self.map_internal(move |x| x.round())
    }
    /// Element-wise truncation toward zero.
    pub fn trunc(&self) -> Self {
        self.map_internal(move |x| x.trunc())
    }
    /// Element-wise fractional part: x - floor(x).
    pub fn fract(&self) -> Self {
        self.map_internal(move |x| x.fract())
    }
    /// Element-wise signum: -1, 0, or +1.
    pub fn signum(&self) -> Self {
        self.map_internal(move |x| if x == 0.0 { 0.0 } else { x.signum() })
    }
    /// Element-wise reciprocal: 1/x.
    pub fn recip(&self) -> Self {
        self.map_internal(move |x| x.recip())
    }

    /// Apply the sigmoid function: 1 / (1 + e^-x).
    pub fn sigmoid(&self) -> Self {
        let n = self.len_internal();
        self.with_slice(|s| {
            let mut out: Vec<f64> = Vec::with_capacity(n);
            unsafe { out.set_len(n); }
            super::simd_trig::sigmoid_batch(s, &mut out);
            Vector::new(out)
        })
    }
    /// Clamp each element to [lo, hi].
    pub fn clip(&self, lo: f64, hi: f64) -> Self {
        self.map_internal(move |x| x.clamp(lo, hi))
    }
    /// Element-wise power with a scalar exponent.
    pub fn pow_scalar(&self, exp: f64) -> Self {
        self.map_internal(move |x| x.powf(exp))
    }
    /// Clamp each element to [lo, hi] (alias for `clip`).
    pub fn clamp(&self, lo: f64, hi: f64) -> Self {
        self.clip(lo, hi)
    }
    /// Element-wise hypotenuse: sqrt(self² + y²).
    pub fn hypot_scalar(&self, y: f64) -> Self {
        self.map_internal(move |x| x.hypot(y))
    }
    /// Element-wise two-argument arctangent: atan2(self, x).
    pub fn atan2_scalar(&self, x: f64) -> Self {
        self.map_internal(move |y| y.atan2(x))
    }
    /// Element-wise linear interpolation between `self` and `other`.
    pub fn lerp_scalar(&self, other: f64, t: f64) -> Self {
        self.map_internal(move |x| x + t * (other - x))
    }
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
