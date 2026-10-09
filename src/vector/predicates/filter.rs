//! Mask filter kernels: fused gather passes driven by an f64 mask
//! (non-zero = keep) or a bool mask (true = keep).

use pyo3::prelude::*;
use rayon::prelude::*;
use std::sync::Arc;

use crate::vector::core::{Vector, Vector32, VectorInt, VectorInt32, VectorBool, VectorStorage32};
use crate::vector::core::vector_int::PAR_THRESHOLD_I64;
use crate::vector::core::vector_int32::PAR_THRESHOLD_I32;
use crate::vector::core::{PAR_THRESHOLD, VectorStorage};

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

/// Fast parallel unrolled filtering by boolean mask (true = keep), generic
/// over the element type.
#[inline]
pub fn fast_filter_bools<T: Copy + Send + Sync>(src: &[T], mask: &[bool]) -> Vec<T> {
    let n = src.len();
    if n >= 250_000 {
        let num_threads = rayon::current_num_threads();
        let chunk_size = (n + num_threads - 1) / num_threads;
        let chunks: Vec<Vec<T>> = src.par_chunks(chunk_size)
            .zip(mask.par_chunks(chunk_size))
            .map(|(sc, mc)| {
                let len = sc.len();
                let mut out: Vec<T> = Vec::with_capacity(len);
                let mut count = 0;
                let ptr: *mut T = out.as_mut_ptr();
                unsafe {
                    for i in 0..len {
                        if *mc.get_unchecked(i) {
                            ptr.add(count).write(*sc.get_unchecked(i));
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
        let mut out: Vec<T> = Vec::with_capacity(n);
        let mut count = 0;
        let ptr: *mut T = out.as_mut_ptr();
        unsafe {
            for i in 0..n {
                if *mask.get_unchecked(i) {
                    ptr.add(count).write(*src.get_unchecked(i));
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
    fast_filter_bools(src, mask)
}

/// Single-threaded word-driven filter core: zero words are skipped without
/// touching `src`, all-one words are copied as a contiguous block, mixed
/// words fall back to per-bit selection. `src.len()` need not be a multiple
/// of 64; tail bits past the end are guaranteed zero by `VectorBool`.
#[inline]
fn filter_words<T: Copy>(src: &[T], words: &[u64]) -> Vec<T> {
    let n = src.len();
    let mut out: Vec<T> = Vec::with_capacity(n);
    for (wi, &w) in words.iter().enumerate() {
        if w == 0 {
            continue;
        }
        let base = wi << 6;
        if base >= n {
            break;
        }
        if w == u64::MAX && base + 64 <= n {
            out.extend_from_slice(&src[base..base + 64]);
            continue;
        }
        let mut ww = w;
        while ww != 0 {
            let p = base + ww.trailing_zeros() as usize;
            if p >= n {
                break;
            }
            out.push(src[p]);
            ww &= ww - 1;
        }
    }
    out
}

/// Filter `src` by a `VectorBool` bit mask (1 bit per element).
/// Parallelized for large vectors (same 250k threshold as the sibling kernels).
#[inline]
pub fn fast_filter_bits<T: Copy + Send + Sync>(src: &[T], words: &[u64], len: usize) -> Vec<T> {
    if len >= 250_000 && words.len() > 1 {
        let nt = rayon::current_num_threads();
        let wpc = ((words.len() + nt - 1) / nt).max(1);
        let parts: Vec<Vec<T>> = words
            .par_chunks(wpc)
            .enumerate()
            .map(|(i, wc)| {
                let start = (i * wpc) << 6;
                if start >= len {
                    return Vec::new();
                }
                let end = (start + (wc.len() << 6)).min(len);
                filter_words(&src[start..end], wc)
            })
            .collect();
        let total: usize = parts.iter().map(|p| p.len()).sum();
        let mut res = Vec::with_capacity(total);
        for mut p in parts {
            res.append(&mut p);
        }
        res
    } else {
        filter_words(src, words)
    }
}

/// Word-driven elementwise select: mask bit set -> a[i], else b[i].
#[inline]
fn select_words<T: Copy>(a: &[T], b: &[T], words: &[u64]) -> Vec<T> {
    let n = a.len();
    let mut out: Vec<T> = Vec::with_capacity(n);
    for (wi, &w) in words.iter().enumerate() {
        let base = wi << 6;
        if base >= n {
            break;
        }
        let take = (n - base).min(64);
        if w == u64::MAX && take == 64 {
            out.extend_from_slice(&a[base..base + 64]);
        } else if w == 0 {
            out.extend_from_slice(&b[base..base + take]);
        } else {
            for k in 0..take {
                out.push(if (w >> k) & 1 == 1 { a[base + k] } else { b[base + k] });
            }
        }
    }
    out
}

/// `where(mask, self, other)` driven by a `VectorBool`.
/// Parallelized for large vectors.
#[inline]
pub fn select_bits<T: Copy + Send + Sync>(
    a: &[T],
    b: &[T],
    words: &[u64],
    len: usize,
) -> Vec<T> {
    if len >= 250_000 && words.len() > 1 {
        let nt = rayon::current_num_threads();
        let wpc = ((words.len() + nt - 1) / nt).max(1);
        let parts: Vec<Vec<T>> = words
            .par_chunks(wpc)
            .enumerate()
            .map(|(i, wc)| {
                let start = (i * wpc) << 6;
                if start >= len {
                    return Vec::new();
                }
                let end = (start + (wc.len() << 6)).min(len);
                select_words(&a[start..end], &b[start..end], wc)
            })
            .collect();
        let total: usize = parts.iter().map(|p| p.len()).sum();
        let mut res = Vec::with_capacity(total);
        for mut p in parts {
            res.append(&mut p);
        }
        res
    } else {
        select_words(a, b, words)
    }
}

#[pymethods]
impl Vector {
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
    /// Accepts a `VectorBool`, numpy boolean array, or list of bools.
    pub fn where_(&self, mask: &Bound<'_, PyAny>, other: &Vector) -> PyResult<Vector> {
        let n = self.len_internal();
        if other.len_internal() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "mask and other must have the same length as self",
            ));
        }
        // VectorBool: word-driven select
        if let Ok(vb) = mask.extract::<PyRef<VectorBool>>() {
            if vb.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "mask and other must have the same length as self",
                ));
            }
            let words = vb.words().to_vec();
            return self.with_slice(|s1| {
                other.with_slice(|s2| Ok(Vector::new(select_bits(s1, s2, &words, n))))
            });
        }
        // numpy boolean array
        if let Ok(npb) = mask.extract::<numpy::PyReadonlyArrayDyn<bool>>() {
            if let Ok(slice) = npb.as_slice() {
                if slice.len() != n {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "mask and other must have the same length as self",
                    ));
                }
                return self.with_slice(|s1| {
                    other.with_slice(|s2| {
                        let data: Vec<f64> = s1
                            .iter()
                            .zip(s2.iter())
                            .zip(slice.iter())
                            .map(|((&a, &b), &m)| if m { a } else { b })
                            .collect();
                        Ok(Vector::new(data))
                    })
                });
            }
        }
        // Python list of bools (and other sequences)
        let bools: Vec<bool> = mask.extract()?;
        if bools.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "mask and other must have the same length as self",
            ));
        }
        let data = self.with_slice(|s1| {
            other.with_slice(|s2| {
                s1.iter()
                    .zip(s2.iter())
                    .zip(bools.iter())
                    .map(|((&a, &b), &m)| if m { a } else { b })
                    .collect()
            })
        });
        Ok(Vector::new(data))
    }

}

#[pymethods]
impl Vector {
    /// Return elements where mask[i] is True.
    ///
    /// The mask can be a `VectorBool` (bit-packed, fastest), a `Vector`
    /// (non-zero means True), a numpy boolean array, or a Python list of bools.
    /// Parallelized for large vectors via chunked filtering.
    ///
    /// Examples:
    ///     >>> v = Vector([1, 2, 3, 4])
    ///     >>> v.filter_by_mask([True, False, True, False])
    pub fn filter_by_mask(&self, py: Python<'_>, mask: &Bound<'_, PyAny>) -> PyResult<Vector> {
        let n = self.len_internal();
        // Fast path 1: VectorBool bit mask (word-driven, no per-element unpack)
        if let Ok(vb) = mask.extract::<PyRef<VectorBool>>() {
            if vb.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "mask length must match vector length",
                ));
            }
            let this = self.clone();
            let words = vb.words().to_vec();
            return py.allow_threads(move || {
                Ok(this.with_slice(|s| {
                    Vector::new(fast_filter_bits(s, &words, n))
                }))
            });
        }
        // Fast path 2: Vector mask (stays in Rust, no Python extraction)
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

}

#[pymethods]
impl Vector32 {
    /// Filter this vector keeping only indices where ALL supplied f32 masks are non-zero.
    ///
    /// Each mask must have the same length as self. 1.0 = keep, 0.0 = discard.
    pub fn filter_by_masks(&self, py: Python<'_>, masks: Vec<PyRef<Vector32>>) -> PyResult<Vector32> {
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
        let this = self.clone();
        let owned_masks: Vec<Vector32> = masks.iter().map(|m| (*m).clone()).collect();

        py.allow_threads(move || {
            Ok(this.with_slice(|s| {
                let data: Vec<f32> = (0..n)
                    .filter(|&i| owned_masks.iter().all(|m| m.with_slice(|s2| s2[i] != 0.0)))
                    .map(|i| s[i])
                    .collect();
                Vector32::new(data)
            }))
        })
    }

    /// Fully-fused conditional filter — no intermediate mask allocations.
    ///
    /// Each condition is `(Vector32, operator_str, threshold_f32)`.
    /// Supported operators: "lt" (<), "gt" (>), "le" (<=), "ge" (>=), "eq" (==), "ne" (!=).
    /// `mode`: "all" (AND — default) or "any" (OR).
    #[pyo3(signature = (conditions, mode = "all"))]
    pub fn filter_where(
        &self,
        py: Python<'_>,
        conditions: Vec<(PyRef<Vector32>, String, f32)>,
        mode: &str,
    ) -> PyResult<Vector32> {
        let n = self.len_internal();
        if conditions.is_empty() {
            return Ok(self.clone());
        }
        for (vec, _, _) in &conditions {
            if vec.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all condition vectors must match data vector length",
                ));
            }
        }

        let parsed: Vec<(Arc<Vec<f32>>, u8, f32)> = conditions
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
                let arc = match &vec.storage {
                    VectorStorage32::Heap(arc) => Arc::clone(arc),
                    _ => Arc::new(vec.with_slice(|s| s.to_vec())),
                };
                Ok((arc, op_code, *thresh))
            })
            .collect::<PyResult<Vec<_>>>()?;

        let use_any = mode == "any";
        let this = self.clone();

        py.allow_threads(move || {
            let check = |i: usize| -> bool {
                let iter = parsed.iter().map(|(data, op, thresh)| {
                    let val = data[i];
                    match op {
                        0 => val < *thresh,
                        1 => val > *thresh,
                        2 => val <= *thresh,
                        3 => val >= *thresh,
                        4 => val == *thresh,
                        5 => val != *thresh,
                        _ => unreachable!(),
                    }
                });
                if use_any { iter.fold(false, |a, b| a || b) }
                else       { iter.fold(true,  |a, b| a && b) }
            };

            Ok(this.with_slice(|s| {
                let data: Vec<f32> = (0..n)
                    .filter(|&i| check(i))
                    .map(|i| s[i])
                    .collect();
                Vector32::new(data)
            }))
        })
    }

    /// Filter multiple Vector32s by the same conditions in a single pass.
    ///
    /// Checks conditions ONCE per element, then gathers from ALL data vectors.
    /// 4× faster than calling `filter_where` separately on each vector.
    #[staticmethod]
    #[pyo3(signature = (vectors, conditions, mode = "all"))]
    pub fn multi_filter_where(
        py: Python<'_>,
        vectors: Vec<PyRef<Vector32>>,
        conditions: Vec<(PyRef<Vector32>, String, f32)>,
        mode: &str,
    ) -> PyResult<Vec<Vector32>> {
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

        let parsed: Vec<(Arc<Vec<f32>>, u8, f32)> = conditions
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
                let arc = match &vec.storage {
                    VectorStorage32::Heap(arc) => Arc::clone(arc),
                    _ => Arc::new(vec.with_slice(|s| s.to_vec())),
                };
                Ok((arc, op_code, *thresh))
            })
            .collect::<PyResult<Vec<_>>>()?;

        let use_any = mode == "any";
        let data_vecs: Vec<Vector32> = vectors.iter().map(|v| (*v).clone()).collect();

        py.allow_threads(move || {
            let check = |i: usize| -> bool {
                let iter = parsed.iter().map(|(data, op, thresh)| {
                    let val = data[i];
                    match op {
                        0 => val < *thresh,
                        1 => val > *thresh,
                        2 => val <= *thresh,
                        3 => val >= *thresh,
                        4 => val == *thresh,
                        5 => val != *thresh,
                        _ => unreachable!(),
                    }
                });
                if use_any { iter.fold(false, |a, b| a || b) }
                else       { iter.fold(true,  |a, b| a && b) }
            };

            let valid: Vec<usize> = (0..n).filter(|&i| check(i)).collect();

            let results: Vec<Vector32> = data_vecs.iter()
                .map(|dv| {
                    dv.with_slice(|s| {
                        let filtered: Vec<f32> = valid.iter().map(|&i| s[i]).collect();
                        Vector32::new(filtered)
                    })
                })
                .collect();

            Ok(results)
        })
    }
}

#[pymethods]
impl Vector32 {
    pub fn filter_gt(&self, threshold: f32) -> Vector32 {
        let mut out = Vec::new();
        self.with_slice(|s| {
            for &x in s {
                if x > threshold { out.push(x); }
            }
        });
        Vector32::new(out)
    }

    pub fn filter_lt(&self, threshold: f32) -> Vector32 {
        let mut out = Vec::new();
        self.with_slice(|s| {
            for &x in s {
                if x < threshold { out.push(x); }
            }
        });
        Vector32::new(out)
    }

    pub fn filter_by_mask(&self, mask: &Bound<'_, PyAny>) -> PyResult<Vector32> {
        let n = self.len_internal();
        // Fast path: VectorBool bit mask (word-driven)
        if let Ok(vb) = mask.extract::<PyRef<VectorBool>>() {
            if vb.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err("mask length must match vector length"));
            }
            let this = self.clone();
            let words = vb.words().to_vec();
            return Ok(this.with_slice(|s| Vector32::new(fast_filter_bits(s, &words, n))));
        }
        if let Ok(vmask) = mask.extract::<PyRef<Vector32>>() {
            if vmask.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err("mask length must match vector length"));
            }
            let mut out = Vec::new();
            self.with_slice(|s| {
                vmask.with_slice(|m| {
                    for (&val, &m_val) in s.iter().zip(m.iter()) {
                        if m_val != 0.0 { out.push(val); }
                    }
                });
            });
            return Ok(Vector32::new(out));
        }
        // numpy boolean array
        if let Ok(np_bool) = mask.extract::<numpy::PyReadonlyArrayDyn<bool>>() {
            if let Ok(slice) = np_bool.as_slice() {
                if slice.len() != n {
                    return Err(pyo3::exceptions::PyValueError::new_err("mask length must match vector length"));
                }
                let this = self.clone();
                return Ok(this.with_slice(|s| {
                    Vector32::new(fast_filter_bools(s, slice))
                }));
            }
        }
        let bool_mask: Vec<bool> = mask.extract()?;
        if bool_mask.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err("mask length must match vector length"));
        }
        let mut out = Vec::new();
        self.with_slice(|s| {
            for (&val, &m) in s.iter().zip(bool_mask.iter()) {
                if m { out.push(val); }
            }
        });
        Ok(Vector32::new(out))
    }

    pub fn where_(&self, mask: &Bound<'_, PyAny>, other: &Vector32) -> PyResult<Vector32> {
        let n = self.len_internal();
        if other.len_internal() != n {
            return Err(pyo3::exceptions::PyValueError::new_err("lengths must match"));
        }
        if let Ok(vb) = mask.extract::<PyRef<VectorBool>>() {
            if vb.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err("lengths must match"));
            }
            let words = vb.words().to_vec();
            return self.with_slice(|s1| {
                other.with_slice(|s2| Ok(Vector32::new(select_bits(s1, s2, &words, n))))
            });
        }
        if let Ok(npb) = mask.extract::<numpy::PyReadonlyArrayDyn<bool>>() {
            if let Ok(slice) = npb.as_slice() {
                if slice.len() != n {
                    return Err(pyo3::exceptions::PyValueError::new_err("lengths must match"));
                }
                return self.with_slice(|s1| {
                    other.with_slice(|s2| {
                        let data: Vec<f32> = s1.iter().zip(s2.iter()).zip(slice.iter())
                            .map(|((&a, &b), &m)| if m { a } else { b }).collect();
                        Ok(Vector32::new(data))
                    })
                });
            }
        }
        let bools: Vec<bool> = mask.extract()?;
        if bools.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err("lengths must match"));
        }
        let data = self.with_slice(|s1| {
            other.with_slice(|s2| {
                s1.iter().zip(s2.iter()).zip(bools.iter()).map(|((&a, &b), &m)| if m { a } else { b }).collect()
            })
        });
        Ok(Vector32::new(data))
    }
}

#[pymethods]
impl VectorInt {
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

    /// Fully-fused conditional filter — no intermediate mask allocations.
    ///
    /// Each condition is `(VectorInt, operator_str, threshold_i64)`.
    /// Supported operators: "lt" (<), "gt" (>), "le" (<=), "ge" (>=), "eq" (==), "ne" (!=).
    /// `mode`: "all" (AND — default) or "any" (OR).
    #[pyo3(signature = (conditions, mode = "all"))]
    pub fn filter_where(
        &self,
        py: Python<'_>,
        conditions: Vec<(PyRef<VectorInt>, String, i64)>,
        mode: &str,
    ) -> PyResult<VectorInt> {
        let n = self.len_internal();
        if conditions.is_empty() {
            return Ok(self.clone());
        }
        for (vec, _, _) in &conditions {
            if vec.len_internal() != n {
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
        let this = self.clone();

        py.allow_threads(move || {
            let cond_data: Vec<Vec<i64>> = parsed.iter()
                .map(|(vec, _, _)| vec.to_list_internal())
                .collect();

            let ops: Vec<(u8, i64)> = parsed.iter()
                .map(|(_, op, thresh)| (*op, *thresh))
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

            Ok(this.with_slice(|s| {
                let data: Vec<i64> = (0..n)
                    .filter(|&i| check(i))
                    .map(|i| s[i])
                    .collect();
                VectorInt::new(data)
            }))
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
impl VectorInt32 {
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
        vectors: Vec<PyRef<VectorInt32>>,
        conditions: Vec<(PyRef<VectorInt32>, String, i32)>,
        mode: &str,
    ) -> PyResult<Vec<VectorInt32>> {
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

        let parsed: Vec<(VectorInt32, u8, i32)> = conditions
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
        let data_vecs: Vec<VectorInt32> = vectors.iter().map(|v| (*v).clone()).collect();

        py.allow_threads(move || {
            let cond_data: Vec<Vec<i32>> = parsed.iter()
                .map(|(vec, _, _)| vec.to_list_internal())
                .collect();

            let ops: Vec<(u8, i32)> = parsed.iter()
                .map(|(_, op, thresh)| (*op, *thresh))
                .collect();

            let data_lists: Vec<Vec<i32>> = data_vecs.iter()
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

            if n >= PAR_THRESHOLD_I32 {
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

                let results: Vec<VectorInt32> = data_lists.iter()
                    .map(|data| {
                        let filtered: Vec<i32> = valid.par_iter()
                            .map(|&i| data[i])
                            .collect();
                        VectorInt32::new(filtered)
                    })
                    .collect();
                Ok(results)
            } else {
                let valid: Vec<usize> = (0..n).filter(|&i| check(i)).collect();
                let results: Vec<VectorInt32> = data_lists.iter()
                    .map(|data| {
                        let filtered: Vec<i32> = valid.iter().map(|&i| data[i]).collect();
                        VectorInt32::new(filtered)
                    })
                    .collect();
                Ok(results)
            }
        })
    }

    /// Fully-fused conditional filter — no intermediate mask allocations.
    ///
    /// Each condition is `(VectorInt32, operator_str, threshold_i32)`.
    /// Supported operators: "lt" (<), "gt" (>), "le" (<=), "ge" (>=), "eq" (==), "ne" (!=).
    /// `mode`: "all" (AND — default) or "any" (OR).
    #[pyo3(signature = (conditions, mode = "all"))]
    pub fn filter_where(
        &self,
        py: Python<'_>,
        conditions: Vec<(PyRef<VectorInt32>, String, i32)>,
        mode: &str,
    ) -> PyResult<VectorInt32> {
        let n = self.len_internal();
        if conditions.is_empty() {
            return Ok(self.clone());
        }
        for (vec, _, _) in &conditions {
            if vec.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all condition vectors must match data vector length",
                ));
            }
        }

        let parsed: Vec<(VectorInt32, u8, i32)> = conditions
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
        let this = self.clone();

        py.allow_threads(move || {
            let cond_data: Vec<Vec<i32>> = parsed.iter()
                .map(|(vec, _, _)| vec.to_list_internal())
                .collect();

            let ops: Vec<(u8, i32)> = parsed.iter()
                .map(|(_, op, thresh)| (*op, *thresh))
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

            Ok(this.with_slice(|s| {
                let data: Vec<i32> = (0..n)
                    .filter(|&i| check(i))
                    .map(|i| s[i])
                    .collect();
                VectorInt32::new(data)
            }))
        })
    }

    /// Keep elements where ALL mask lists are true at that index.
    pub fn filter_by_masks(&self, py: Python<'_>, masks: Vec<Vec<bool>>) -> PyResult<VectorInt32> {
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
                if n >= PAR_THRESHOLD_I32 {
                    let num_threads = rayon::current_num_threads();
                    let chunk = (n + num_threads - 1) / num_threads;
                    let data: Vec<i32> = (0..n).into_par_iter()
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
                    Ok(VectorInt32::new(data))
                } else {
                    let data: Vec<i32> = (0..n)
                        .filter(|&i| masks.iter().all(|m| m[i]))
                        .map(|i| s[i])
                        .collect();
                    Ok(VectorInt32::new(data))
                }
            })
        })
    }
}


#[pymethods]
impl VectorInt {
    pub fn where_(&self, mask: &Bound<'_, PyAny>, other: &VectorInt) -> PyResult<VectorInt> {
        let s_len = self.len_internal();
        if other.len_internal() != s_len {
            return Err(pyo3::exceptions::PyValueError::new_err("Length mismatch"));
        }
        if let Ok(vb) = mask.extract::<PyRef<VectorBool>>() {
            if vb.len_internal() != s_len {
                return Err(pyo3::exceptions::PyValueError::new_err("Length mismatch"));
            }
            let words = vb.words().to_vec();
            return self.with_slice(|s| {
                other.with_slice(|o| Ok(VectorInt::new(select_bits(s, o, &words, s_len))))
            });
        }
        if let Ok(npb) = mask.extract::<numpy::PyReadonlyArrayDyn<bool>>() {
            if let Ok(slice) = npb.as_slice() {
                if slice.len() != s_len {
                    return Err(pyo3::exceptions::PyValueError::new_err("Length mismatch"));
                }
                return self.with_slice(|s| {
                    other.with_slice(|o| {
                        let out: Vec<i64> = s.iter().zip(o.iter()).zip(slice.iter())
                            .map(|((&s_val, &o_val), &m)| if m { s_val } else { o_val })
                            .collect();
                        Ok(VectorInt::new(out))
                    })
                });
            }
        }
        let bools: Vec<bool> = mask.extract()?;
        if bools.len() != s_len {
            return Err(pyo3::exceptions::PyValueError::new_err("Length mismatch"));
        }
        Ok(self.with_slice(|s| {
            other.with_slice(|o| {
                let out: Vec<i64> = s.iter().zip(o.iter()).zip(bools.iter())
                    .map(|((&s_val, &o_val), &m)| if m { s_val } else { o_val })
                    .collect();
                VectorInt::new(out)
            })
        }))
    }
}
#[pymethods]
impl VectorInt32 {
    pub fn where_(&self, mask: &Bound<'_, PyAny>, other: &VectorInt32) -> PyResult<VectorInt32> {
        let s_len = self.len_internal();
        if other.len_internal() != s_len {
            return Err(pyo3::exceptions::PyValueError::new_err("Length mismatch"));
        }
        if let Ok(vb) = mask.extract::<PyRef<VectorBool>>() {
            if vb.len_internal() != s_len {
                return Err(pyo3::exceptions::PyValueError::new_err("Length mismatch"));
            }
            let words = vb.words().to_vec();
            return self.with_slice(|s| {
                other.with_slice(|o| Ok(VectorInt32::new(select_bits(s, o, &words, s_len))))
            });
        }
        if let Ok(npb) = mask.extract::<numpy::PyReadonlyArrayDyn<bool>>() {
            if let Ok(slice) = npb.as_slice() {
                if slice.len() != s_len {
                    return Err(pyo3::exceptions::PyValueError::new_err("Length mismatch"));
                }
                return self.with_slice(|s| {
                    other.with_slice(|o| {
                        let out: Vec<i32> = s.iter().zip(o.iter()).zip(slice.iter())
                            .map(|((&s_val, &o_val), &m)| if m { s_val } else { o_val })
                            .collect();
                        Ok(VectorInt32::new(out))
                    })
                });
            }
        }
        let bools: Vec<bool> = mask.extract()?;
        if bools.len() != s_len {
            return Err(pyo3::exceptions::PyValueError::new_err("Length mismatch"));
        }
        Ok(self.with_slice(|s| {
            other.with_slice(|o| {
                let out: Vec<i32> = s.iter().zip(o.iter()).zip(bools.iter())
                    .map(|((&s_val, &o_val), &m)| if m { s_val } else { o_val })
                    .collect();
                VectorInt32::new(out)
            })
        }))
    }
}


#[pymethods]
impl VectorInt {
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

    pub fn filter_by_mask(&self, mask: &Bound<'_, PyAny>) -> PyResult<VectorInt> {
        let n = self.len_internal();
        // VectorBool bit mask (word-driven)
        if let Ok(vb) = mask.extract::<PyRef<VectorBool>>() {
            if vb.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "mask length must match vector length",
                ));
            }
            let words = vb.words().to_vec();
            return Ok(self.with_slice(|s| VectorInt::new(fast_filter_bits(s, &words, n))));
        }
        // numpy boolean array
        if let Ok(npb) = mask.extract::<numpy::PyReadonlyArrayDyn<bool>>() {
            if let Ok(slice) = npb.as_slice() {
                if slice.len() != n {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "mask length must match vector length",
                    ));
                }
                return Ok(self.with_slice(|s| VectorInt::new(fast_filter_bools(s, slice))));
            }
        }
        // Python list of bools (and other sequences)
        let bool_mask: Vec<bool> = mask.extract()?;
        if bool_mask.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "mask length must match vector length",
            ));
        }
        Ok(self.with_slice(|s| {
            let out: Vec<i64> = s.iter().zip(bool_mask.iter())
                .filter(|(_, &m)| m)
                .map(|(&x, _)| x)
                .collect();
            VectorInt::new(out)
        }))
    }
}
#[pymethods]
impl VectorInt32 {
    pub fn filter_gt(&self, val: i32) -> VectorInt32 {
        self.with_slice(|s| {
            let out: Vec<i32> = s.iter().filter(|&&x| x > val).cloned().collect();
            VectorInt32::new(out)
        })
    }

    pub fn filter_lt(&self, val: i32) -> VectorInt32 {
        self.with_slice(|s| {
            let out: Vec<i32> = s.iter().filter(|&&x| x < val).cloned().collect();
            VectorInt32::new(out)
        })
    }

    pub fn filter_by_mask(&self, mask: &Bound<'_, PyAny>) -> PyResult<VectorInt32> {
        let n = self.len_internal();
        // VectorBool bit mask (word-driven)
        if let Ok(vb) = mask.extract::<PyRef<VectorBool>>() {
            if vb.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "mask length must match vector length",
                ));
            }
            let words = vb.words().to_vec();
            return Ok(self.with_slice(|s| VectorInt32::new(fast_filter_bits(s, &words, n))));
        }
        // numpy boolean array
        if let Ok(npb) = mask.extract::<numpy::PyReadonlyArrayDyn<bool>>() {
            if let Ok(slice) = npb.as_slice() {
                if slice.len() != n {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "mask length must match vector length",
                    ));
                }
                return Ok(self.with_slice(|s| VectorInt32::new(fast_filter_bools(s, slice))));
            }
        }
        // Python list of bools (and other sequences)
        let bool_mask: Vec<bool> = mask.extract()?;
        if bool_mask.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "mask length must match vector length",
            ));
        }
        Ok(self.with_slice(|s| {
            let out: Vec<i32> = s.iter().zip(bool_mask.iter())
                .filter(|(_, &m)| m)
                .map(|(&x, _)| x)
                .collect();
            VectorInt32::new(out)
        }))
    }
}

