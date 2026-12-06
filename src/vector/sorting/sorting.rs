//! Sorting and reordering: sort, argsort, unique, topk.

use pyo3::prelude::*;
use rayon::prelude::*;

use crate::array::Array;
use crate::vector::core::{Vector, Vector32, VectorInt, VectorInt32};
use crate::vector::core::{PAR_THRESHOLD, f64_to_sortable_u64, f32_to_sortable_u32};
use crate::vector::core::vector32::PAR_THRESHOLD_F32;

#[pymethods]
impl Vector {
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

}

#[pymethods]
impl Vector32 {
    pub fn sort(&self) -> Vector32 {
        let mut out = self.to_list();
        if out.len() >= PAR_THRESHOLD_F32 {
            out.par_sort_unstable_by_key(|&x| f32_to_sortable_u32(x));
        } else {
            out.sort_unstable_by_key(|&x| f32_to_sortable_u32(x));
        }
        Vector32::new(out)
    }

    pub fn sort_desc(&self) -> Vector32 {
        let mut out = self.to_list();
        if out.len() >= PAR_THRESHOLD_F32 {
            out.par_sort_unstable_by(|a, b| f32_to_sortable_u32(*b).cmp(&f32_to_sortable_u32(*a)));
        } else {
            out.sort_unstable_by(|a, b| f32_to_sortable_u32(*b).cmp(&f32_to_sortable_u32(*a)));
        }
        Vector32::new(out)
    }

    pub fn argsort(&self) -> Vec<usize> {
        let n = self.len_internal();
        let mut indices: Vec<usize> = (0..n).collect();
        self.with_slice(|s| {
            indices.sort_unstable_by_key(|&i| f32_to_sortable_u32(s[i]));
        });
        indices
    }

    pub fn reverse(&self) -> Vector32 {
        let mut v = self.to_list();
        v.reverse();
        Vector32::new(v)
    }

    #[pyo3(signature = (sorted = None))]
    pub fn unique(&self, sorted: Option<bool>) -> Vector32 {
        let should_sort = sorted.unwrap_or(true);
        if should_sort {
            let mut data = self.to_list();
            data.par_sort_unstable_by_key(|&x| f32_to_sortable_u32(x));
            data.dedup_by(|a, b| a.to_bits() == b.to_bits());
            Vector32::new(data)
        } else {
            let mut seen = std::collections::HashSet::new();
            let mut out = Vec::new();
            self.with_slice(|s| {
                for &val in s {
                    if seen.insert(val.to_bits()) {
                        out.push(val);
                    }
                }
            });
            Vector32::new(out)
        }
    }

    #[pyo3(signature = (k, largest = true))]
    pub fn topk(&self, k: usize, largest: Option<bool>) -> PyResult<(Vector32, Vec<usize>)> {
        let n = self.len_internal();
        if k == 0 || n == 0 {
            return Ok((Vector32::new(vec![]), vec![]));
        }
        let k_clamped = k.min(n);
        let is_largest = largest.unwrap_or(true);
        let mut idx_val: Vec<(usize, f32)> = self.with_slice(|s| {
            s.iter().enumerate().map(|(i, &v)| (i, v)).collect()
        });
        if is_largest {
            idx_val.select_nth_unstable_by(k_clamped - 1, |a, b| {
                f32_to_sortable_u32(b.1).cmp(&f32_to_sortable_u32(a.1))
            });
            idx_val[..k_clamped].sort_unstable_by(|a, b| {
                f32_to_sortable_u32(b.1).cmp(&f32_to_sortable_u32(a.1))
            });
        } else {
            idx_val.select_nth_unstable_by(k_clamped - 1, |a, b| {
                f32_to_sortable_u32(a.1).cmp(&f32_to_sortable_u32(b.1))
            });
            idx_val[..k_clamped].sort_unstable_by(|a, b| {
                f32_to_sortable_u32(a.1).cmp(&f32_to_sortable_u32(b.1))
            });
        }
        let top_vals: Vec<f32> = idx_val[..k_clamped].iter().map(|x| x.1).collect();
        let top_indices: Vec<usize> = idx_val[..k_clamped].iter().map(|x| x.0).collect();
        Ok((Vector32::new(top_vals), top_indices))
    }

    /// Binary search insertion indices for `values` in this sorted vector
    /// (np.searchsorted semantics, side='left').
    /// Adaptive: per-query binary search for small q, sort+merge for large q.
    pub fn searchsorted(&self, py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let queries: Vec<f32> = if let Ok(a) = values.extract::<PyRef<Array>>() {
            let flat = a.to_contiguous();
            flat.flat_f64().iter().map(|&x| x as f32).collect()
        } else if let Ok(v) = values.extract::<PyRef<Vector32>>() {
            v.with_slice(|s| s.to_vec())
        } else if let Ok(v) = values.extract::<Vec<f32>>() {
            v
        } else if let Ok(x) = values.extract::<f32>() {
            vec![x]
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "searchsorted expects Array, Vector32, list of floats, or scalar",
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
                    order.sort_unstable_by_key(|&i| f32_to_sortable_u32(queries[i]));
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
}

    // -----------------------------------------------------------------------
    // Sorting, Dedup & Reordering
    // -----------------------------------------------------------------------


#[pymethods]
impl VectorInt {
    // ── Unique / TopK ───────────────────────────────────────────────────────

    pub fn unique(&self) -> VectorInt {
        self.with_slice(|s| {
            let mut sorted = s.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            VectorInt::new(sorted)
        })
    }

    pub fn topk(&self, k: usize) -> PyResult<(VectorInt, Vec<usize>)> {
        if k > self.len_internal() {
            return Err(pyo3::exceptions::PyValueError::new_err("k exceeds vector length"));
        }
        self.with_slice(|s| {
            let mut idx: Vec<usize> = (0..s.len()).collect();
            idx.sort_unstable_by(|&a, &b| s[b].cmp(&s[a]));
            let top_indices = idx[..k].to_vec();
            let top_values: Vec<i64> = top_indices.iter().map(|&i| s[i]).collect();
            Ok((VectorInt::new(top_values), top_indices))
        })
    }
}
#[pymethods]
impl VectorInt32 {
    // ── Unique / TopK ───────────────────────────────────────────────────────

    pub fn unique(&self) -> VectorInt32 {
        self.with_slice(|s| {
            let mut sorted = s.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            VectorInt32::new(sorted)
        })
    }

    pub fn topk(&self, k: usize) -> PyResult<(VectorInt32, Vec<usize>)> {
        if k > self.len_internal() {
            return Err(pyo3::exceptions::PyValueError::new_err("k exceeds vector length"));
        }
        self.with_slice(|s| {
            let mut idx: Vec<usize> = (0..s.len()).collect();
            idx.sort_unstable_by(|&a, &b| s[b].cmp(&s[a]));
            let top_indices = idx[..k].to_vec();
            let top_values: Vec<i32> = top_indices.iter().map(|&i| s[i]).collect();
            Ok((VectorInt32::new(top_values), top_indices))
        })
    }
}


#[pymethods]
impl VectorInt {
    // ── Sorting ─────────────────────────────────────────────────────────────

    pub fn sort(&self) -> VectorInt {
        self.with_slice(|s| {
            let mut out = s.to_vec();
            out.sort_unstable();
            VectorInt::new(out)
        })
    }

    pub fn sort_desc(&self) -> VectorInt {
        self.with_slice(|s| {
            let mut out = s.to_vec();
            out.sort_unstable_by(|a, b| b.cmp(a));
            VectorInt::new(out)
        })
    }

    pub fn argsort(&self) -> Vec<usize> {
        self.with_slice(|s| {
            let mut idx: Vec<usize> = (0..s.len()).collect();
            idx.sort_unstable_by(|&a, &b| s[a].cmp(&s[b]));
            idx
        })
    }

    pub fn reverse(&self) -> VectorInt {
        self.with_slice(|s| {
            let out: Vec<i64> = s.iter().rev().cloned().collect();
            VectorInt::new(out)
        })
    }

    /// Binary search insertion indices for `values` in this sorted vector
    /// (np.searchsorted semantics, side='left').
    /// Adaptive: per-query binary search for small q, sort+merge for large q.
    pub fn searchsorted(&self, py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let queries: Vec<i64> = if let Ok(v) = values.extract::<PyRef<VectorInt>>() {
            v.with_slice(|s| s.to_vec())
        } else if let Ok(v) = values.extract::<Vec<i64>>() {
            v
        } else if let Ok(x) = values.extract::<i64>() {
            vec![x]
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "searchsorted expects VectorInt, list of ints, or scalar",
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
                        .map(|&v| data.partition_point(|&x| x < v))
                        .collect()
                } else {
                    let mut order: Vec<usize> = (0..q).collect();
                    order.sort_unstable_by_key(|&i| queries[i]);
                    let mut results = vec![0usize; q];
                    let mut cursor = 0usize;
                    for &qi in &order {
                        let val = queries[qi];
                        while cursor < n && data[cursor] < val {
                            cursor += 1;
                        }
                        results[qi] = cursor;
                    }
                    results
                }
            })
        }))
    }
}
#[pymethods]
impl VectorInt32 {
    // ── Sorting ─────────────────────────────────────────────────────────────

    pub fn sort(&self) -> VectorInt32 {
        self.with_slice(|s| {
            let mut out = s.to_vec();
            out.sort_unstable();
            VectorInt32::new(out)
        })
    }

    pub fn sort_desc(&self) -> VectorInt32 {
        self.with_slice(|s| {
            let mut out = s.to_vec();
            out.sort_unstable_by(|a, b| b.cmp(a));
            VectorInt32::new(out)
        })
    }

    pub fn argsort(&self) -> Vec<usize> {
        self.with_slice(|s| {
            let mut idx: Vec<usize> = (0..s.len()).collect();
            idx.sort_unstable_by(|&a, &b| s[a].cmp(&s[b]));
            idx
        })
    }

    pub fn reverse(&self) -> VectorInt32 {
        self.with_slice(|s| {
            let out: Vec<i32> = s.iter().rev().cloned().collect();
            VectorInt32::new(out)
        })
    }

    /// Binary search insertion indices for `values` in this sorted vector
    /// (np.searchsorted semantics, side='left').
    /// Adaptive: per-query binary search for small q, sort+merge for large q.
    pub fn searchsorted(&self, py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let queries: Vec<i32> = if let Ok(v) = values.extract::<PyRef<VectorInt32>>() {
            v.with_slice(|s| s.to_vec())
        } else if let Ok(v) = values.extract::<Vec<i32>>() {
            v
        } else if let Ok(x) = values.extract::<i32>() {
            vec![x]
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "searchsorted expects VectorInt32, list of ints, or scalar",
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
                        .map(|&v| data.partition_point(|&x| x < v))
                        .collect()
                } else {
                    let mut order: Vec<usize> = (0..q).collect();
                    order.sort_unstable_by_key(|&i| queries[i]);
                    let mut results = vec![0usize; q];
                    let mut cursor = 0usize;
                    for &qi in &order {
                        let val = queries[qi];
                        while cursor < n && data[cursor] < val {
                            cursor += 1;
                        }
                        results[qi] = cursor;
                    }
                    results
                }
            })
        }))
    }
}


#[pyfunction]
#[pyo3(signature = (v, sorted = true))]
pub fn unique(v: &Vector, sorted: Option<bool>) -> Vector {
    v.unique(sorted)
}

#[pyfunction]
#[pyo3(signature = (v, k, largest = true))]
pub fn topk(v: &Vector, k: usize, largest: Option<bool>) -> PyResult<(Vector, Vec<usize>)> {
    v.topk(k, largest)
}

#[pyfunction]
pub fn sort(v: &Vector) -> Vector {
    v.sort_asc()
}

#[pyfunction]
pub fn argsort(v: &Vector) -> Vec<usize> {
    v.argsort()
}
