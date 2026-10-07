//! Sorting and reordering: sort, argsort, unique, topk.

use pyo3::prelude::*;
use rayon::prelude::*;

use crate::array::Array;
use crate::vector::core::Vector;
use crate::vector::core::{PAR_THRESHOLD, f64_to_sortable_u64};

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
