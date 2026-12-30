//! Reductions and statistics: internal Rust API (no GIL), GIL-releasing
//! Python wrappers, and cumulative operations.

use pyo3::prelude::*;
use rayon::prelude::*;
use std::sync::Arc;

use crate::vector::core::{Vector, Vector32, VectorInt, VectorInt32};
use crate::vector::core::VectorStorage;
use crate::vector::core::{PAR_THRESHOLD, f64_to_sortable_u64, f32_to_sortable_u32, fast_max_slice, fast_min_slice};
use crate::vector::core::vector32::PAR_THRESHOLD_F32;
use crate::vector::core::vector_int::PAR_THRESHOLD_I64;
use crate::vector::core::vector_int32::PAR_THRESHOLD_I32;

#[pymethods]
impl Vector {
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

    /// Alias of `cumsum()`.
    pub fn cumulative_sum(&self) -> Vector { self.cumsum() }

    /// Alias of `cumprod()`.
    pub fn cumulative_product(&self) -> Vector { self.cumprod() }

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

}

#[pymethods]
impl Vector {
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

    /// `a @ b` is the dot product of two vectors.
    pub fn __matmul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            return Ok(self.dot(&v)?.into_pyobject(py)?.into_any().unbind());
        }
        Ok(py.NotImplemented())
    }

    /// Dot product.
    #[pyo3(name = "dot")]
    pub fn dot_py(&self, py: Python<'_>, other: &Vector) -> PyResult<f64> {
        let this = self.clone();
        let other = other.clone();
        py.allow_threads(move || this.dot(&other))
    }

    /// Alias of `sum()`.
    pub fn vsum(&self) -> f64 { self.sum() }

    /// Alias of `min()`.
    pub fn vmin(&self) -> f64 { self.min() }

    /// Alias of `max()`.
    pub fn vmax(&self) -> f64 { self.max() }

}

impl Vector {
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
        let first = self.variance().sqrt();
        if crate::in_safe_range(first) {
            return first;
        }
        self.with_slice(|s| crate::rescale_if_extreme(first, s, crate::sample_std_of))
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
            return f64::NAN;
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
        if s.iter().any(|x| x.is_nan()) {
            return Ok(f64::NAN);
        }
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
        let first = self.direct_norm();
        if crate::in_safe_range(first) {
            return first;
        }
        self.with_slice(|s| crate::rescale_if_extreme(first, s, crate::l2_of))
    }

    fn direct_norm(&self) -> f64 {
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
        if p == f64::INFINITY {
            return self.with_slice(|s| {
                s.iter().map(|x| x.abs()).fold(0.0, |m, x| if x > m || x.is_nan() { x } else { m })
            });
        }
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

#[pymethods]
impl Vector32 {
    // -----------------------------------------------------------------------
    // Cumulative & Sequence Operations
    // -----------------------------------------------------------------------

    pub fn cumsum(&self) -> Vector32 {
        let mut acc = 0.0_f32;
        let data: Vec<f32> = self.with_slice(|s| {
            s.iter().map(|&x| { acc += x; acc }).collect()
        });
        Vector32::new(data)
    }

    pub fn cumprod(&self) -> Vector32 {
        let mut acc = 1.0_f32;
        let data: Vec<f32> = self.with_slice(|s| {
            s.iter().map(|&x| { acc *= x; acc }).collect()
        });
        Vector32::new(data)
    }

    pub fn cumulative_sum(&self) -> Vector32 { self.cumsum() }

    pub fn cumulative_product(&self) -> Vector32 { self.cumprod() }

    pub fn diff(&self) -> Vector32 {
        let data: Vec<f32> = self.with_slice(|s| {
            if s.len() < 2 { vec![] } else { s.windows(2).map(|w| w[1] - w[0]).collect() }
        });
        Vector32::new(data)
    }
}

#[pymethods]
impl Vector32 {
    pub fn softmax(&self) -> Vector32 {
        if self.is_empty() { return Vector32::zeros_internal(0); }
        let max_val = self.max();
        let exps = self.map_internal(move |x| (x - max_val).exp());
        let sum_exps = exps.sum();
        if sum_exps == 0.0 {
            let n = self.len_internal();
            Vector32::full_internal(n, 1.0_f32 / n as f32)
        } else {
            exps.map_internal(move |x| x / sum_exps)
        }
    }

    pub fn standardize(&self) -> Vector32 {
        let n = self.len_internal();
        if n <= 1 { return self.clone(); }
        let m = self.mean();
        let s = self.std_dev();
        if s == 0.0 { self.clone() } else { self.map_internal(move |x| (x - m) / s) }
    }

    // -----------------------------------------------------------------------
    // Reductions & Statistics
    // -----------------------------------------------------------------------

    pub fn sum(&self) -> f32 {
        self.with_slice(|s| {
            if s.len() >= PAR_THRESHOLD_F32 {
                s.par_iter().copied().sum()
            } else {
                s.iter().copied().sum()
            }
        })
    }

    pub fn vsum(&self) -> f32 { self.sum() }

    pub fn prod(&self) -> f32 {
        self.with_slice(|s| s.iter().product())
    }

    pub fn mean(&self) -> f32 {
        let n = self.len_internal();
        if n == 0 { return f32::NAN; }
        self.sum() / n as f32
    }

    pub fn min(&self) -> f32 {
        // NaN anywhere => result NaN.
        self.with_slice(|s| {
            let mut acc = f32::NAN;
            let mut found = false;
            for &b in s {
                if b.is_nan() {
                    return f32::NAN;
                }
                if !found {
                    acc = b;
                    found = true;
                } else {
                    acc = acc.min(b);
                }
            }
            if found { acc } else { f32::NAN }
        })
    }

    pub fn vmin(&self) -> f32 { self.min() }

    pub fn max(&self) -> f32 {
        self.with_slice(|s| {
            let mut acc = f32::NAN;
            let mut found = false;
            for &b in s {
                if b.is_nan() {
                    return f32::NAN;
                }
                if !found {
                    acc = b;
                    found = true;
                } else {
                    acc = acc.max(b);
                }
            }
            if found { acc } else { f32::NAN }
        })
    }

    pub fn vmax(&self) -> f32 { self.max() }

    pub fn argmin(&self) -> isize {
        self.with_slice(|s| {
            if s.is_empty() { return -1; }
            let mut min_idx = 0;
            let mut min_val = s[0];
            let mut first_nan = usize::MAX;
            for (i, &val) in s.iter().enumerate() {
                if val.is_nan() {
                    if first_nan == usize::MAX {
                        first_nan = i;
                    }
                } else if val < min_val {
                    min_val = val;
                    min_idx = i;
                }
            }
            if first_nan != usize::MAX { first_nan as isize } else { min_idx as isize }
        })
    }

    pub fn argmax(&self) -> isize {
        self.with_slice(|s| {
            if s.is_empty() { return -1; }
            let mut max_idx = 0;
            let mut max_val = s[0];
            let mut first_nan = usize::MAX;
            for (i, &val) in s.iter().enumerate() {
                if val.is_nan() {
                    if first_nan == usize::MAX {
                        first_nan = i;
                    }
                } else if val > max_val {
                    max_val = val;
                    max_idx = i;
                }
            }
            if first_nan != usize::MAX { first_nan as isize } else { max_idx as isize }
        })
    }

    pub fn variance(&self) -> f32 {
        let n = self.len_internal();
        if n < 2 { return f32::NAN; }
        let m = self.mean();
        let sum_sq: f32 = self.with_slice(|s| s.iter().map(|&x| (x - m) * (x - m)).sum());
        sum_sq / (n - 1) as f32
    }

    pub fn pop_variance(&self) -> f32 {
        let n = self.len_internal();
        if n == 0 { return f32::NAN; }
        let m = self.mean();
        let sum_sq: f32 = self.with_slice(|s| s.iter().map(|&x| (x - m) * (x - m)).sum());
        sum_sq / n as f32
    }

    pub fn std_dev(&self) -> f32 { self.variance().sqrt() }
    pub fn pop_std_dev(&self) -> f32 { self.pop_variance().sqrt() }

    pub fn median(&self) -> f32 {
        let n = self.len_internal();
        if n == 0 { return f32::NAN; }
        let mut sorted = self.to_list();
        if sorted.iter().any(|x| x.is_nan()) { return f32::NAN; }
        sorted.sort_unstable_by_key(|&x| f32_to_sortable_u32(x));
        if n % 2 == 1 {
            sorted[n / 2]
        } else {
            (sorted[n / 2 - 1] + sorted[n / 2]) * 0.5_f32
        }
    }

    pub fn percentile(&self, q: f32) -> PyResult<f32> {
        if !(0.0..=100.0).contains(&q) {
            return Err(pyo3::exceptions::PyValueError::new_err("q must be between 0 and 100"));
        }
        let n = self.len_internal();
        if n == 0 { return Ok(f32::NAN); }
        let mut sorted = self.to_list();
        if sorted.iter().any(|x| x.is_nan()) { return Ok(f32::NAN); }
        sorted.sort_unstable_by_key(|&x| f32_to_sortable_u32(x));
        let pos = (q / 100.0) * (n - 1) as f32;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - lo as f32;
        Ok(sorted[lo] + frac * (sorted[hi] - sorted[lo]))
    }

    pub fn norm(&self) -> f32 {
        self.with_slice(|s| s.iter().map(|x| x * x).sum::<f32>()).sqrt()
    }

    pub fn norm_l1(&self) -> f32 {
        self.with_slice(|s| s.iter().map(|x| x.abs()).sum())
    }

    pub fn norm_inf(&self) -> f32 {
        self.with_slice(|s| s.iter().map(|x| x.abs()).fold(0.0_f32, f32::max))
    }

    pub fn norm_lp(&self, p: f32) -> PyResult<f32> {
        if p <= 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err("p must be > 0"));
        }
        if p.is_infinite() {
            return Ok(self.norm_inf());
        }
        let sum_p: f32 = self.with_slice(|s| s.iter().map(|x| x.abs().powf(p)).sum());
        Ok(sum_p.powf(1.0 / p))
    }

    pub fn dot(&self, other: &Vector32) -> PyResult<f32> {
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
                if n >= PAR_THRESHOLD_F32 {
                    s1.par_iter().zip(s2.par_iter()).map(|(&a, &b)| a * b).sum()
                } else {
                    s1.iter().zip(s2.iter()).map(|(&a, &b)| a * b).sum()
                }
            })
        }))
    }
}

#[pymethods]
impl VectorInt {
    // ── cumsum/cumprod aliases ──────────────────────────────────────────────

    pub fn cumsum(&self) -> VectorInt { self.cumulative_sum() }
    pub fn cumprod(&self) -> VectorInt { self.cumulative_product() }
}
#[pymethods]
impl VectorInt32 {
    // ── cumsum/cumprod aliases ──────────────────────────────────────────────

    pub fn cumsum(&self) -> VectorInt32 { self.cumulative_sum() }
    pub fn cumprod(&self) -> VectorInt32 { self.cumulative_product() }
}


#[pymethods]
impl VectorInt {
    // ── Diff, Dot ───────────────────────────────────────────────────────────

    #[pyo3(signature = (n = 1))]
    pub fn diff(&self, n: usize) -> VectorInt {
        self.with_slice(|s| {
            let mut data = s.to_vec();
            for _ in 0..n {
                if data.is_empty() { break; }
                data = data.windows(2).map(|w| w[1] - w[0]).collect();
            }
            VectorInt::new(data)
        })
    }

    pub fn dot(&self, other: &VectorInt) -> PyResult<i64> {
        let a_len = self.len_internal();
        let b_len = other.len_internal();
        if a_len != b_len {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Length mismatch: {} vs {}", a_len, b_len
            )));
        }
        Ok(self.with_slice(|a| {
            other.with_slice(|b| {
                if a_len >= PAR_THRESHOLD_I64 {
                    a.par_iter().zip(b.par_iter()).map(|(&x, &y)| x * y).sum()
                } else {
                    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
                }
            })
        }))
    }
}
#[pymethods]
impl VectorInt32 {
    // ── Diff, Dot ───────────────────────────────────────────────────────────

    #[pyo3(signature = (n = 1))]
    pub fn diff(&self, n: usize) -> VectorInt32 {
        self.with_slice(|s| {
            let mut data = s.to_vec();
            for _ in 0..n {
                if data.is_empty() { break; }
                data = data.windows(2).map(|w| w[1] - w[0]).collect();
            }
            VectorInt32::new(data)
        })
    }

    pub fn dot(&self, other: &VectorInt32) -> PyResult<i32> {
        let a_len = self.len_internal();
        let b_len = other.len_internal();
        if a_len != b_len {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Length mismatch: {} vs {}", a_len, b_len
            )));
        }
        Ok(self.with_slice(|a| {
            other.with_slice(|b| {
                if a_len >= PAR_THRESHOLD_I32 {
                    a.par_iter().zip(b.par_iter()).map(|(&x, &y)| x * y).sum()
                } else {
                    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
                }
            })
        }))
    }
}


#[pymethods]
impl VectorInt {
    pub fn cumulative_sum(&self) -> VectorInt {
        self.with_slice(|s| {
            let mut prefix = Vec::with_capacity(s.len());
            let mut acc = 0_i64;
            for &x in s {
                acc += x;
                prefix.push(acc);
            }
            VectorInt::new(prefix)
        })
    }

    pub fn cumulative_product(&self) -> VectorInt {
        self.with_slice(|s| {
            let mut prefix = Vec::with_capacity(s.len());
            let mut acc = 1_i64;
            for &x in s {
                acc *= x;
                prefix.push(acc);
            }
            VectorInt::new(prefix)
        })
    }
}
#[pymethods]
impl VectorInt32 {
    pub fn cumulative_sum(&self) -> VectorInt32 {
        self.with_slice(|s| {
            let mut prefix = Vec::with_capacity(s.len());
            let mut acc = 0_i32;
            for &x in s {
                acc += x;
                prefix.push(acc);
            }
            VectorInt32::new(prefix)
        })
    }

    pub fn cumulative_product(&self) -> VectorInt32 {
        self.with_slice(|s| {
            let mut prefix = Vec::with_capacity(s.len());
            let mut acc = 1_i32;
            for &x in s {
                acc *= x;
                prefix.push(acc);
            }
            VectorInt32::new(prefix)
        })
    }
}


#[pymethods]
impl VectorInt {
    // ── Reductions ──────────────────────────────────────────────────────────

    pub fn sum(&self) -> i64 {
        self.with_slice(|s| {
            if s.len() >= PAR_THRESHOLD_I64 {
                s.par_iter().copied().sum()
            } else {
                s.iter().copied().sum()
            }
        })
    }

    pub fn prod(&self) -> i64 {
        self.with_slice(|s| {
            if s.len() >= PAR_THRESHOLD_I64 {
                s.par_iter().copied().product()
            } else {
                s.iter().copied().product()
            }
        })
    }

    pub fn min(&self) -> PyResult<i64> {
        if self.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err("min() called on empty VectorInt"));
        }
        Ok(self.with_slice(|s| {
            if s.len() >= PAR_THRESHOLD_I64 {
                *s.par_iter().min().unwrap_or(&0)
            } else {
                *s.iter().min().unwrap_or(&0)
            }
        }))
    }

    pub fn max(&self) -> PyResult<i64> {
        if self.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err("max() called on empty VectorInt"));
        }
        Ok(self.with_slice(|s| {
            if s.len() >= PAR_THRESHOLD_I64 {
                *s.par_iter().max().unwrap_or(&0)
            } else {
                *s.iter().max().unwrap_or(&0)
            }
        }))
    }

    pub fn vsum(&self) -> i64 { self.sum() }

    pub fn vmin(&self) -> PyResult<i64> { self.min() }

    pub fn vmax(&self) -> PyResult<i64> { self.max() }

    /// Softmax via float64 promotion.
    #[pyo3(name = "softmax")]
    pub fn softmax_py(&self, py: Python<'_>) -> Vector { self.to_f64().softmax_py(py) }

    /// Standardize (zero-mean, unit-variance) via float64 promotion.
    #[pyo3(name = "standardize")]
    pub fn standardize_py(&self, py: Python<'_>) -> Vector { self.to_f64().standardize_py(py) }

    pub fn argmin(&self) -> isize {
        self.with_slice(|s| {
            if s.is_empty() { return -1; }
            let mut min_idx = 0;
            let mut min_val = s[0];
            for (i, &val) in s.iter().enumerate().skip(1) {
                if val < min_val { min_val = val; min_idx = i; }
            }
            min_idx as isize
        })
    }

    pub fn argmax(&self) -> isize {
        self.with_slice(|s| {
            if s.is_empty() { return -1; }
            let mut max_idx = 0;
            let mut max_val = s[0];
            for (i, &val) in s.iter().enumerate().skip(1) {
                if val > max_val { max_val = val; max_idx = i; }
            }
            max_idx as isize
        })
    }
}
#[pymethods]
impl VectorInt32 {
    // ── Reductions ──────────────────────────────────────────────────────────

    pub fn sum(&self) -> i64 {
        self.with_slice(|s| {
            if s.len() >= PAR_THRESHOLD_I32 {
                s.par_iter().map(|&x| i64::from(x)).sum()
            } else {
                s.iter().map(|&x| i64::from(x)).sum()
            }
        })
    }

    pub fn prod(&self) -> i32 {
        self.with_slice(|s| {
            if s.len() >= PAR_THRESHOLD_I32 {
                s.par_iter().copied().product()
            } else {
                s.iter().copied().product()
            }
        })
    }

    pub fn min(&self) -> PyResult<i32> {
        if self.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err("min() called on empty VectorInt32"));
        }
        Ok(self.with_slice(|s| {
            if s.len() >= PAR_THRESHOLD_I32 {
                *s.par_iter().min().unwrap_or(&0)
            } else {
                *s.iter().min().unwrap_or(&0)
            }
        }))
    }

    pub fn max(&self) -> PyResult<i32> {
        if self.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err("max() called on empty VectorInt32"));
        }
        Ok(self.with_slice(|s| {
            if s.len() >= PAR_THRESHOLD_I32 {
                *s.par_iter().max().unwrap_or(&0)
            } else {
                *s.iter().max().unwrap_or(&0)
            }
        }))
    }

    pub fn vsum(&self) -> i64 { self.sum() }

    pub fn vmin(&self) -> PyResult<i32> { self.min() }

    pub fn vmax(&self) -> PyResult<i32> { self.max() }

    /// Softmax via float64 promotion.
    #[pyo3(name = "softmax")]
    pub fn softmax_py(&self, py: Python<'_>) -> Vector { self.to_f64().softmax_py(py) }

    /// Standardize (zero-mean, unit-variance) via float64 promotion.
    #[pyo3(name = "standardize")]
    pub fn standardize_py(&self, py: Python<'_>) -> Vector { self.to_f64().standardize_py(py) }

    pub fn argmin(&self) -> isize {
        self.with_slice(|s| {
            if s.is_empty() { return -1; }
            let mut min_idx = 0;
            let mut min_val = s[0];
            for (i, &val) in s.iter().enumerate().skip(1) {
                if val < min_val { min_val = val; min_idx = i; }
            }
            min_idx as isize
        })
    }

    pub fn argmax(&self) -> isize {
        self.with_slice(|s| {
            if s.is_empty() { return -1; }
            let mut max_idx = 0;
            let mut max_val = s[0];
            for (i, &val) in s.iter().enumerate().skip(1) {
                if val > max_val { max_val = val; max_idx = i; }
            }
            max_idx as isize
        })
    }
}


// ---------------------------------------------------------------------------
// Free-function reducers
// ---------------------------------------------------------------------------

/// Calculate the sum of all elements in the vector.
///
/// Uses Kahan compensation for high precision and releases the GIL.
#[pyfunction]
pub fn vsum(v: &Vector) -> f64 {
    v.sum()
}
/// Product of all elements. Returns `1.0` for an empty vector.
#[pyfunction]
pub fn prod(v: &Vector) -> f64 {
    v.prod()
}

/// Calculate the arithmetic mean of a vector or sequence.
#[pyfunction]
pub fn mean(v: &Vector) -> PyResult<f64> {
    let m = v.mean();
    if m.is_nan() {
        Err(pyo3::exceptions::PyValueError::new_err(
            "mean of empty vector",
        ))
    } else {
        Ok(m)
    }
}

#[pyfunction]
pub fn variance(v: &Vector) -> f64 {
    v.variance()
}
#[pyfunction]
pub fn pop_variance(v: &Vector) -> f64 {
    v.pop_variance()
}
#[pyfunction]
pub fn std_dev(v: &Vector) -> f64 {
    v.std_dev()
}
#[pyfunction]
pub fn pop_std_dev(v: &Vector) -> f64 {
    v.pop_std_dev()
}
#[pyfunction]
pub fn median(v: &Vector) -> f64 {
    v.median()
}
#[pyfunction]
pub fn percentile(v: &Vector, q: f64) -> PyResult<f64> {
    v.percentile_internal(q)
}

#[pyfunction]
pub fn vmin(v: &Vector) -> PyResult<f64> {
    let m = v.min();
    if m.is_nan() {
        Err(pyo3::exceptions::PyValueError::new_err(
            "min of empty vector",
        ))
    } else {
        Ok(m)
    }
}

#[pyfunction]
pub fn vmax(v: &Vector) -> PyResult<f64> {
    let m = v.max();
    if m.is_nan() {
        Err(pyo3::exceptions::PyValueError::new_err(
            "max of empty vector",
        ))
    } else {
        Ok(m)
    }
}

#[pyfunction]
pub fn argmin(v: &Vector) -> isize {
    v.argmin()
}
#[pyfunction]
pub fn argmax(v: &Vector) -> isize {
    v.argmax()
}
/// Calculate the Euclidean (L2) norm: sqrt(sum(x²)).
///
/// Optimized with manual loop unrolling and parallelization.
#[pyfunction]
pub fn norm(v: &Vector) -> f64 {
    v.norm()
}
#[pyfunction]
pub fn norm_l1(v: &Vector) -> f64 {
    v.norm_l1()
}
#[pyfunction]
pub fn norm_inf(v: &Vector) -> f64 {
    v.norm_inf()
}
#[pyfunction]
pub fn norm_lp(v: &Vector, p: f64) -> PyResult<f64> {
    if p <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err("p must be > 0"));
    }
    Ok(v.norm_lp(p))
}
/// Calculate the dot product between two vectors.
///
/// Multi-threaded execution on Rayon thread pool for large vectors.
#[pyfunction]
pub fn dot(v1: &Vector, v2: &Vector) -> PyResult<f64> {
    v1.dot(v2)
}
