//! Reductions and statistics: internal Rust API (no GIL), GIL-releasing
//! Python wrappers, and cumulative operations.

use pyo3::prelude::*;

use crate::vector::core::Vector;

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

    /// Dot product.
    #[pyo3(name = "dot")]
    pub fn dot_py(&self, py: Python<'_>, other: &Vector) -> PyResult<f64> {
        let this = self.clone();
        let other = other.clone();
        py.allow_threads(move || this.dot(&other))
    }

}
