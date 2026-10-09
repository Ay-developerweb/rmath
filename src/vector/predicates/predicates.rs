//! Predicates: boolean tests (isnan, isfinite, …), any/all, and mask
//! producers (gt_mask, lt_mask, eq_mask).

use pyo3::prelude::*;
use rayon::prelude::*;
use std::sync::Arc;

use crate::vector::core::{Vector, Vector32, VectorInt, VectorInt32};
use crate::vector::core::{PAR_THRESHOLD, VectorStorage};

#[pymethods]
impl Vector {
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

}

#[pymethods]
impl Vector {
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
    /// Returns a boolean mask: `True` if element is zero.
    pub fn is_zero(&self) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|x| *x == 0.0).collect())
    }
    /// Returns a boolean mask: `True` if element is positive.
    pub fn is_positive(&self) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|x| *x > 0.0).collect())
    }
    /// Returns a boolean mask: `True` if element is negative.
    pub fn is_negative(&self) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|x| *x < 0.0).collect())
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

}

#[pymethods]
impl Vector32 {
    // -----------------------------------------------------------------------
    // Predicates & Masking
    // -----------------------------------------------------------------------

    pub fn any(&self) -> bool { self.with_slice(|s| s.iter().any(|&x| x != 0.0)) }
    pub fn all(&self) -> bool { self.with_slice(|s| s.iter().all(|&x| x != 0.0)) }

    pub fn isnan(&self) -> Vec<bool> { self.with_slice(|s| s.iter().map(|x| x.is_nan()).collect()) }
    pub fn isfinite(&self) -> Vec<bool> { self.with_slice(|s| s.iter().map(|x| x.is_finite()).collect()) }
    pub fn isinf(&self) -> Vec<bool> { self.with_slice(|s| s.iter().map(|x| x.is_infinite()).collect()) }
    pub fn is_integer(&self) -> Vec<bool> { self.with_slice(|s| s.iter().map(|x| x.fract() == 0.0).collect()) }

    pub fn is_zero(&self) -> Vec<bool> { self.with_slice(|s| s.iter().map(|x| *x == 0.0).collect()) }
    pub fn is_positive(&self) -> Vec<bool> { self.with_slice(|s| s.iter().map(|x| *x > 0.0).collect()) }
    pub fn is_negative(&self) -> Vec<bool> { self.with_slice(|s| s.iter().map(|x| *x < 0.0).collect()) }

    pub fn is_prime(&self) -> Vec<bool> {
        self.with_slice(|s| {
            s.iter().map(|&x| {
                let n = x.abs().round() as u64;
                if n < 2 { return false; }
                if n == 2 { return true; }
                if n % 2 == 0 { return false; }
                let limit = (n as f64).sqrt() as u64;
                (3..=limit).step_by(2).all(|i| n % i != 0)
            }).collect()
        })
    }

    pub fn gt_mask(&self, threshold: f32) -> Vector32 {
        self.map_internal(move |x| if x > threshold { 1.0 } else { 0.0 })
    }

    pub fn lt_mask(&self, threshold: f32) -> Vector32 {
        self.map_internal(move |x| if x < threshold { 1.0 } else { 0.0 })
    }

    pub fn eq_mask(&self, value: f32) -> Vector32 {
        self.map_internal(move |x| if x == value { 1.0 } else { 0.0 })
    }
}

#[pymethods]
impl VectorInt {
    // ── Predicates (integer-specific) ───────────────────────────────────────

    pub fn is_prime(&self) -> Vec<bool> {
        fn prime_check(n: i64) -> bool {
            if n < 2 { return false; }
            if n < 4 { return true; }
            if n % 2 == 0 || n % 3 == 0 { return false; }
            let mut i = 5;
            while i * i <= n {
                if n % i == 0 || n % (i + 2) == 0 { return false; }
                i += 6;
            }
            true
        }
        self.with_slice(|s| s.iter().map(|&x| prime_check(x)).collect())
    }

    pub fn is_integer(&self) -> Vec<bool> {
        self.with_slice(|s| vec![true; s.len()])
    }

    pub fn isfinite(&self) -> Vec<bool> {
        self.with_slice(|s| vec![true; s.len()])
    }

    pub fn isinf(&self) -> Vec<bool> {
        self.with_slice(|s| vec![false; s.len()])
    }

    pub fn isnan(&self) -> Vec<bool> {
        self.with_slice(|s| vec![false; s.len()])
    }
}
#[pymethods]
impl VectorInt32 {
    // ── Predicates (integer-specific) ───────────────────────────────────────

    pub fn is_prime(&self) -> Vec<bool> {
        fn prime_check(n: i32) -> bool {
            if n < 2 { return false; }
            if n < 4 { return true; }
            if n % 2 == 0 || n % 3 == 0 { return false; }
            let mut i = 5;
            while i * i <= n {
                if n % i == 0 || n % (i + 2) == 0 { return false; }
                i += 6;
            }
            true
        }
        self.with_slice(|s| s.iter().map(|&x| prime_check(x)).collect())
    }

    pub fn is_integer(&self) -> Vec<bool> {
        self.with_slice(|s| vec![true; s.len()])
    }

    pub fn isfinite(&self) -> Vec<bool> {
        self.with_slice(|s| vec![true; s.len()])
    }

    pub fn isinf(&self) -> Vec<bool> {
        self.with_slice(|s| vec![false; s.len()])
    }

    pub fn isnan(&self) -> Vec<bool> {
        self.with_slice(|s| vec![false; s.len()])
    }
}


#[pymethods]
impl VectorInt {
    // ── Filtering & Masking ─────────────────────────────────────────────────

    pub fn eq_mask(&self, val: i64) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|&x| x == val).collect())
    }

    pub fn gt_mask(&self, val: i64) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|&x| x > val).collect())
    }

    pub fn lt_mask(&self, val: i64) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|&x| x < val).collect())
    }
}
#[pymethods]
impl VectorInt32 {
    // ── Filtering & Masking ─────────────────────────────────────────────────

    pub fn eq_mask(&self, val: i32) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|&x| x == val).collect())
    }

    pub fn gt_mask(&self, val: i32) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|&x| x > val).collect())
    }

    pub fn lt_mask(&self, val: i32) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|&x| x < val).collect())
    }
}


#[pymethods]
impl VectorInt {
    // ── Predicates ──────────────────────────────────────────────────────────

    pub fn any(&self) -> bool {
        self.with_slice(|s| s.iter().any(|&x| x != 0))
    }

    pub fn all(&self) -> bool {
        self.with_slice(|s| s.iter().all(|&x| x != 0))
    }

    pub fn is_zero(&self) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|&x| x == 0).collect())
    }

    pub fn is_positive(&self) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|&x| x > 0).collect())
    }

    pub fn is_negative(&self) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|&x| x < 0).collect())
    }
}
#[pymethods]
impl VectorInt32 {
    // ── Predicates ──────────────────────────────────────────────────────────

    pub fn any(&self) -> bool {
        self.with_slice(|s| s.iter().any(|&x| x != 0))
    }

    pub fn all(&self) -> bool {
        self.with_slice(|s| s.iter().all(|&x| x != 0))
    }

    pub fn is_zero(&self) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|&x| x == 0).collect())
    }

    pub fn is_positive(&self) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|&x| x > 0).collect())
    }

    pub fn is_negative(&self) -> Vec<bool> {
        self.with_slice(|s| s.iter().map(|&x| x < 0).collect())
    }
}


// ---------------------------------------------------------------------------
// Free-function predicates
// ---------------------------------------------------------------------------

#[pyfunction]
pub fn isnan(v: &Vector) -> Vec<bool> {
    v.isnan()
}
#[pyfunction]
pub fn isfinite(v: &Vector) -> Vec<bool> {
    v.isfinite()
}
#[pyfunction]
pub fn isinf(v: &Vector) -> Vec<bool> {
    v.isinf()
}
#[pyfunction]
pub fn is_integer(v: &Vector) -> Vec<bool> {
    v.is_integer()
}

#[pyfunction]
pub fn is_prime(v: &Vector) -> Vec<bool> {
    v.is_prime()
}
