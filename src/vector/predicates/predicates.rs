//! Predicates: boolean tests (isnan, isfinite, …), any/all, and mask
//! producers (gt_mask, lt_mask, eq_mask).

use pyo3::prelude::*;
use rayon::prelude::*;
use std::sync::Arc;

use crate::vector::core::{Vector, Vector32, VectorInt, VectorInt32};
use crate::vector::core::{PAR_THRESHOLD, VectorStorage, VectorBool};
use crate::vector::core::bool_vector::{pack_pred, pack_f64_scalar, pack_f32_scalar, pack_i32_scalar, pack_i64_scalar, Cmp};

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
    // Predicates — return VectorBool (bit-packed, 1 bit/element)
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
    pub fn isnan(&self) -> VectorBool {
        self.with_slice(|s| pack_pred(s.len(), |i| s[i].is_nan()))
    }
    /// Returns a boolean mask: `True` if element is finite.
    pub fn isfinite(&self) -> VectorBool {
        self.with_slice(|s| pack_pred(s.len(), |i| s[i].is_finite()))
    }
    /// Returns a boolean mask: `True` if element is infinite.
    pub fn isinf(&self) -> VectorBool {
        self.with_slice(|s| pack_pred(s.len(), |i| s[i].is_infinite()))
    }
    /// Returns a boolean mask: `True` if element is an integer.
    pub fn is_integer(&self) -> VectorBool {
        self.with_slice(|s| pack_pred(s.len(), |i| s[i].fract() == 0.0))
    }
    /// Returns a boolean mask: `True` if element is zero.
    pub fn is_zero(&self) -> VectorBool {
        self.with_slice(|s| pack_f64_scalar(s, Cmp::Eq, 0.0))
    }
    /// Returns a boolean mask: `True` if element is positive.
    pub fn is_positive(&self) -> VectorBool {
        self.with_slice(|s| pack_f64_scalar(s, Cmp::Gt, 0.0))
    }
    /// Returns a boolean mask: `True` if element is negative.
    pub fn is_negative(&self) -> VectorBool {
        self.with_slice(|s| pack_f64_scalar(s, Cmp::Lt, 0.0))
    }
    /// Returns a boolean mask: `True` if element is a prime number.
    ///
    /// Rounds each element to the nearest integer for the test.
    pub fn is_prime(&self) -> VectorBool {
        self.with_slice(|s| {
            pack_pred(s.len(), |i| {
                let x = s[i];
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

    pub fn isnan(&self) -> VectorBool { self.with_slice(|s| pack_pred(s.len(), |i| s[i].is_nan())) }
    pub fn isfinite(&self) -> VectorBool { self.with_slice(|s| pack_pred(s.len(), |i| s[i].is_finite())) }
    pub fn isinf(&self) -> VectorBool { self.with_slice(|s| pack_pred(s.len(), |i| s[i].is_infinite())) }
    pub fn is_integer(&self) -> VectorBool { self.with_slice(|s| pack_pred(s.len(), |i| s[i].fract() == 0.0)) }

    pub fn is_zero(&self) -> VectorBool { self.with_slice(|s| pack_f32_scalar(s, Cmp::Eq, 0.0)) }
    pub fn is_positive(&self) -> VectorBool { self.with_slice(|s| pack_f32_scalar(s, Cmp::Gt, 0.0)) }
    pub fn is_negative(&self) -> VectorBool { self.with_slice(|s| pack_f32_scalar(s, Cmp::Lt, 0.0)) }

    pub fn is_prime(&self) -> VectorBool {
        self.with_slice(|s| {
            pack_pred(s.len(), |i| {
                let x = s[i];
                let n = x.abs().round() as u64;
                if n < 2 { return false; }
                if n == 2 { return true; }
                if n % 2 == 0 { return false; }
                let limit = (n as f64).sqrt() as u64;
                (3..=limit).step_by(2).all(|i| n % i != 0)
            })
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

    pub fn is_prime(&self) -> VectorBool {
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
        self.with_slice(|s| pack_pred(s.len(), |i| prime_check(s[i])))
    }

    pub fn is_integer(&self) -> VectorBool {
        VectorBool::full(self.len_internal(), true)
    }

    pub fn isfinite(&self) -> VectorBool {
        VectorBool::full(self.len_internal(), true)
    }

    pub fn isinf(&self) -> VectorBool {
        VectorBool::zeros(self.len_internal())
    }

    pub fn isnan(&self) -> VectorBool {
        VectorBool::zeros(self.len_internal())
    }
}
#[pymethods]
impl VectorInt32 {
    // ── Predicates (integer-specific) ───────────────────────────────────────

    pub fn is_prime(&self) -> VectorBool {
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
        self.with_slice(|s| pack_pred(s.len(), |i| prime_check(s[i])))
    }

    pub fn is_integer(&self) -> VectorBool {
        VectorBool::full(self.len_internal(), true)
    }

    pub fn isfinite(&self) -> VectorBool {
        VectorBool::full(self.len_internal(), true)
    }

    pub fn isinf(&self) -> VectorBool {
        VectorBool::zeros(self.len_internal())
    }

    pub fn isnan(&self) -> VectorBool {
        VectorBool::zeros(self.len_internal())
    }
}


#[pymethods]
impl VectorInt {
    // ── Filtering & Masking ─────────────────────────────────────────────────

    pub fn eq_mask(&self, val: i64) -> VectorBool {
        self.with_slice(|s| pack_i64_scalar(s, Cmp::Eq, val))
    }

    pub fn gt_mask(&self, val: i64) -> VectorBool {
        self.with_slice(|s| pack_i64_scalar(s, Cmp::Gt, val))
    }

    pub fn lt_mask(&self, val: i64) -> VectorBool {
        self.with_slice(|s| pack_i64_scalar(s, Cmp::Lt, val))
    }
}
#[pymethods]
impl VectorInt32 {
    // ── Filtering & Masking ─────────────────────────────────────────────────

    pub fn eq_mask(&self, val: i32) -> VectorBool {
        self.with_slice(|s| pack_i32_scalar(s, Cmp::Eq, val as i64))
    }

    pub fn gt_mask(&self, val: i32) -> VectorBool {
        self.with_slice(|s| pack_i32_scalar(s, Cmp::Gt, val as i64))
    }

    pub fn lt_mask(&self, val: i32) -> VectorBool {
        self.with_slice(|s| pack_i32_scalar(s, Cmp::Lt, val as i64))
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

    pub fn is_zero(&self) -> VectorBool {
        self.with_slice(|s| pack_i64_scalar(s, Cmp::Eq, 0))
    }

    pub fn is_positive(&self) -> VectorBool {
        self.with_slice(|s| pack_i64_scalar(s, Cmp::Gt, 0))
    }

    pub fn is_negative(&self) -> VectorBool {
        self.with_slice(|s| pack_i64_scalar(s, Cmp::Lt, 0))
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

    pub fn is_zero(&self) -> VectorBool {
        self.with_slice(|s| pack_i32_scalar(s, Cmp::Eq, 0))
    }

    pub fn is_positive(&self) -> VectorBool {
        self.with_slice(|s| pack_i32_scalar(s, Cmp::Gt, 0))
    }

    pub fn is_negative(&self) -> VectorBool {
        self.with_slice(|s| pack_i32_scalar(s, Cmp::Lt, 0))
    }
}


// ---------------------------------------------------------------------------
// Free-function predicates
// ---------------------------------------------------------------------------

#[pyfunction]
pub fn isnan(v: &Vector) -> VectorBool {
    v.isnan()
}
#[pyfunction]
pub fn isfinite(v: &Vector) -> VectorBool {
    v.isfinite()
}
#[pyfunction]
pub fn isinf(v: &Vector) -> VectorBool {
    v.isinf()
}
#[pyfunction]
pub fn is_integer(v: &Vector) -> VectorBool {
    v.is_integer()
}

#[pyfunction]
pub fn is_prime(v: &Vector) -> VectorBool {
    v.is_prime()
}
