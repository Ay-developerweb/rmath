//! Elementwise math methods (Python-exposed).

use pyo3::prelude::*;

use crate::vector::core::Vector;
use crate::vector::core::ELEM_PAR_THRESHOLD;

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
            crate::vector::simd_trig::sin_batch(s, &mut out);
            Vector::new(out)
        })
    }
    /// Element-wise cosine.
    pub fn cos(&self) -> Self {
        let n = self.len_internal();
        self.with_slice(|s| {
            let mut out: Vec<f64> = Vec::with_capacity(n);
            unsafe { out.set_len(n); }
            crate::vector::simd_trig::cos_batch(s, &mut out);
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
            crate::vector::simd_trig::tanh_batch(s, &mut out);
            Vector::new(out)
        })
    }
    /// Element-wise natural exponential: e^x.
    pub fn exp(&self) -> Self {
        let n = self.len_internal();
        self.with_slice(|s| {
            let mut out: Vec<f64> = Vec::with_capacity(n);
            unsafe { out.set_len(n); }
            crate::vector::simd_trig::exp_batch(s, &mut out);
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
            crate::vector::simd_trig::log_batch(s, &mut out);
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
            crate::vector::simd_trig::sigmoid_batch(s, &mut out);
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
