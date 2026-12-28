//! Elementwise math methods (Python-exposed).

use pyo3::prelude::*;

use crate::vector::core::{Vector, Vector32, VectorInt, VectorInt32};
use crate::vector::kernels;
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
        self.map_internal(move |x| crate::clip_value(x, lo, hi))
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
    /// Element-wise two-argument arctangent with another vector: `atan2(self[i], x[i])`.
    pub fn atan2(&self, x: &Vector) -> PyResult<Vector> {
        self.zip_map_internal(x, |y, x| y.atan2(x))
    }
    /// Element-wise hypotenuse with another vector: `sqrt(self[i]^2 + y[i]^2)`.
    pub fn hypot(&self, y: &Vector) -> PyResult<Vector> {
        self.zip_map_internal(y, |a, b| a.hypot(b))
    }
    /// Convert radians to degrees.
    pub fn degrees(&self) -> Self {
        self.map_internal(|x| x.to_degrees())
    }
    /// Convert degrees to radians.
    pub fn radians(&self) -> Self {
        self.map_internal(|x| x.to_radians())
    }
    /// Element-wise inverse hyperbolic sine.
    pub fn asinh(&self) -> Self {
        self.map_internal(|x| x.asinh())
    }
    /// Element-wise inverse hyperbolic cosine (NaN below 1).
    pub fn acosh(&self) -> Self {
        self.map_internal(|x| x.acosh())
    }
    /// Element-wise inverse hyperbolic tangent (NaN outside [-1, 1]).
    pub fn atanh(&self) -> Self {
        self.map_internal(|x| x.atanh())
    }
    /// Element-wise linear interpolation between `self` and `other`.
    pub fn lerp_scalar(&self, other: f64, t: f64) -> Self {
        self.map_internal(move |x| x + t * (other - x))
    }
}

#[pymethods]
impl Vector32 {
    // -----------------------------------------------------------------------
    // Mathematical & Transcendental Functions
    // -----------------------------------------------------------------------

    pub fn abs(&self) -> Vector32 { self.map_internal(|x| x.abs()) }
    pub fn sqrt(&self) -> Vector32 { self.map_internal(kernels::fast_sqrt_f32) }
    pub fn cbrt(&self) -> Vector32 { self.map_internal(|x| x.cbrt()) }

    pub fn sin(&self) -> Vector32 { self.map_internal(kernels::fast_sin_f32) }
    pub fn cos(&self) -> Vector32 { self.map_internal(kernels::fast_cos_f32) }
    pub fn tan(&self) -> Vector32 { self.map_internal(|x| x.tan()) }
    pub fn asin(&self) -> Vector32 { self.map_internal(|x| x.asin()) }
    pub fn acos(&self) -> Vector32 { self.map_internal(|x| x.acos()) }
    pub fn atan(&self) -> Vector32 { self.map_internal(|x| x.atan()) }

    pub fn sinh(&self) -> Vector32 { self.map_internal(|x| x.sinh()) }
    pub fn cosh(&self) -> Vector32 { self.map_internal(|x| x.cosh()) }
    pub fn tanh(&self) -> Vector32 { self.map_internal(kernels::fast_tanh_f32) }

    pub fn exp(&self) -> Vector32 { self.map_internal(kernels::fast_exp_f32) }
    pub fn exp2(&self) -> Vector32 { self.map_internal(|x| x.exp2()) }
    pub fn expm1(&self) -> Vector32 { self.map_internal(|x| x.exp_m1()) }

    pub fn log(&self) -> Vector32 { self.map_internal(kernels::fast_ln_f32) }
    pub fn log2(&self) -> Vector32 { self.map_internal(|x| x.log2()) }
    pub fn log10(&self) -> Vector32 { self.map_internal(|x| x.log10()) }
    pub fn log1p(&self) -> Vector32 { self.map_internal(|x| x.ln_1p()) }

    pub fn ceil(&self) -> Vector32 { self.map_internal(|x| x.ceil()) }
    pub fn floor(&self) -> Vector32 { self.map_internal(|x| x.floor()) }
    pub fn round(&self) -> Vector32 { self.map_internal(|x| x.round()) }
    pub fn trunc(&self) -> Vector32 { self.map_internal(|x| x.trunc()) }
    pub fn fract(&self) -> Vector32 { self.map_internal(|x| x.fract()) }
    pub fn signum(&self) -> Vector32 { self.map_internal(|x| if x == 0.0 { 0.0 } else { x.signum() }) }
    pub fn recip(&self) -> Vector32 { self.map_internal(|x| x.recip()) }

    pub fn clamp(&self, lo: f32, hi: f32) -> Vector32 { self.map_internal(move |x| crate::clip_value(x, lo, hi)) }
    pub fn clip(&self, lo: f32, hi: f32) -> Vector32 { self.clamp(lo, hi) }
    pub fn hypot_scalar(&self, y: f32) -> Vector32 { self.map_internal(move |x| x.hypot(y)) }
    pub fn atan2_scalar(&self, x: f32) -> Vector32 { self.map_internal(move |y| y.atan2(x)) }
    pub fn atan2(&self, x: &Vector32) -> PyResult<Vector32> { self.zip_map_internal(x, |y, x| y.atan2(x)) }
    pub fn hypot(&self, y: &Vector32) -> PyResult<Vector32> { self.zip_map_internal(y, |a, b| a.hypot(b)) }
    pub fn degrees(&self) -> Vector32 { self.map_internal(|x| x.to_degrees()) }
    pub fn radians(&self) -> Vector32 { self.map_internal(|x| x.to_radians()) }
    pub fn asinh(&self) -> Vector32 { self.map_internal(|x| x.asinh()) }
    pub fn acosh(&self) -> Vector32 { self.map_internal(|x| x.acosh()) }
    pub fn atanh(&self) -> Vector32 { self.map_internal(|x| x.atanh()) }
    pub fn lerp_scalar(&self, other: f32, t: f32) -> Vector32 { self.map_internal(move |x| x + t * (other - x)) }

    pub fn sigmoid(&self) -> Vector32 { self.map_internal(|x| 1.0_f32 / (1.0_f32 + (-x).exp())) }

}

#[pymethods]
impl VectorInt {
    // ── Math / Trig (promote to Vector f64) ────────────────────────────────

    pub fn sin(&self) -> Vector { self.to_f64().sin() }
    pub fn cos(&self) -> Vector { self.to_f64().cos() }
    pub fn tan(&self) -> Vector { self.to_f64().tan() }
    pub fn asin(&self) -> Vector { self.to_f64().asin() }
    pub fn acos(&self) -> Vector { self.to_f64().acos() }
    pub fn atan(&self) -> Vector { self.to_f64().atan() }
    pub fn sinh(&self) -> Vector { self.to_f64().sinh() }
    pub fn cosh(&self) -> Vector { self.to_f64().cosh() }
    pub fn tanh(&self) -> Vector { self.to_f64().tanh() }
    pub fn exp(&self) -> Vector { self.to_f64().exp() }
    pub fn exp2(&self) -> Vector { self.to_f64().exp2() }
    pub fn expm1(&self) -> Vector { self.to_f64().expm1() }
    pub fn log(&self) -> Vector { self.to_f64().log() }
    pub fn log2(&self) -> Vector { self.to_f64().log2() }
    pub fn log10(&self) -> Vector { self.to_f64().log10() }
    pub fn log1p(&self) -> Vector { self.to_f64().log1p() }
    pub fn sqrt(&self) -> Vector { self.to_f64().sqrt() }
    pub fn cbrt(&self) -> Vector { self.to_f64().cbrt() }
    pub fn abs(&self) -> Vector { self.to_f64().abs() }
    pub fn ceil(&self) -> Vector { self.to_f64().ceil() }
    pub fn floor(&self) -> Vector { self.to_f64().floor() }
    pub fn round(&self) -> Vector { self.to_f64().round() }
    pub fn trunc(&self) -> Vector { self.to_f64().trunc() }
    pub fn fract(&self) -> Vector { self.to_f64().fract() }
    pub fn signum(&self) -> Vector { self.to_f64().signum() }
    pub fn recip(&self) -> Vector { self.to_f64().recip() }
    pub fn sigmoid(&self) -> Vector { self.to_f64().sigmoid() }

    pub fn clamp(&self, lo: f64, hi: f64) -> Vector { self.to_f64().clamp(lo, hi) }
    pub fn clip(&self, lo: f64, hi: f64) -> Vector { self.to_f64().clip(lo, hi) }
    pub fn hypot_scalar(&self, y: f64) -> Vector { self.to_f64().hypot_scalar(y) }
    pub fn atan2_scalar(&self, x: f64) -> Vector { self.to_f64().atan2_scalar(x) }
    pub fn lerp_scalar(&self, other: f64, t: f64) -> Vector { self.to_f64().lerp_scalar(other, t) }
}
#[pymethods]
impl VectorInt32 {
    // ── Math / Trig (promote to Vector f64) ────────────────────────────────

    pub fn sin(&self) -> Vector { self.to_f64().sin() }
    pub fn cos(&self) -> Vector { self.to_f64().cos() }
    pub fn tan(&self) -> Vector { self.to_f64().tan() }
    pub fn asin(&self) -> Vector { self.to_f64().asin() }
    pub fn acos(&self) -> Vector { self.to_f64().acos() }
    pub fn atan(&self) -> Vector { self.to_f64().atan() }
    pub fn sinh(&self) -> Vector { self.to_f64().sinh() }
    pub fn cosh(&self) -> Vector { self.to_f64().cosh() }
    pub fn tanh(&self) -> Vector { self.to_f64().tanh() }
    pub fn exp(&self) -> Vector { self.to_f64().exp() }
    pub fn exp2(&self) -> Vector { self.to_f64().exp2() }
    pub fn expm1(&self) -> Vector { self.to_f64().expm1() }
    pub fn log(&self) -> Vector { self.to_f64().log() }
    pub fn log2(&self) -> Vector { self.to_f64().log2() }
    pub fn log10(&self) -> Vector { self.to_f64().log10() }
    pub fn log1p(&self) -> Vector { self.to_f64().log1p() }
    pub fn sqrt(&self) -> Vector { self.to_f64().sqrt() }
    pub fn cbrt(&self) -> Vector { self.to_f64().cbrt() }
    pub fn abs(&self) -> Vector { self.to_f64().abs() }
    pub fn ceil(&self) -> Vector { self.to_f64().ceil() }
    pub fn floor(&self) -> Vector { self.to_f64().floor() }
    pub fn round(&self) -> Vector { self.to_f64().round() }
    pub fn trunc(&self) -> Vector { self.to_f64().trunc() }
    pub fn fract(&self) -> Vector { self.to_f64().fract() }
    pub fn signum(&self) -> Vector { self.to_f64().signum() }
    pub fn recip(&self) -> Vector { self.to_f64().recip() }
    pub fn sigmoid(&self) -> Vector { self.to_f64().sigmoid() }

    pub fn clamp(&self, lo: f64, hi: f64) -> Vector { self.to_f64().clamp(lo, hi) }
    pub fn clip(&self, lo: f64, hi: f64) -> Vector { self.to_f64().clip(lo, hi) }
    pub fn hypot_scalar(&self, y: f64) -> Vector { self.to_f64().hypot_scalar(y) }
    pub fn atan2_scalar(&self, x: f64) -> Vector { self.to_f64().atan2_scalar(x) }
    pub fn lerp_scalar(&self, other: f64, t: f64) -> Vector { self.to_f64().lerp_scalar(other, t) }
}


// ---------------------------------------------------------------------------
// Free-function math wrappers (module-level functional style)
// ---------------------------------------------------------------------------

#[pyfunction]
pub fn sin(v: &Vector) -> Vector {
    v.sin()
}
#[pyfunction]
pub fn cos(v: &Vector) -> Vector {
    v.cos()
}
#[pyfunction]
pub fn tan(v: &Vector) -> Vector {
    v.tan()
}
/// Element-wise inverse sine.
#[pyfunction]
pub fn asin(v: &Vector) -> Vector {
    v.asin()
}
/// Element-wise inverse cosine.
#[pyfunction]
pub fn acos(v: &Vector) -> Vector {
    v.acos()
}
#[pyfunction]
pub fn atan(v: &Vector) -> Vector {
    v.atan()
}
/// Element-wise hyperbolic sine.
#[pyfunction]
pub fn sinh(v: &Vector) -> Vector {
    v.sinh()
}
/// Element-wise hyperbolic cosine.
#[pyfunction]
pub fn cosh(v: &Vector) -> Vector {
    v.cosh()
}
#[pyfunction]
pub fn tanh(v: &Vector) -> Vector {
    v.tanh()
}
#[pyfunction]
pub fn exp(v: &Vector) -> Vector {
    v.exp()
}
/// Element-wise base-2 exponential: 2^x.
#[pyfunction]
pub fn exp2(v: &Vector) -> Vector {
    v.exp2()
}
/// Element-wise e^x - 1 (accurate near x=0).
#[pyfunction]
pub fn expm1(v: &Vector) -> Vector {
    v.expm1()
}
#[pyfunction]
pub fn log(v: &Vector) -> Vector {
    v.log()
}
/// Element-wise base-2 logarithm.
#[pyfunction]
pub fn log2(v: &Vector) -> Vector {
    v.log2()
}
/// Element-wise base-10 logarithm.
#[pyfunction]
pub fn log10(v: &Vector) -> Vector {
    v.log10()
}
/// Element-wise ln(1 + x) (accurate near x=0).
#[pyfunction]
pub fn log1p(v: &Vector) -> Vector {
    v.log1p()
}
#[pyfunction]
pub fn sqrt(v: &Vector) -> Vector {
    v.sqrt()
}
#[pyfunction]
pub fn cbrt(v: &Vector) -> Vector {
    v.cbrt()
}
/// Element-wise absolute value.
#[pyfunction]
pub fn abs(v: &Vector) -> Vector {
    v.abs()
}
#[pyfunction]
pub fn ceil(v: &Vector) -> Vector {
    v.ceil()
}
#[pyfunction]
pub fn floor(v: &Vector) -> Vector {
    v.floor()
}
#[pyfunction]
pub fn round(v: &Vector) -> Vector {
    v.round()
}
#[pyfunction]
pub fn trunc(v: &Vector) -> Vector {
    v.trunc()
}
/// Element-wise fractional part: x - floor(x).
#[pyfunction]
pub fn fract(v: &Vector) -> Vector {
    v.fract()
}
/// Element-wise signum: -1, 0, or +1.
#[pyfunction]
pub fn signum(v: &Vector) -> Vector {
    v.signum()
}
/// Element-wise reciprocal: 1/x.
#[pyfunction]
pub fn recip(v: &Vector) -> Vector {
    v.recip()
}
