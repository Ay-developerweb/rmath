use pyo3::prelude::*;
use crate::scalar::core::Scalar;

// ── Arithmetic ──────────────────────────────────────────────────────────────

#[pyfunction]
pub fn add(a: f64, b: f64) -> f64 { a + b }

#[pyfunction]
pub fn sub(a: f64, b: f64) -> f64 { a - b }

#[pyfunction]
pub fn mul(a: f64, b: f64) -> f64 { a * b }

#[pyfunction]
pub fn div(a: f64, b: f64) -> PyResult<f64> {
    if b == 0.0 {
        return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero"));
    }
    Ok(a / b)
}

#[pyfunction]
pub fn fmod(x: f64, y: f64) -> f64 { x % y }

#[pyfunction]
pub fn remainder(x: f64, y: f64) -> f64 {
    // Python's % operator: floor modulus (sign follows y)
    x - (x / y).floor() * y
}

// ── Rounding ────────────────────────────────────────────────────────────────

#[pyfunction]
pub fn ceil(x: f64) -> f64 { x.ceil() }

#[pyfunction]
pub fn floor(x: f64) -> f64 { x.floor() }

#[pyfunction]
pub fn trunc(x: f64) -> f64 { x.trunc() }

#[pyfunction]
pub fn round(x: f64) -> f64 { x.round() }

#[pyfunction]
pub fn round_half_even(x: f64) -> f64 {
    // banker's rounding: ties to even
    let floor = x.floor();
    let frac = x - floor;
    if (frac - 0.5).abs() < f64::EPSILON {
        // tie — round to even
        if floor as i64 % 2 == 0 { floor } else { floor + 1.0 }
    } else {
        x.round()
    }
}

#[pyfunction]
pub fn signum(x: f64) -> f64 {
    if x.is_nan() { f64::NAN } else if x == 0.0 { 0.0 } else { x.signum() }
}

#[pyfunction]
pub fn clamp(x: f64, low: f64, high: f64) -> PyResult<f64> {
    if low > high {
        return Err(pyo3::exceptions::PyValueError::new_err("clamp: low must be <= high"));
    }
    Ok(x.clamp(low, high))
}

#[pyfunction]
pub fn lerp(a: f64, b: f64, t: f64) -> f64 { a + t * (b - a) }

// ── Roots / Powers ──────────────────────────────────────────────────────────

#[pyfunction]
pub fn sqrt(x: f64) -> PyResult<f64> {
    if x < 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err("sqrt: domain error"));
    }
    Ok(x.sqrt())
}

#[pyfunction]
pub fn cbrt(x: f64) -> f64 { x.cbrt() }

#[pyfunction]
pub fn root(x: f64, n: i64) -> PyResult<f64> {
    if n == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("root: n must not be zero"));
    }
    if n < 0 {
        return root(x, -n).map(|v| 1.0 / v);
    }
    if x == 0.0 { return Ok(0.0); }
    if x < 0.0 && n % 2 == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("root: even root of negative"));
    }
    // For odd roots of negative numbers, compute on absolute value and negate
    if x < 0.0 {
        Ok(-(-x).powf(1.0 / n as f64))
    } else {
        Ok(x.powf(1.0 / n as f64))
    }
}

#[pyfunction]
pub fn pow(x: f64, exp: f64) -> PyResult<f64> {
    let r = x.powf(exp);
    if r.is_nan() && !x.is_nan() {
        return Err(pyo3::exceptions::PyValueError::new_err("pow: math domain error"));
    }
    Ok(r)
}

#[pyfunction]
pub fn inv_sqrt(x: f64) -> PyResult<f64> {
    if x <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err("inv_sqrt: domain error"));
    }
    Ok(1.0 / x.sqrt())
}

// ── Exp / Log ───────────────────────────────────────────────────────────────

#[pyfunction]
pub fn exp(x: f64) -> f64 { x.exp() }

#[pyfunction]
pub fn exp2(x: f64) -> f64 { x.exp2() }

#[pyfunction]
pub fn expm1(x: f64) -> f64 { x.exp_m1() }

#[pyfunction]
#[pyo3(signature = (x, base=None))]
pub fn log(x: f64, base: Option<f64>) -> PyResult<f64> {
    if x <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err("log: domain error"));
    }
    match base {
        None => Ok(x.ln()),
        Some(b) => {
            if b <= 0.0 || b == 1.0 {
                return Err(pyo3::exceptions::PyValueError::new_err("log: invalid base"));
            }
            Ok(x.log(b))
        }
    }
}

#[pyfunction]
pub fn log2(x: f64) -> PyResult<f64> {
    if x <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err("log2: domain error"));
    }
    Ok(x.log2())
}

#[pyfunction]
pub fn log10(x: f64) -> PyResult<f64> {
    if x <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err("log10: domain error"));
    }
    Ok(x.log10())
}

#[pyfunction]
pub fn log1p(x: f64) -> PyResult<f64> {
    if x <= -1.0 {
        return Err(pyo3::exceptions::PyValueError::new_err("log1p: domain error"));
    }
    Ok(x.ln_1p())
}

#[pyfunction]
pub fn logsumexp2(x: f64, y: f64) -> f64 {
    // numerically stable log(exp(x) + exp(y))
    let max = x.max(y);
    if max.is_infinite() {
        if x == f64::NEG_INFINITY && y == f64::NEG_INFINITY { return f64::NEG_INFINITY; }
        return max;
    }
    max + ((x - max).exp() + (y - max).exp()).ln()
}

// ── Trig ────────────────────────────────────────────────────────────────────

#[pyfunction]
pub fn sin(x: f64) -> PyResult<f64> {
    if x.is_infinite() {
        return Err(pyo3::exceptions::PyValueError::new_err("sin: input must be finite"));
    }
    Ok(x.sin())
}

#[pyfunction]
pub fn cos(x: f64) -> PyResult<f64> {
    if x.is_infinite() {
        return Err(pyo3::exceptions::PyValueError::new_err("cos: input must be finite"));
    }
    Ok(x.cos())
}

#[pyfunction]
pub fn tan(x: f64) -> PyResult<f64> {
    if x.is_infinite() {
        return Err(pyo3::exceptions::PyValueError::new_err("tan: input must be finite"));
    }
    Ok(x.tan())
}

#[pyfunction]
pub fn asin(x: f64) -> PyResult<f64> {
    if x < -1.0 || x > 1.0 {
        return Err(pyo3::exceptions::PyValueError::new_err("asin: domain error"));
    }
    Ok(x.asin())
}

#[pyfunction]
pub fn acos(x: f64) -> PyResult<f64> {
    if x < -1.0 || x > 1.0 {
        return Err(pyo3::exceptions::PyValueError::new_err("acos: domain error"));
    }
    Ok(x.acos())
}

#[pyfunction]
pub fn atan(x: f64) -> f64 { x.atan() }

#[pyfunction]
pub fn atan2(y: f64, x: f64) -> f64 { y.atan2(x) }

#[pyfunction]
pub fn hypot(x: f64, y: f64) -> f64 { x.hypot(y) }

// ── Hyperbolic ──────────────────────────────────────────────────────────────

#[pyfunction]
pub fn sinh(x: f64) -> f64 { x.sinh() }

#[pyfunction]
pub fn cosh(x: f64) -> f64 { x.cosh() }

#[pyfunction]
pub fn tanh(x: f64) -> f64 { x.tanh() }

#[pyfunction]
pub fn asinh(x: f64) -> f64 { x.asinh() }

#[pyfunction]
pub fn acosh(x: f64) -> PyResult<f64> {
    if x < 1.0 {
        return Err(pyo3::exceptions::PyValueError::new_err("acosh: domain error"));
    }
    Ok(x.acosh())
}

#[pyfunction]
pub fn atanh(x: f64) -> PyResult<f64> {
    if x <= -1.0 || x >= 1.0 {
        return Err(pyo3::exceptions::PyValueError::new_err("atanh: domain error"));
    }
    Ok(x.atanh())
}

// ── Geometry ────────────────────────────────────────────────────────────────

#[pyfunction]
pub fn hypot_3d(x: f64, y: f64, z: f64) -> f64 {
    // numerically stable sqrt(x^2 + y^2 + z^2)
    let max = x.abs().max(y.abs()).max(z.abs());
    if max == 0.0 || max.is_infinite() { return max.hypot(0.0); }
    let scale = max;
    let sum = (x / scale).powi(2) + (y / scale).powi(2) + (z / scale).powi(2);
    scale * sum.sqrt()
}

#[pyfunction]
pub fn fma(x: f64, y: f64, z: f64) -> f64 { x * y + z }

#[pyfunction]
pub fn copysign(x: f64, y: f64) -> f64 { x.copysign(y) }

#[pyfunction]
pub fn nextafter(x: f64, y: f64) -> f64 {
    if x == y { return x; }
    if x.is_nan() || y.is_nan() { return f64::NAN; }
    if x == 0.0 {
        return if y > 0.0 { f64::MIN_POSITIVE } else { -f64::MIN_POSITIVE };
    }
    let bits = x.to_bits();
    let next = if (x > 0.0) == (y > x) { bits + 1 } else { bits - 1 };
    f64::from_bits(next)
}

#[pyfunction]
pub fn degrees(x: f64) -> f64 { x.to_degrees() }

#[pyfunction]
pub fn radians(x: f64) -> f64 { x.to_radians() }

#[pyfunction]
pub fn frexp(x: f64) -> (f64, i32) {
    if x == 0.0 { return (0.0, 0); }
    if x.is_nan() { return (f64::NAN, 0); }
    if x.is_infinite() { return (x, 0); }
    let bits = x.to_bits();
    let sign = bits >> 63;
    let biased_exp = ((bits >> 52) & 0x7FF) as i32;
    let mantissa = (bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FE0_0000_0000_0000;
    let e = biased_exp - 1022;
    let m = f64::from_bits((sign << 63) | mantissa);
    (m, e)
}

#[pyfunction]
pub fn ulp(x: f64) -> f64 {
    if x.is_nan() { return f64::NAN; }
    if x.is_infinite() { return f64::INFINITY; }
    let bits = x.to_bits();
    let next = if x >= 0.0 { bits + 1 } else { bits - 1 };
    (f64::from_bits(next) - x).abs()
}

// ── Predicates ──────────────────────────────────────────────────────────────

#[pyfunction]
pub fn isfinite(x: f64) -> bool { x.is_finite() }

#[pyfunction]
pub fn isinf(x: f64) -> bool { x.is_infinite() }

#[pyfunction]
pub fn isnan(x: f64) -> bool { x.is_nan() }

#[pyfunction]
pub fn is_integer(x: f64) -> bool {
    if x.is_infinite() || x.is_nan() { false } else { x.fract() == 0.0 }
}

#[pyfunction]
#[pyo3(signature = (a, b, rel_tol=1e-9, abs_tol=0.0))]
pub fn isclose(a: f64, b: f64, rel_tol: f64, abs_tol: f64) -> bool {
    if a == b { return true; }
    if a.is_infinite() || b.is_infinite() { return false; }
    let diff = (a - b).abs();
    let largest = a.abs().max(b.abs());
    diff <= rel_tol * largest + abs_tol
}

// ── Integer / Bitwise ───────────────────────────────────────────────────────

#[pyfunction]
pub fn factorial(n: i64) -> PyResult<u128> {
    if n < 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("factorial: negative input"));
    }
    if n > 34 {
        return Err(pyo3::exceptions::PyOverflowError::new_err("factorial: overflow"));
    }
    let mut result: u128 = 1;
    for i in 2..=n as u128 {
        result = result.checked_mul(i)
            .ok_or_else(|| pyo3::exceptions::PyOverflowError::new_err("factorial: overflow"))?;
    }
    Ok(result)
}

#[pyfunction]
pub fn gcd(a: i64, b: i64) -> i64 {
    let mut a = a.abs();
    let mut b = b.abs();
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

#[pyfunction]
pub fn lcm(a: i64, b: i64) -> PyResult<i64> {
    if a == 0 || b == 0 { return Ok(0); }
    let g = gcd(a, b);
    Ok((a / g).checked_mul(b)
        .ok_or_else(|| pyo3::exceptions::PyOverflowError::new_err("lcm: overflow"))?
        .abs())
}

#[pyfunction]
pub fn is_power_of_two(n: i64) -> bool { n > 0 && (n & (n - 1)) == 0 }

#[pyfunction]
pub fn next_power_of_two(n: i64) -> PyResult<i64> {
    if n <= 0 { return Ok(1); }
    if n > (1i64 << 62) {
        return Err(pyo3::exceptions::PyOverflowError::new_err("next_power_of_two: overflow"));
    }
    let mut p = 1i64;
    while p < n { p <<= 1; }
    Ok(p)
}

#[pyfunction]
pub fn is_prime(n: i64) -> bool {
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
