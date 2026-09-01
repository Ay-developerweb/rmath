use super::core::Vector;
use super::vector_int::VectorInt;
use ::rand::prelude::*;
use ::rand::rngs::StdRng;
use ::rand::SeedableRng;
use ::rand_distr::{Distribution, StandardNormal};
use pyo3::prelude::*;
use pyo3::types::PyList;
use rayon::prelude::*;

// ---------------------------------------------------------------------------
// Random constructors
// ---------------------------------------------------------------------------

/// Uniform random vector in [0, 1).
///
/// Examples:
///     >>> from rmath.vector import rand
///     >>> v = rand(100)
#[pyfunction(name = "rand")]
pub fn vector_rand(n: usize) -> Vector {
    let data: Vec<f64> = if n >= 8192 {
        (0..n)
            .into_par_iter()
            .map_init(|| ::rand::thread_rng(), |rng, _| rng.r#gen::<f64>())
            .collect()
    } else {
        let mut rng = ::rand::thread_rng();
        (0..n).map(|_| rng.r#gen::<f64>()).collect()
    };
    Vector::new(data)
}

/// Standard-normal random vector (mean=0, std=1).
///
/// Examples:
///     >>> from rmath.vector import randn
///     >>> v = randn(100)
#[pyfunction(name = "randn")]
pub fn vector_randn(n: usize) -> Vector {
    let data: Vec<f64> = if n >= 8192 {
        (0..n)
            .into_par_iter()
            .map_init(|| ::rand::thread_rng(), |rng, _| rng.sample(StandardNormal))
            .collect()
    } else {
        let mut rng = ::rand::thread_rng();
        let dist = StandardNormal;
        (0..n).map(|_| dist.sample(&mut rng)).collect()
    };
    Vector::new(data)
}

/// Seeded uniform random vector — reproducible.
/// Uses StdRng (ChaCha-based, available in rand 0.8 without extra features).
#[pyfunction]
pub fn rand_seeded(n: usize, seed: u64) -> Vector {
    vector_rand_seeded(n, seed)
}

/// Seeded standard-normal random vector — reproducible.
#[pyfunction]
pub fn randn_seeded(n: usize, seed: u64) -> Vector {
    let mut rng = StdRng::seed_from_u64(seed);
    let dist = StandardNormal;
    Vector::new((0..n).map(|_| dist.sample(&mut rng)).collect())
}

/// Internal — callable from core.rs without PyO3 overhead.
pub fn vector_rand_seeded(n: usize, seed: u64) -> Vector {
    let mut rng = StdRng::seed_from_u64(seed);
    Vector::new((0..n).map(|_| rng.r#gen::<f64>()).collect())
}

// ---------------------------------------------------------------------------
// Constructors
// ---------------------------------------------------------------------------

/// Create a Vector with a range of values.
///
/// Usage: `arange(stop)` or `arange(start, stop, step)`.
///
/// Examples:
///     >>> from rmath.vector import arange
///     >>> arange(1, 5)
///     Vector([1.0, 2.0, 3.0, 4.0])
#[pyfunction]
#[pyo3(signature = (start, stop = None, step = None))]
pub fn arange(
    start: &Bound<'_, PyAny>,
    stop: Option<&Bound<'_, PyAny>>,
    step: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyObject> {
    vector_range(start, stop, step)
}

#[pyfunction(name = "range")]
#[pyo3(signature = (start, stop = None, step = None))]
pub fn vector_range(
    start: &Bound<'_, PyAny>,
    stop: Option<&Bound<'_, PyAny>>,
    step: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyObject> {
    Python::with_gil(|py| {
        // Detect if all arguments are integers
        let all_int = start.extract::<i64>().is_ok()
            && stop.as_ref().map_or(true, |s| s.extract::<i64>().is_ok())
            && step.as_ref().map_or(true, |s| s.extract::<i64>().is_ok());

        if all_int {
            let s = start.extract::<i64>()?;
            let e = match &stop {
                Some(x) => x.extract::<i64>()?,
                None => 0,
            };
            let st = match &step {
                Some(x) => x.extract::<i64>()?,
                None => 1,
            };
            if st == 0 {
                return Err(pyo3::exceptions::PyValueError::new_err("step cannot be zero"));
            }
            let (start_val, stop_val) = if stop.is_some() { (s, e) } else { (0, s) };
            let mut out = Vec::new();
            let mut cur = start_val;
            if st > 0 {
                while cur < stop_val { out.push(cur); cur += st; }
            } else {
                while cur > stop_val { out.push(cur); cur += st; }
            }
            Ok(VectorInt::new(out).into_py(py))
        } else {
            let s = start.extract::<f64>()?;
            let e = match &stop {
                Some(x) => x.extract::<f64>()?,
                None => 0.0,
            };
            let st = match &step {
                Some(x) => x.extract::<f64>()?,
                None => 1.0,
            };
            if st == 0.0 {
                return Err(pyo3::exceptions::PyValueError::new_err("step cannot be zero"));
            }
            let (start_val, stop_val) = if stop.is_some() { (s, e) } else { (0.0, s) };
            Ok(Vector::arange(start_val, Some(stop_val), st).into_py(py))
        }
    })
}

/// Create a Vector directly from a NumPy ndarray without Python iteration.
#[pyfunction]
pub fn from_numpy(arr: &Bound<'_, PyAny>) -> PyResult<Vector> {
    Vector::from_numpy(arr)
}

/// Create a Vector with `num` evenly spaced values from `start` to `stop`.
///
/// If `num` is 1, returns `[start]`. If `num` is 0, returns an empty vector.
///
/// Examples:
///     >>> from rmath.vector import linspace
///     >>> linspace(0, 1, 5)
///     Vector([0.0, 0.25, 0.5, 0.75, 1.0])
#[pyfunction]
pub fn linspace(start: f64, stop: f64, num: usize) -> Vector {
    Vector::linspace(start, stop, num)
}

/// Create a new Vector of length `n` filled with zeros.
///
/// Optimized for zero-allocation when `n <= 32`.
/// If dtype="int64", returns a VectorInt instead.
#[pyfunction]
#[pyo3(signature = (n, dtype = None))]
pub fn zeros(n: usize, dtype: Option<&str>) -> PyObject {
    Python::with_gil(|py| {
        match dtype {
            Some("int64") | Some("int") | Some("i64") => VectorInt::zeros_internal(n).into_py(py),
            _ => Vector::zeros_internal(n).into_py(py),
        }
    })
}

/// Create a new Vector of length `n` filled with ones.
///
/// Optimized for zero-allocation when `n <= 32`.
/// If dtype="int64", returns a VectorInt instead.
#[pyfunction]
#[pyo3(signature = (n, dtype = None))]
pub fn ones(n: usize, dtype: Option<&str>) -> PyObject {
    Python::with_gil(|py| {
        match dtype {
            Some("int64") | Some("int") | Some("i64") => VectorInt::ones_internal(n).into_py(py),
            _ => Vector::ones_internal(n).into_py(py),
        }
    })
}

/// Create a new Vector of length `n` filled with a specific value.
///
/// Optimized for zero-allocation when `n <= 32`.
/// If val is an integer, returns VectorInt; if float, returns Vector.
#[pyfunction]
#[pyo3(signature = (n, val))]
pub fn full(n: usize, val: &Bound<'_, PyAny>) -> PyObject {
    Python::with_gil(|py| {
        if let Ok(i) = val.extract::<i64>() {
            VectorInt::full_internal(n, i).into_py(py)
        } else if let Ok(f) = val.extract::<f64>() {
            Vector::full_internal(n, f).into_py(py)
        } else {
            Vector::full_internal(n, 0.0).into_py(py)
        }
    })
}

#[pyfunction]
#[pyo3(signature = (start_or_stop, stop = None, step = 1.0))]
pub fn sum_range(start_or_stop: f64, stop: Option<f64>, step: f64) -> f64 {
    Vector::sum_range(start_or_stop, stop, step)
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

// ---------------------------------------------------------------------------
// Free-function arithmetic
// ---------------------------------------------------------------------------

/// Add a scalar to every element.
#[pyfunction]
pub fn add_scalar(v: &Vector, s: f64) -> Vector {
    v.map_internal(move |x| x + s)
}
/// Subtract a scalar from every element.
#[pyfunction]
pub fn sub_scalar(v: &Vector, s: f64) -> Vector {
    v.map_internal(move |x| x - s)
}
/// Multiply every element by a scalar.
#[pyfunction]
pub fn mul_scalar(v: &Vector, s: f64) -> Vector {
    v.map_internal(move |x| x * s)
}
/// Divide every element by a scalar. Raises `ZeroDivisionError` on zero.
#[pyfunction]
pub fn div_scalar(v: &Vector, s: f64) -> PyResult<Vector> {
    if s == 0.0 {
        return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
            "division by zero",
        ));
    }
    Ok(v.map_internal(move |x| x / s))
}
/// Element-wise power with a scalar exponent.
#[pyfunction]
pub fn pow_scalar(v: &Vector, e: f64) -> Vector {
    v.pow_scalar(e)
}
/// Clamp each element to [lo, hi].
#[pyfunction]
pub fn clamp(v: &Vector, lo: f64, hi: f64) -> Vector {
    v.clamp(lo, hi)
}

/// Element-wise addition of two vectors.
#[pyfunction]
pub fn add_vec(v1: &Vector, v2: &Vector) -> PyResult<Vector> {
    v1.zip_map_internal(v2, move |a, b| a + b)
}
/// Element-wise subtraction of two vectors.
#[pyfunction]
pub fn sub_vec(v1: &Vector, v2: &Vector) -> PyResult<Vector> {
    v1.zip_map_internal(v2, move |a, b| a - b)
}
/// Element-wise multiplication of two vectors.
#[pyfunction]
pub fn mul_vec(v1: &Vector, v2: &Vector) -> PyResult<Vector> {
    v1.zip_map_internal(v2, move |a, b| a * b)
}
/// Element-wise division of two vectors.
#[pyfunction]
pub fn div_vec(v1: &Vector, v2: &Vector) -> PyResult<Vector> {
    // Documents IEEE behaviour: 0-divisors yield INFINITY, not an error.
    v1.zip_map_internal(v2, move |a, b| a / b)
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
#[pyfunction]
pub fn is_prime(v: &Vector) -> Vec<bool> {
    v.is_prime()
}
