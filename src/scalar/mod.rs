pub mod core;
pub mod ops;
pub mod math;
pub mod pipeline;
pub mod complex;
pub mod functions;

pub use core::Scalar;
pub use complex::Complex;
pub use pipeline::{LazyPipeline, loop_range, from_list, zeros, linspace, from_shared_buffer};

use pyo3::prelude::*;

/// Register the entire scalar subsystem into a Python submodule.
///
/// Exposes:
///   Classes  : Scalar, Complex, LazyPipeline
///   Functions: loop_range, from_list, zeros, linspace
///   Constants: pi, e, tau, inf, nan, sqrt2, ln2, ln10
pub fn register_scalar(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.setattr("__doc__", "rmath.scalar — high-performance scalar math operations backed by Rust.

This module provides Rust-accelerated scalar types and the LazyPipeline for loop fusion.
By wrapping 64-bit IEEE-754 floats in a native Rust container, we enable math operations 
that release the Python GIL and achieve significantly higher performance than pure Python 
loops.

Performance Philosophy:
    Rmath scalar operations are designed for high-throughput numeric workloads. 
    While Python's built-in `float` is highly optimized for general-purpose use, 
    `rmath.Scalar` allows for chaining operations that execute entirely in Rust, 
    avoiding the overhead of the Python interpreter for every intermediate step.

NaN and Error Policy:
    Rmath distinguishes between *operators* and *named methods*:
    
    1. Operators (+, -, *, /, **) follow IEEE-754 semantics strictly. They 
       never raise exceptions for domain errors; they return `NaN` or `inf` to 
       maintain interoperability with Python's numeric tower.
       
    2. Named Methods (.sqrt(), .log(), .pow()) are stricter. Since they represent 
       a deliberate mathematical call, they raise `ValueError` for domain 
       errors to help catch bugs early in the pipeline.

Import style::

    import rmath.scalar as rs
    s = rs.Scalar(1.0)
    result = s.sin().cos().exp()
")?;

    // --- Classes ---
    m.add_class::<Scalar>()?;
    m.add_class::<Complex>()?;
    m.add_class::<LazyPipeline>()?;

    // --- Free functions ---
    m.add_function(wrap_pyfunction!(loop_range, m)?)?;
    m.add_function(wrap_pyfunction!(from_list, m)?)?;
    m.add_function(wrap_pyfunction!(zeros, m)?)?;
    m.add_function(wrap_pyfunction!(linspace, m)?)?;

    // --- Arithmetic ---
    m.add_function(wrap_pyfunction!(functions::add, m)?)?;
    m.add_function(wrap_pyfunction!(functions::sub, m)?)?;
    m.add_function(wrap_pyfunction!(functions::mul, m)?)?;
    m.add_function(wrap_pyfunction!(functions::div, m)?)?;
    m.add_function(wrap_pyfunction!(functions::fmod, m)?)?;
    m.add_function(wrap_pyfunction!(functions::remainder, m)?)?;

    // --- Rounding ---
    m.add_function(wrap_pyfunction!(functions::ceil, m)?)?;
    m.add_function(wrap_pyfunction!(functions::floor, m)?)?;
    m.add_function(wrap_pyfunction!(functions::trunc, m)?)?;
    m.add_function(wrap_pyfunction!(functions::round, m)?)?;
    m.add_function(wrap_pyfunction!(functions::round_half_even, m)?)?;
    m.add_function(wrap_pyfunction!(functions::signum, m)?)?;
    m.add_function(wrap_pyfunction!(functions::clamp, m)?)?;
    m.add_function(wrap_pyfunction!(functions::lerp, m)?)?;

    // --- Roots / Powers ---
    m.add_function(wrap_pyfunction!(functions::sqrt, m)?)?;
    m.add_function(wrap_pyfunction!(functions::cbrt, m)?)?;
    m.add_function(wrap_pyfunction!(functions::root, m)?)?;
    m.add_function(wrap_pyfunction!(functions::pow, m)?)?;
    m.add_function(wrap_pyfunction!(functions::inv_sqrt, m)?)?;

    // --- Exp / Log ---
    m.add_function(wrap_pyfunction!(functions::exp, m)?)?;
    m.add_function(wrap_pyfunction!(functions::exp2, m)?)?;
    m.add_function(wrap_pyfunction!(functions::expm1, m)?)?;
    m.add_function(wrap_pyfunction!(functions::log, m)?)?;
    m.add_function(wrap_pyfunction!(functions::log2, m)?)?;
    m.add_function(wrap_pyfunction!(functions::log10, m)?)?;
    m.add_function(wrap_pyfunction!(functions::log1p, m)?)?;
    m.add_function(wrap_pyfunction!(functions::logsumexp2, m)?)?;

    // --- Trig ---
    m.add_function(wrap_pyfunction!(functions::sin, m)?)?;
    m.add_function(wrap_pyfunction!(functions::cos, m)?)?;
    m.add_function(wrap_pyfunction!(functions::tan, m)?)?;
    m.add_function(wrap_pyfunction!(functions::asin, m)?)?;
    m.add_function(wrap_pyfunction!(functions::acos, m)?)?;
    m.add_function(wrap_pyfunction!(functions::atan, m)?)?;
    m.add_function(wrap_pyfunction!(functions::atan2, m)?)?;
    m.add_function(wrap_pyfunction!(functions::hypot, m)?)?;

    // --- Hyperbolic ---
    m.add_function(wrap_pyfunction!(functions::sinh, m)?)?;
    m.add_function(wrap_pyfunction!(functions::cosh, m)?)?;
    m.add_function(wrap_pyfunction!(functions::tanh, m)?)?;
    m.add_function(wrap_pyfunction!(functions::asinh, m)?)?;
    m.add_function(wrap_pyfunction!(functions::acosh, m)?)?;
    m.add_function(wrap_pyfunction!(functions::atanh, m)?)?;

    // --- Geometry ---
    m.add_function(wrap_pyfunction!(functions::hypot_3d, m)?)?;
    m.add_function(wrap_pyfunction!(functions::fma, m)?)?;
    m.add_function(wrap_pyfunction!(functions::copysign, m)?)?;
    m.add_function(wrap_pyfunction!(functions::nextafter, m)?)?;
    m.add_function(wrap_pyfunction!(functions::degrees, m)?)?;
    m.add_function(wrap_pyfunction!(functions::radians, m)?)?;
    m.add_function(wrap_pyfunction!(functions::frexp, m)?)?;
    m.add_function(wrap_pyfunction!(functions::ulp, m)?)?;

    // --- Predicates ---
    m.add_function(wrap_pyfunction!(functions::isfinite, m)?)?;
    m.add_function(wrap_pyfunction!(functions::isinf, m)?)?;
    m.add_function(wrap_pyfunction!(functions::isnan, m)?)?;
    m.add_function(wrap_pyfunction!(functions::is_integer, m)?)?;
    m.add_function(wrap_pyfunction!(functions::isclose, m)?)?;

    // --- Integer ---
    m.add_function(wrap_pyfunction!(functions::factorial, m)?)?;
    m.add_function(wrap_pyfunction!(functions::gcd, m)?)?;
    m.add_function(wrap_pyfunction!(functions::lcm, m)?)?;
    m.add_function(wrap_pyfunction!(functions::is_power_of_two, m)?)?;
    m.add_function(wrap_pyfunction!(functions::next_power_of_two, m)?)?;
    m.add_function(wrap_pyfunction!(functions::is_prime, m)?)?;

    // --- Mathematical constants as Scalar values ---
    //
    // Exposing these as Scalar (not raw f64) means the user can feed them
    // directly into Scalar arithmetic without boxing:
    //   result = sc.Scalar(2.0) * sc.pi   # stays native throughout
    m.add("pi",    Scalar::new(std::f64::consts::PI))?;
    m.add("e",     Scalar::new(std::f64::consts::E))?;
    m.add("tau",   Scalar::new(std::f64::consts::TAU))?;
    m.add("sqrt2", Scalar::new(std::f64::consts::SQRT_2))?;
    m.add("ln2",   Scalar::new(std::f64::consts::LN_2))?;
    m.add("ln10",  Scalar::new(std::f64::consts::LN_10))?;

    // --- Special float values as Scalar ---
    m.add("inf",   Scalar::new(f64::INFINITY))?;
    m.add("nan",   Scalar::new(f64::NAN))?;

    Ok(())
}