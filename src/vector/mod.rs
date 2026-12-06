pub mod core;
pub mod complex;
pub mod conversion;
pub mod indexing;
pub mod kernels;
pub mod numeric;
pub mod predicates;
pub mod sorting;
pub mod simd_trig;
mod aliases;

pub use core::{Vector, Vector32, Vector32Iter, VectorBool, VectorBoolIter, VectorInt, VectorIntIter, VectorInt32, VectorInt32Iter, VectorIter};

use pyo3::prelude::*;

/// Register the entire vector subsystem into a Python submodule.
///
/// Exposes:
///   Classes  : Vector, VectorIter, Vector32, Float32Vector, VectorInt, IntVector
///   Constructors: zeros, ones, full, arange, linspace, rand, randn,
///                 rand_seeded, randn_seeded, sum_range
///   Math fns : sin, cos, tan, asin, acos, atan, sinh, cosh, tanh,
///              exp, exp2, expm1, log, log2, log10, log1p, sqrt, cbrt,
///              abs, ceil, floor, round, trunc, fract, signum, recip
///   Reducers : vsum, prod, mean, variance, pop_variance, std_dev,
///              pop_std_dev, median, percentile, vmin, vmax, argmin,
///              argmax, norm, norm_l1, norm_inf, norm_lp, dot
///   Arithmetic: add_scalar, sub_scalar, mul_scalar, div_scalar,
///               pow_scalar, clamp, add_vec, sub_vec, mul_vec, div_vec
///   Predicates: isnan, isfinite, isinf, is_integer, is_prime
pub fn register_vector(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.setattr("__doc__", "rmath.vector — high-performance parallelized element-wise math.

This module provides the `Vector` and `Vector32` classes and functional wrappers for performing 
massively parallel mathematical operations on 1D numeric data. 

Key Features:
    1. Parallel Execution: Operations on large vectors (>8,192 elements) 
       automatically use the Rayon thread pool, bypassing the Python GIL.
       Thread safety is guaranteed via Rust's Send/Sync traits.
       
    2. Multi-Precision Support: 
       - Vector (float64 double-precision)
       - Vector32 / Float32Vector (float32 single-precision with 8-way AVX2 SIMD)
       - Seamless bi-directional casting via `.astype()`
       
    3. Tiered Storage: 
       - Inline: Small vectors (<32/64 elements) use zero-allocation stack storage.
       - Heap: Large vectors use Arc<Vec<T>> for efficient sharing and COW mutation.
       
    4. Loop Fusion: The `.lazy()` method allows bridging into `LazyPipeline` 
       for complex chains, fusing multiple maps and filters into a single pass.

Usage:
    >>> import rmath.vector as rv
    >>> v = rv.Vector32([1, 2, 3])
    >>> (v * 2.0).sum()
    12.0
")?;

    // --- Classes ---
    m.add_class::<Vector>()?;
    m.add_class::<VectorIter>()?;
    m.add_class::<Vector32>()?;
    m.add_class::<Vector32Iter>()?;
    m.add("Float32Vector", m.getattr("Vector32")?)?;
    m.add_class::<VectorInt>()?;
    m.add_class::<VectorIntIter>()?;
    m.add("IntVector", m.getattr("VectorInt")?)?;
    m.add_class::<VectorInt32>()?;
    m.add_class::<VectorInt32Iter>()?;

    m.add_class::<VectorBool>()?;
    m.add_class::<VectorBoolIter>()?;
    m.add("Int32Vector", m.getattr("VectorInt32")?)?;
    m.add_class::<complex::ComplexVector>()?;

    // --- Constructors ---
    m.add_function(wrap_pyfunction!(core::vector::zeros, m)?)?;
    m.add_function(wrap_pyfunction!(core::vector::ones, m)?)?;
    m.add_function(wrap_pyfunction!(core::vector::full, m)?)?;
    m.add_function(wrap_pyfunction!(core::vector::arange, m)?)?;
    m.add_function(wrap_pyfunction!(core::vector::vector_range, m)?)?;
    m.add_function(wrap_pyfunction!(core::vector::linspace, m)?)?;
    m.add_function(wrap_pyfunction!(core::vector::sum_range, m)?)?;
    m.add_function(wrap_pyfunction!(core::vector::vector_rand, m)?)?;
    m.add_function(wrap_pyfunction!(core::vector::vector_randn, m)?)?;
    m.add_function(wrap_pyfunction!(core::vector::rand_seeded, m)?)?;
    m.add_function(wrap_pyfunction!(core::vector::randn_seeded, m)?)?;
    m.add_function(wrap_pyfunction!(crate::rng::manual_seed, m)?)?;
    m.add_function(wrap_pyfunction!(crate::rng::seed_alias, m)?)?;
    m.add_function(wrap_pyfunction!(crate::rng::integers, m)?)?;
    m.add_function(wrap_pyfunction!(crate::rng::randint, m)?)?;
    m.add_function(wrap_pyfunction!(crate::rng::permutation, m)?)?;
    m.add_function(wrap_pyfunction!(crate::rng::choice, m)?)?;
    m.add_function(wrap_pyfunction!(conversion::numpy::from_numpy, m)?)?;

    // --- Math ---
    m.add_function(wrap_pyfunction!(numeric::math::sin, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::cos, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::tan, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::asin, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::acos, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::atan, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::sinh, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::cosh, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::tanh, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::exp, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::exp2, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::expm1, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::log, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::log2, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::log10, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::log1p, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::sqrt, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::cbrt, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::abs, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::ceil, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::floor, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::round, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::trunc, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::fract, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::signum, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::math::recip, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::reductions::dot, m)?)?;

    // --- Reducers ---
    m.add_function(wrap_pyfunction!(numeric::reductions::vsum, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::reductions::prod, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::reductions::mean, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::reductions::variance, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::reductions::pop_variance, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::reductions::std_dev, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::reductions::pop_std_dev, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::reductions::median, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::reductions::percentile, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::reductions::vmin, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::reductions::vmax, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::reductions::argmin, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::reductions::argmax, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::reductions::norm, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::reductions::norm_l1, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::reductions::norm_inf, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::reductions::norm_lp, m)?)?;

    // --- Arithmetic ---
    m.add_function(wrap_pyfunction!(numeric::arithmetic::add_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::arithmetic::sub_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::arithmetic::mul_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::arithmetic::div_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::arithmetic::pow_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::arithmetic::clamp, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::arithmetic::add_vec, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::arithmetic::sub_vec, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::arithmetic::mul_vec, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::arithmetic::div_vec, m)?)?;

    // --- Predicates ---
    m.add_function(wrap_pyfunction!(predicates::isnan, m)?)?;
    m.add_function(wrap_pyfunction!(predicates::isfinite, m)?)?;
    m.add_function(wrap_pyfunction!(predicates::isinf, m)?)?;
    m.add_function(wrap_pyfunction!(predicates::is_integer, m)?)?;
    m.add_function(wrap_pyfunction!(predicates::is_prime, m)?)?;

    // --- Sorting and Selection ---
    m.add_function(wrap_pyfunction!(sorting::sorting::sort, m)?)?;
    m.add_function(wrap_pyfunction!(sorting::sorting::argsort, m)?)?;
    m.add_function(wrap_pyfunction!(sorting::sorting::unique, m)?)?;
    m.add_function(wrap_pyfunction!(sorting::sorting::topk, m)?)?;

    Ok(())
}