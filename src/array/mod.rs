// src/array/mod.rs
// Wires all array submodules and exposes register_array()

pub mod core;
pub mod numeric;
pub mod conversion;
pub mod linalg;
pub mod autograd;
pub mod ml;
pub mod lazy;
mod aliases;

// Preserve legacy module paths referenced by lib.rs and cross-module code.
pub use linalg::gemm;
pub use autograd::optimizers;

pub use core::Array;
pub use core::ArrayBool;
pub use autograd::Tensor;
pub use lazy::{LazyArray, MmapArray, ChunkIterator, MmapChunkIterator};

use pyo3::prelude::*;

pub fn register_array(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.setattr("__doc__", "rmath.array — high-performance N-dimensional array engine.

This module provides the `Array` and `Tensor` classes, which are optimized 
for massively parallel numerical computing, deep learning, and GB-scale 
data processing.

Key Features:
    1. Parallel Core: Every element-wise operation (sin, exp, arithmetic) 
       automatically uses the Rayon thread pool for data > 8,192 elements.
    2. Tiered Storage:
       - Inline: Small arrays (<32 elements) use zero-allocation stack storage.
       - Heap: Shared memory via Arc-wrapped contiguous buffers.
       - Mmap: Memory-mapped files for processing datasets larger than RAM.
    3. Autograd Engine: The `Tensor` class provides a dynamic computational 
       graph with automatic differentiation for building neural networks.
    4. Interoperability: Zero-copy conversion to and from NumPy ndarrays.

Examples:
    >>> import rmath.array as ra
    >>> a = ra.randn(1000, 1000)
    >>> b = ra.ones(1000, 1000)
    >>> c = (a * b).exp().sum()
")?;

    let py = m.py();

    // Core Array class
    m.add_class::<Array>()?;
    m.add_class::<core::ArrayBool>()?;
    m.add_class::<core::ArrayBoolIter>()?;
    m.add_class::<Tensor>()?;
    m.add_class::<crate::rng::Generator>()?;
    m.add_class::<optimizers::SGD>()?;
    m.add_class::<optimizers::Adam>()?;
    m.add_class::<optimizers::AdamW>()?;
    m.add_class::<optimizers::StepLR>()?;
    m.add_class::<optimizers::ExponentialLR>()?;
    m.add_class::<optimizers::CosineAnnealingLR>()?;
    m.add_function(wrap_pyfunction!(optimizers::clip_grad_norm_, m)?)?;
    m.add_function(wrap_pyfunction!(optimizers::clip_grad_value_, m)?)?;
    m.add_function(wrap_pyfunction!(autograd::is_grad_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(autograd::set_grad_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(crate::rng::manual_seed, m)?)?;
    m.add_function(wrap_pyfunction!(crate::rng::seed_alias, m)?)?;
    m.add_function(wrap_pyfunction!(crate::rng::integers, m)?)?;
    m.add_function(wrap_pyfunction!(crate::rng::randint, m)?)?;
    m.add_function(wrap_pyfunction!(crate::rng::permutation, m)?)?;
    m.add_function(wrap_pyfunction!(crate::rng::choice, m)?)?;

    // Submodules
    let linalg_mod = PyModule::new(py, "linalg")?;
    linalg::register_linalg(&linalg_mod)?;
    m.add_submodule(&linalg_mod)?;
    
    let nn_mod = PyModule::new(py, "nn")?;
    ml::register_nn(&nn_mod)?;
    m.add_submodule(&nn_mod)?;

    let optim_mod = PyModule::new(py, "optim")?;
    optimizers::register_optim(&optim_mod)?;
    nn_mod.add_submodule(&optim_mod)?;

    // Lazy loading classes
    m.add_class::<LazyArray>()?;
    m.add_class::<MmapArray>()?;
    m.add_class::<ChunkIterator>()?;
    m.add_class::<MmapChunkIterator>()?;

    // Functional API
    m.add_function(wrap_pyfunction!(numeric::ops::arange, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::ops::array_range, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::ops::zeros, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::ops::column_stack, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::ops::ones, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::ops::randn, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::ops::rand_uniform, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::ops::array_rand, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::ops::rand_seeded, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::ops::randn_seeded, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::ops::uniform, m)?)?;
    m.add_function(wrap_pyfunction!(numeric::ops::normal, m)?)?;

    Ok(())
}