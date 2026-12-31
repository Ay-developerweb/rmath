#![allow(unexpected_cfgs)]
#![allow(unused_imports, deprecated, dead_code)]
use pyo3::prelude::*;

mod alloc;
mod processes;
mod program;
mod sampling;
mod table_csv;
mod array;
mod np_guard;
mod constants;
mod diagnostics;
mod scalar;
mod stats;
mod vector;
mod geometry;
mod special;
mod signal;
mod slicing;
mod calculus;
mod rng;

/// RMath: A high-performance, multi-threaded mathematical toolkit in Rust.
/// NumPy-style clip: never panics. A NaN bound gives NaN, inverted bounds give `hi`.
/// (`x != x` is the NaN test that also compiles for integers.)
#[allow(clippy::eq_op)]
pub(crate) fn clip_value<T: PartialOrd + Copy>(x: T, lo: T, hi: T) -> T {
    if lo != lo {
        return lo;
    }
    if hi != hi {
        return hi;
    }
    let y = if x < lo { lo } else { x };
    if y > hi { hi } else { y }
}

/// Whether a norm or std computed directly needs no rescaling (NaN included).
pub(crate) fn in_safe_range(x: f64) -> bool {
    x.is_nan() || (x.is_finite() && x > 1e-140)
}

/// Squares of very large or very small values overflow or vanish. When the direct
/// result `first` is unusable, apply `f` to the data divided by its largest
/// magnitude and scale back. `f` must be homogeneous of degree one (norm, std).
pub(crate) fn rescale_if_extreme(first: f64, data: &[f64], f: fn(&[f64]) -> f64) -> f64 {
    if in_safe_range(first) {
        return first;
    }
    let max = data.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    if !max.is_finite() || max == 0.0 {
        return first;
    }
    let scaled: Vec<f64> = data.iter().map(|x| x / max).collect();
    max * f(&scaled)
}

pub(crate) fn l2_of(data: &[f64]) -> f64 {
    data.iter().map(|x| x * x).sum::<f64>().sqrt()
}

pub(crate) fn sample_std_of(data: &[f64]) -> f64 {
    let n = data.len() as f64;
    let mean = data.iter().sum::<f64>() / n;
    (data.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0)).sqrt()
}

/// Set in a forked child, where no thread pool created by the parent has workers.
pub(crate) static FORKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Make the calling thread the only worker of a new Rayon pool, so parallel
/// operations run on it instead of waiting for workers that do not exist.
/// No threads are started. Called by `rmath` in a forked child.
#[pyfunction]
fn _use_current_thread_pool() {
    FORKED.store(true, std::sync::atomic::Ordering::SeqCst);
    // Fails if this thread already belongs to a pool (a fork of a fork),
    // and that pool is the one we want.
    if let Ok(pool) = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .use_current_thread()
        .build()
    {
        // The thread stays registered for the rest of its life.
        std::mem::forget(pool);
    }
}

/// `borrow_mut` that waits for other threads instead of panicking. A reader on
/// another thread keeps its borrow while it computes with the GIL released.
/// After the time limit (two threads waiting on each other's operands) this
/// falls back to `borrow_mut`, so it can never hang.
pub(crate) fn borrow_mut_waiting<'py, T>(obj: &Bound<'py, T>) -> PyRefMut<'py, T>
where
    T: pyo3::PyClass<Frozen = pyo3::pyclass::boolean_struct::False>,
{
    let start = std::time::Instant::now();
    while start.elapsed() < std::time::Duration::from_secs(5) {
        if let Ok(guard) = obj.try_borrow_mut() {
            return guard;
        }
        obj.py().allow_threads(std::thread::yield_now);
    }
    obj.borrow_mut()
}

#[pymodule]
fn _rmath(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add_function(wrap_pyfunction!(_use_current_thread_pool, m)?)?;
    m.add_function(wrap_pyfunction!(program::_eval_program, m)?)?;
    m.add_function(wrap_pyfunction!(sampling::_column_stack, m)?)?;
    m.add_function(wrap_pyfunction!(sampling::_nonzero, m)?)?;
    m.add_function(wrap_pyfunction!(sampling::_check_fits, m)?)?;
    m.add_function(wrap_pyfunction!(table_csv::_write_csv, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;

    // 1. Constants (rmath.constants)
    let constants_mod = PyModule::new(py, "constants")?;
    constants::register_constants(&constants_mod)?;
    m.add_submodule(&constants_mod)?;
    pyo3::py_run!(py, constants_mod, "import sys; sys.modules['rmath.constants'] = constants_mod");

    // 2. Scalar Operations (rmath.scalar)
    let scalar_mod = PyModule::new(py, "scalar")?;
    scalar::register_scalar(&scalar_mod)?;
    m.add_submodule(&scalar_mod)?;
    pyo3::py_run!(py, scalar_mod, "import sys; sys.modules['rmath.scalar'] = scalar_mod");

    // 3. Statistical Analysis (rmath.stats)
    let stats_mod = PyModule::new(py, "stats")?;
    stats::register_stats(&stats_mod)?;
    m.add_submodule(&stats_mod)?;
    pyo3::py_run!(py, stats_mod, "import sys; sys.modules['rmath.stats'] = stats_mod");

    // 4. Vectorized Core (rmath.vector)
    let vector_mod = PyModule::new(py, "vector")?;
    vector::register_vector(&vector_mod)?;
    m.add_submodule(&vector_mod)?;
    pyo3::py_run!(py, vector_mod, "import sys; sys.modules['rmath.vector'] = vector_mod");

    // 5. Array Core (rmath.array)
    let array_mod = PyModule::new(py, "array")?;
    array::register_array(&array_mod)?;
    m.add_submodule(&array_mod)?;
    pyo3::py_run!(py, array_mod, "import sys; sys.modules['rmath.array'] = array_mod");

    // 5.1 Linear Algebra (rmath.linalg)
    let linalg_mod = PyModule::new(py, "linalg")?;
    array::linalg::register_linalg(&linalg_mod)?;
    m.add_submodule(&linalg_mod)?;
    pyo3::py_run!(py, linalg_mod, "import sys; sys.modules['rmath.linalg'] = linalg_mod");

    // 5.2 Neural Networks (rmath.nn)
    let nn_mod = PyModule::new(py, "nn")?;
    array::ml::register_nn(&nn_mod)?;
    m.add_submodule(&nn_mod)?;
    pyo3::py_run!(py, nn_mod, "import sys; sys.modules['rmath.nn'] = nn_mod");

    // 5.3 Optimizers (rmath.nn.optim)
    let optim_mod = PyModule::new(py, "optim")?;
    array::optimizers::register_optim(&optim_mod)?;
    nn_mod.add_submodule(&optim_mod)?;
    pyo3::py_run!(py, optim_mod, "import sys; sys.modules['rmath.nn.optim'] = optim_mod");

    // 6. Geometry (rmath.geometry)
    let geom_mod = PyModule::new(py, "geometry")?;
    geometry::register_geometry(py, &geom_mod)?;
    m.add_submodule(&geom_mod)?;
    pyo3::py_run!(py, geom_mod, "import sys; sys.modules['rmath.geometry'] = geom_mod");

    // 7. Special Functions (rmath.special)
    let special_mod = PyModule::new(py, "special")?;
    special::register_special(&special_mod)?;
    m.add_submodule(&special_mod)?;
    pyo3::py_run!(py, special_mod, "import sys; sys.modules['rmath.special'] = special_mod");

    // 8. Signal Processing (rmath.signal)
    let signal_mod = PyModule::new(py, "signal")?;
    signal::register_signal(py, &signal_mod)?;
    m.add_submodule(&signal_mod)?;
    pyo3::py_run!(py, signal_mod, "import sys; sys.modules['rmath.signal'] = signal_mod");

    // 9. Diagnostics (rmath.diagnostics)
    let diagnostics_mod = PyModule::new(py, "diagnostics")?;
    diagnostics::register_diagnostics(&diagnostics_mod)?;
    m.add_submodule(&diagnostics_mod)?;
    pyo3::py_run!(py, diagnostics_mod, "import sys; sys.modules['rmath.diagnostics'] = diagnostics_mod");

    // 10. Calculus (rmath.calculus)
    let calculus_mod = PyModule::new(py, "calculus")?;
    calculus::register(py, &calculus_mod)?;
    m.add_submodule(&calculus_mod)?;
    pyo3::py_run!(py, calculus_mod, "import sys; sys.modules['rmath.calculus'] = calculus_mod");

    // Root-level functions
    m.add_function(wrap_pyfunction!(scalar::loop_range, m)?)?;
    m.add_function(wrap_pyfunction!(vector_sum, m)?)?;
    m.add_function(wrap_pyfunction!(vector_mean, m)?)?;
    m.add_function(wrap_pyfunction!(vector_min, m)?)?;
    m.add_function(wrap_pyfunction!(vector_max, m)?)?;

    // Diagnostics functions
    m.add_function(wrap_pyfunction!(diagnostics::profile, m)?)?;
    m.add_function(wrap_pyfunction!(diagnostics::memory_usage, m)?)?;
    m.add_function(wrap_pyfunction!(diagnostics::benchmark, m)?)?;

    // Autograd functions
    m.add_function(wrap_pyfunction!(array::autograd::is_grad_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(array::autograd::set_grad_enabled, m)?)?;

    // Root-level class aliases
    m.add_class::<scalar::Scalar>()?;
    m.add_class::<vector::Vector>()?;
    m.add_class::<vector::VectorInt>()?;
    m.add("IntVector", m.getattr("VectorInt")?)?;
    m.add_class::<array::Array>()?;
    m.add_class::<array::autograd::Tensor>()?;
    m.add_class::<array::lazy::LazyArray>()?;

    Ok(())
}

#[pyfunction(name = "sum")]
fn vector_sum(_py: Python<'_>, v: &Bound<'_, PyAny>) -> PyResult<f64> {
    if let Ok(vec) = v.extract::<PyRef<vector::Vector>>() {
        Ok(vec.sum())
    } else if let Ok(vec) = vector::Vector::py_new(Some(v.clone())) {
        Ok(vec.sum())
    } else {
        Err(pyo3::exceptions::PyTypeError::new_err("Expected Vector or Array compatible sequence"))
    }
}

#[pyfunction(name = "mean")]
fn vector_mean(_py: Python<'_>, v: &Bound<'_, PyAny>) -> PyResult<f64> {
    if let Ok(vec) = v.extract::<PyRef<vector::Vector>>() {
        Ok(vec.mean())
    } else if let Ok(vec) = vector::Vector::py_new(Some(v.clone())) {
        Ok(vec.mean())
    } else {
        Err(pyo3::exceptions::PyTypeError::new_err("Expected Vector or Array compatible sequence"))
    }
}

#[pyfunction(name = "min")]
fn vector_min(_py: Python<'_>, v: &Bound<'_, PyAny>) -> PyResult<f64> {
    if let Ok(vec) = v.extract::<PyRef<vector::Vector>>() {
        Ok(vec.min())
    } else if let Ok(vec) = vector::Vector::py_new(Some(v.clone())) {
        Ok(vec.min())
    } else {
        Err(pyo3::exceptions::PyTypeError::new_err("Expected Vector or Array compatible sequence"))
    }
}

#[pyfunction(name = "max")]
fn vector_max(_py: Python<'_>, v: &Bound<'_, PyAny>) -> PyResult<f64> {
    if let Ok(vec) = v.extract::<PyRef<vector::Vector>>() {
        Ok(vec.max())
    } else if let Ok(vec) = vector::Vector::py_new(Some(v.clone())) {
        Ok(vec.max())
    } else {
        Err(pyo3::exceptions::PyTypeError::new_err("Expected Vector or Array compatible sequence"))
    }
}
