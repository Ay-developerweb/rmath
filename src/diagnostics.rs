use crate::array::core::ArrayStorage;
use crate::array::Array;
use pyo3::prelude::*;

#[pyfunction]
pub fn profile(py: Python<'_>, arr: &Array) -> PyResult<PyObject> {
    let storage_tier = match &arr.storage {
        ArrayStorage::Inline(_, _) => "inline",
        ArrayStorage::Heap(_) => "heap",
        ArrayStorage::InlineF32(_, _) => "inline_f32",
        ArrayStorage::HeapF32(_) => "heap_f32",
    };
    let elem_bytes = if arr.is_f32() { 4usize } else { 8usize };
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("shape", arr.shape.clone())?;
    dict.set_item("ndim", arr.ndim())?;
    dict.set_item("size", arr.len())?;
    dict.set_item("dtype", arr.dtype.clone())?;
    dict.set_item("is_contiguous", arr.is_contiguous())?;
    dict.set_item("storage_tier", storage_tier)?;
    dict.set_item("memory_bytes", arr.len() * elem_bytes)?;
    Ok(dict.into_any().unbind())
}

#[pyfunction]
pub fn memory_usage(arr: &Array) -> usize {
    arr.len() * 8
}

#[pyfunction]
pub fn benchmark(py: Python<'_>, arr: &Array, op: &str) -> PyResult<f64> {
    let start = std::time::Instant::now();
    match op {
        "sum" => {
            // Clone data out before allow_threads — arr borrows Python heap (not Send)
            let data = arr.to_contiguous().data().to_vec();
            py.allow_threads(|| {
                let _: f64 = data.iter().sum();
            });
        }
        "mean" => {
            let data = arr.to_contiguous().data().to_vec();
            py.allow_threads(|| {
                let n = data.len();
                let _: f64 = if n > 0 { data.iter().sum::<f64>() / n as f64 } else { 0.0 };
            });
        }
        "matmul_self" => {
            // matmul_array returns PyResult — requires the GIL, must not use allow_threads
            let a = arr.clone();
            let _ = a.matmul_array(&a).ok();
        }
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Unknown benchmark op '{}'. Supported: sum, mean, matmul_self",
                op
            )));
        }
    }
    let elapsed = start.elapsed().as_secs_f64() * 1000.0;
    Ok(elapsed)
}

pub fn register_diagnostics(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(profile, m)?)?;
    m.add_function(wrap_pyfunction!(memory_usage, m)?)?;
    m.add_function(wrap_pyfunction!(benchmark, m)?)?;
    Ok(())
}
