//! The `Vector` type definition and its Python iterator (`VectorIter`).

use pyo3::prelude::*;
use std::sync::Arc;

use super::storage::VectorStorage;
use super::INLINE_MAX;

/// A high-performance, parallelized 1D numeric container.
///
/// `Vector` is optimized for linear scans and high-speed element-wise math.
/// It uses a tiered storage engine to bypass heap allocations for small
/// data vectors (<32 elements), ensuring L1-cache speed.
///
/// Performance:
///     Heavy loops run in parallel via Rayon, releasing the Python GIL:
///     transcendentals (sin, exp) at >= 8,192 elements, cheap arithmetic
///     (add, abs, pow) at >= 32,768 elements (matching Array).
///
/// Storage Model:
///     - Inline: Small vectors reside on the Rust stack.
///     - Heap: Large vectors use thread-safe shared memory (Arc).
///       Mutation (via __setitem__) uses Copy-on-Write semantics.
///
/// # Examples
/// ```python
/// from rmath import Vector
/// v = Vector.range(1_000_000)
/// print(v.mean())
/// ```
#[pyclass(module = "rmath.vector")]
#[derive(Clone)]
pub struct Vector {
    pub storage: VectorStorage,
}

// ---------------------------------------------------------------------------
// VectorIter — enables `for x in v:` from Python
//
// IterSource separates the two storage cases so that:
//   Heap vectors  → Arc::clone in __iter__ (O(1), no memcopy, no allocation)
//   Inline vectors → copy ≤32 f64 = ≤256 bytes in __iter__ (unavoidable)
//
// __next__ yields plain f64 → Python float.
// Yielding Scalar would cost one additional PyObject allocation per element
// (~170 ns × N), which on a 100k-element vector adds ~17 ms for nothing.
// Users who need Scalar can wrap: sc.Scalar(x)
// ---------------------------------------------------------------------------

// Not a #[pyclass] — internal enum, lives inside VectorIter only.
enum IterSource {
    Inline([f64; INLINE_MAX], usize),
    Heap(Arc<Vec<f64>>),
    VirtualRange { start: f64, step: f64, count: usize },
    Projected { mapping: Arc<dyn Fn(usize) -> f64 + Send + Sync>, count: usize },
}

#[pyclass(module = "rmath")]
pub struct VectorIter {
    source: IterSource,
    pos: usize,
}

#[pymethods]
impl VectorIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self) -> Option<f64> {
        let val = match &self.source {
            IterSource::Inline(buf, n) => {
                if self.pos >= *n { return None; }
                buf[self.pos]
            }
            IterSource::Heap(arc) => {
                if self.pos >= arc.len() { return None; }
                arc[self.pos]
            }
            IterSource::VirtualRange { start, step, count } => {
                if self.pos >= *count { return None; }
                *start + self.pos as f64 * *step
            }
            IterSource::Projected { mapping, count } => {
                if self.pos >= *count { return None; }
                mapping(self.pos)
            }
        };
        self.pos += 1;
        Some(val)
    }
}

#[pymethods]
impl Vector {
    pub fn __iter__(&self) -> VectorIter {
        match &self.storage {
            VectorStorage::Heap(arc) => VectorIter {
                source: IterSource::Heap(Arc::clone(arc)),
                pos: 0,
            },
            VectorStorage::Inline(arr, n) => {
                let mut buf = [0.0_f64; INLINE_MAX];
                buf[..*n].copy_from_slice(&arr[..*n]);
                VectorIter {
                    source: IterSource::Inline(buf, *n),
                    pos: 0,
                }
            }
            VectorStorage::VirtualRange { start, step, count } => VectorIter {
                source: IterSource::VirtualRange { start: *start, step: *step, count: *count },
                pos: 0,
            },
            VectorStorage::Projected { mapping, count } => VectorIter {
                source: IterSource::Projected { mapping: Arc::clone(mapping), count: *count },
                pos: 0,
            },
        }
    }
}
