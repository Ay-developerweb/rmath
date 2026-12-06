//! Vector storage tier — the three-tier memory model backing `Vector`.

use std::sync::Arc;

use super::INLINE_MAX;

// ---------------------------------------------------------------------------
// VectorStorage
//
// Three-tier:
//   Inline       — stack array, zero heap allocation, zero GC pressure
//   Heap         — Arc<Vec<f64>>, shared-ownership, clone-on-write for mutation
//   VirtualRange — O(1) storage for linear sequences
//
// The Inline tier is maintained across operations: map_inline keeps small
// results small.  Only when a result genuinely exceeds INLINE_MAX does it
// graduate to Heap.
// ---------------------------------------------------------------------------
/// Internal storage representation for the Vector engine.
///
/// Implements a three-tier memory model:
/// - `Inline`: Stack-allocated for zero-overhead math on small vectors (<32 elements).
/// - `Heap`: Shared memory via Arc<Vec<f64>> for large datasets.
/// - `VirtualRange`: Zero-allocation metadata for large ranges.
#[derive(Clone)]
pub enum VectorStorage {
    Inline([f64; INLINE_MAX], usize),
    Heap(Arc<Vec<f64>>),
    VirtualRange {
        start: f64,
        step: f64,
        count: usize,
    },
    /// A "Projected" vector is a functional representation: y = f(i).
    /// This allows O(1) storage for massive computed vectors (e.g. sin(range(1B))).
    Projected {
        mapping: Arc<dyn Fn(usize) -> f64 + Send + Sync>,
        count: usize,
    },
}
