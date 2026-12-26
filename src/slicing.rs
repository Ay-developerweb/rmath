//! Python slice semantics shared by the container types.

use pyo3::types::PySliceIndices;

/// The positions a resolved slice selects, in order. Handles negative steps.
pub(crate) fn slice_positions(s: &PySliceIndices) -> Vec<usize> {
    (0..s.slicelength as isize)
        .map(|k| (s.start + k * s.step) as usize)
        .collect()
}
