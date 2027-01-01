//! Python slice semantics shared by the container types.

use pyo3::types::PySliceIndices;
use rayon::prelude::*;

/// The positions a resolved slice selects, in order. Handles negative steps.
pub(crate) fn slice_positions(s: &PySliceIndices) -> Vec<usize> {
    (0..s.slicelength as isize)
        .map(|k| (s.start + k * s.step) as usize)
        .collect()
}

const PARALLEL_FROM: usize = 250_000;

/// A copy of the values a resolved slice selects, without first listing their
/// positions.
pub(crate) fn gather<T: Copy + Send + Sync>(src: &[T], s: &PySliceIndices) -> Vec<T> {
    let len = s.slicelength as usize;
    if len == 0 {
        return Vec::new();
    }
    let (start, step) = (s.start, s.step);
    if step == 1 {
        let block = &src[start as usize..start as usize + len];
        if len >= PARALLEL_FROM {
            return block.par_iter().with_min_len(16_384).copied().collect();
        }
        return block.to_vec();
    }
    let value = |k: usize| src[(start + k as isize * step) as usize];
    if len >= PARALLEL_FROM {
        (0..len).into_par_iter().with_min_len(16_384).map(value).collect()
    } else {
        (0..len).map(value).collect()
    }
}

/// `len` bits starting at bit `start`, moved a word at a time.
pub(crate) fn bit_range(words: &[u64], start: usize, len: usize) -> Vec<u64> {
    let (first, shift) = (start / 64, start % 64);
    let mut out: Vec<u64> = (0..len.div_ceil(64))
        .map(|i| {
            let low = words[first + i] >> shift;
            match words.get(first + i + 1) {
                Some(next) if shift > 0 => low | (next << (64 - shift)),
                _ => low,
            }
        })
        .collect();
    if len % 64 != 0 {
        if let Some(last) = out.last_mut() {
            *last &= (1u64 << (len % 64)) - 1;
        }
    }
    out
}
