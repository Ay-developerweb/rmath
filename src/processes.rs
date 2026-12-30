// src/processes.rs
// Values that evolve over time, behind the `Generator` methods. Each path has
// its own seed, so paths run in parallel and are reproducible.

use pyo3::prelude::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Exp, StandardNormal};
use rayon::prelude::*;

use crate::array::Array;
use crate::rng::mix;
use crate::sampling::{cumulative, invalid, matrix, pick};
use crate::vector::{Vector, VectorInt};

pub(crate) fn finite(name: &str, values: &[(&str, f64)]) -> PyResult<()> {
    match values.iter().find(|(_, v)| !v.is_finite()) {
        Some((parameter, v)) => Err(invalid(format!("{name}: {parameter} must be finite, got {v}"))),
        None => Ok(()),
    }
}

/// A `paths x (steps + 1)` Array. Every row begins at `start` and each later
/// value is `step(previous, standard_normal)`.
pub(crate) fn paths<F>(start: f64, steps: usize, count: usize, seed: u64, step: F) -> PyResult<Array>
where
    F: Fn(f64, f64) -> f64 + Sync,
{
    let width = steps.checked_add(1).ok_or_else(|| invalid("steps is too large".into()))?;
    let n = crate::alloc::checked_len(&[count, width])?;
    crate::alloc::check_fits::<f64>(n)?;
    let mut out = vec![0.0; n];
    out.par_chunks_mut(width).enumerate().for_each(|(path, row)| {
        let mut rng = StdRng::seed_from_u64(mix(seed.wrapping_add(path as u64)));
        let mut value = start;
        row[0] = value;
        for slot in &mut row[1..] {
            value = step(value, rng.sample(StandardNormal));
            *slot = value;
        }
    });
    Ok(Array::from_flat(out, vec![count, width]))
}

/// States visited by a Markov chain, starting with `start`.
pub(crate) fn markov_chain(
    transition: &Bound<'_, PyAny>,
    steps: usize,
    start: usize,
    seed: u64,
) -> PyResult<VectorInt> {
    let (cells, k) = matrix("markov_chain", "transition", transition)?;
    let mut rows = Vec::with_capacity(k);
    for row in cells.chunks(k.max(1)) {
        let totals = cumulative(row)?;
        if (totals[k - 1] - 1.0).abs() > 1e-6 {
            return Err(invalid("markov_chain: each row of transition must sum to 1".into()));
        }
        rows.push(totals);
    }
    if start >= k {
        return Err(invalid(format!("markov_chain: start must be below {k}, got {start}")));
    }
    let n = steps.checked_add(1).ok_or_else(|| invalid("steps is too large".into()))?;
    crate::alloc::check_fits::<i64>(n)?;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut state = start;
    let mut out = Vec::with_capacity(n);
    out.push(state as i64);
    for _ in 0..steps {
        state = pick(&rows[state], rng.gen()) as usize;
        out.push(state as i64);
    }
    Ok(VectorInt::new(out))
}

/// Arrival times in `[0, until]` of events that happen `rate` times per unit.
pub(crate) fn event_times(rate: f64, until: f64, seed: u64) -> PyResult<Vector> {
    finite("event_times", &[("rate", rate), ("until", until)])?;
    if !(rate > 0.0 && until >= 0.0) {
        return Err(invalid("event_times: require rate > 0 and until >= 0".into()));
    }
    let expected = rate * until;
    crate::alloc::check_vector_len(expected.min(usize::MAX as f64) as usize)?;
    let wait = Exp::new(rate).map_err(|e| invalid(format!("event_times: {e}")))?;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut time = wait.sample(&mut rng);
    let mut out = Vec::with_capacity(expected as usize);
    while time <= until {
        out.push(time);
        time += wait.sample(&mut rng);
    }
    Ok(Vector::new(out))
}
