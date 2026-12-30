// src/sampling.rs
// Samplers behind the `Generator` methods for synthetic data. Every draw is cut
// into CHUNK-element pieces with their own seeds, so a seed gives the same
// values whatever the number of threads.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, StandardNormal};
use rayon::prelude::*;

use crate::array::Array;
use crate::rng::{mix, CHUNK};
use crate::vector::Vector;

pub(crate) fn invalid(message: String) -> PyErr {
    PyValueError::new_err(message)
}

/// `n` values from `draw`, in parallel and reproducible for a given `seed`.
pub(crate) fn fill<T, F>(n: usize, seed: u64, draw: F) -> PyResult<Vec<T>>
where
    T: Clone + Default + Send,
    F: Fn(&mut StdRng) -> T + Sync,
{
    crate::alloc::check_fits::<T>(n)?;
    let mut out = vec![T::default(); n];
    out.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, chunk)| {
        let mut rng = StdRng::seed_from_u64(mix(seed.wrapping_add(ci as u64)));
        chunk.iter_mut().for_each(|v| *v = draw(&mut rng));
    });
    Ok(out)
}

/// Running totals of `weights`, for picking an index in proportion to weight.
pub(crate) fn cumulative(weights: &[f64]) -> PyResult<Vec<f64>> {
    let mut total = 0.0;
    let out: Vec<f64> = weights
        .iter()
        .map(|&w| {
            total += w;
            total
        })
        .collect();
    if weights.iter().any(|w| !(*w >= 0.0)) || !(total > 0.0 && total.is_finite()) {
        return Err(invalid(
            "categorical: weights must be non-negative with a positive, finite sum".into(),
        ));
    }
    Ok(out)
}

/// Index picked by `u` in [0, 1). Zero-weight entries are never picked.
pub(crate) fn pick(totals: &[f64], u: f64) -> i64 {
    let target = u * totals[totals.len() - 1];
    totals.partition_point(|&t| t <= target).min(totals.len() - 1) as i64
}

/// A sequence of numbers: a `Vector`, a list or a tuple.
pub(crate) fn numbers(value: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(v) = value.extract::<PyRef<Vector>>() {
        return Ok(v.with_slice(|s| s.to_vec()));
    }
    value.extract()
}

/// Lower triangle `l` with `l * l^T = cov`. Unlike a plain Cholesky it accepts
/// a singular covariance, such as two perfectly correlated variables.
fn factor(cov: &[f64], d: usize) -> PyResult<Vec<f64>> {
    let largest = cov.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let tolerance = largest * 1e-10;
    let bad = || invalid("multivariate_normal: cov is not a covariance matrix".into());
    for i in 0..d {
        for j in 0..d {
            if !cov[i * d + j].is_finite() || (cov[i * d + j] - cov[j * d + i]).abs() > tolerance {
                return Err(bad());
            }
        }
    }
    let mut l = vec![0.0; d * d];
    for j in 0..d {
        let pivot = cov[j * d + j] - (0..j).map(|k| l[j * d + k] * l[j * d + k]).sum::<f64>();
        if pivot < -tolerance {
            return Err(bad());
        }
        let root = if pivot > tolerance { pivot.sqrt() } else { 0.0 };
        l[j * d + j] = root;
        for i in j + 1..d {
            let rest = cov[i * d + j] - (0..j).map(|k| l[i * d + k] * l[j * d + k]).sum::<f64>();
            if root > 0.0 {
                l[i * d + j] = rest / root;
            } else if rest.abs() > largest * 1e-7 {
                return Err(bad());
            }
        }
    }
    Ok(l)
}

/// `n` rows from a multivariate normal, as an `n x d` Array.
pub(crate) fn multivariate_normal(
    mean: &[f64],
    cov: &Bound<'_, PyAny>,
    n: usize,
    seed: u64,
) -> PyResult<Array> {
    let d = mean.len();
    let (cov, shape): (Vec<f64>, Vec<usize>) = match cov.extract::<PyRef<Array>>() {
        Ok(a) => (a.to_vec_f64(), a.shape.clone()),
        Err(_) => {
            let rows: Vec<Vec<f64>> = cov.extract()?;
            let shape = vec![rows.len(), rows.first().map_or(0, Vec::len)];
            if rows.iter().any(|r| r.len() != shape[1]) {
                return Err(invalid("multivariate_normal: cov rows differ in length".into()));
            }
            (rows.concat(), shape)
        }
    };
    if d == 0 || shape != [d, d] {
        return Err(invalid(format!(
            "multivariate_normal: cov must be {d} x {d} to match mean, got shape {shape:?}"
        )));
    }
    if mean.iter().any(|m| !m.is_finite()) {
        return Err(invalid("multivariate_normal: mean must be finite".into()));
    }
    let l = factor(&cov, d)?;
    crate::alloc::checked_len(&[n, d])?;
    let mut out: Vec<f64> = fill(n * d, seed, |rng| rng.sample(StandardNormal))?;
    out.par_chunks_mut(d).for_each(|row| {
        // Backwards, so each entry only reads normals that are still unchanged.
        for i in (0..d).rev() {
            row[i] = mean[i] + (0..=i).map(|k| l[i * d + k] * row[k]).sum::<f64>();
        }
    });
    Ok(Array::from_flat(out, vec![n, d]))
}

/// `Array` of `shape` sampled from `dist`.
pub(crate) fn array_from<D>(dist: D, shape: Vec<usize>, seed: u64) -> PyResult<Array>
where
    D: Distribution<f64> + Sync,
{
    let n = crate::alloc::checked_len(&shape)?;
    Ok(Array::from_flat(fill(n, seed, |rng| dist.sample(rng))?, shape))
}
