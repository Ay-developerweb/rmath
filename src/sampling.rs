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
use crate::vector::{Vector, VectorBool};

pub(crate) fn invalid(message: String) -> PyErr {
    PyValueError::new_err(message)
}

/// `n` values from `draw`, in parallel and reproducible for a given `seed`.
pub(crate) fn fill<T, F>(n: usize, seed: u64, draw: F) -> PyResult<Vec<T>>
where
    T: Clone + Default + Send,
    F: Fn(&mut StdRng) -> T + Sync,
{
    fill_in_pieces(n, CHUNK, seed, draw)
}

/// `fill` with its own piece size, for draws costly enough that smaller pieces
/// share better between threads.
pub(crate) fn fill_in_pieces<T, F>(n: usize, piece: usize, seed: u64, draw: F) -> PyResult<Vec<T>>
where
    T: Clone + Default + Send,
    F: Fn(&mut StdRng) -> T + Sync,
{
    crate::alloc::check_fits::<T>(n)?;
    let mut out = vec![T::default(); n];
    out.par_chunks_mut(piece).enumerate().for_each(|(ci, chunk)| {
        let mut rng = StdRng::seed_from_u64(mix(seed.wrapping_add(ci as u64)));
        chunk.iter_mut().for_each(|v| *v = draw(&mut rng));
    });
    Ok(out)
}

/// Poisson counts for a mean of at least 10, by Hormann's transformed rejection
/// (PTRS, 1993). Several times faster there than `rand_distr`'s method.
pub(crate) struct Ptrs {
    mean: f64,
    a: f64,
    b: f64,
    inv_alpha: f64,
    v_r: f64,
}

impl Ptrs {
    pub(crate) fn new(mean: f64) -> Self {
        let b = 0.931 + 2.53 * mean.sqrt();
        Ptrs {
            mean,
            a: -0.059 + 0.02483 * b,
            b,
            inv_alpha: 1.1239 + 1.1328 / (b - 3.4),
            v_r: 0.9277 - 3.6224 / (b - 2.0),
        }
    }

    pub(crate) fn sample(&self, rng: &mut StdRng) -> i64 {
        loop {
            let u = rng.gen::<f64>() - 0.5;
            let v = rng.gen::<f64>();
            let us = 0.5 - u.abs();
            let k = ((2.0 * self.a / us + self.b) * u + self.mean + 0.43).floor();
            if us >= 0.07 && v <= self.v_r {
                return k as i64;
            }
            if !(k >= 0.0) || (us < 0.013 && v > us) {
                continue;
            }
            let scaled = v * self.inv_alpha / (self.a / (us * us) + self.b);
            if scaled.ln() <= log_poisson(k, self.mean) {
                return k as i64;
            }
        }
    }
}

/// `ln P(k)` for a Poisson distribution. Written so that large terms do not
/// cancel, which keeps it accurate for means up to 1e15.
fn log_poisson(k: f64, mean: f64) -> f64 {
    if k < 10.0 {
        let factorial: f64 = (2..=k as u32).map(f64::from).product();
        return k * mean.ln() - mean - factorial.ln();
    }
    let excess = k - mean;
    let correction = 1.0 / (12.0 * k) - 1.0 / (360.0 * k * k * k);
    -(k * (excess / mean).ln_1p() - excess) - 0.5 * (std::f64::consts::TAU * k).ln() - correction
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

/// A square matrix given as a 2-D `Array` or nested lists: its cells and size.
pub(crate) fn matrix(
    name: &str,
    parameter: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<(Vec<f64>, usize)> {
    let square = || invalid(format!("{name}: {parameter} must be a square matrix"));
    if let Ok(a) = value.extract::<PyRef<Array>>() {
        return match a.shape[..] {
            [rows, cols] if rows == cols => Ok((a.to_vec_f64(), rows)),
            _ => Err(square()),
        };
    }
    let rows: Vec<Vec<f64>> = value.extract()?;
    if rows.iter().any(|r| r.len() != rows.len()) {
        return Err(square());
    }
    let size = rows.len();
    Ok((rows.concat(), size))
}

/// Lower triangle `l` with `l * l^T = cov`. Unlike a plain Cholesky it accepts
/// a singular covariance, such as two perfectly correlated variables.
///
/// It factors the correlation matrix and scales back, so a variable with a small
/// variance is not lost next to one with a large variance.
fn factor(cov: &[f64], d: usize) -> PyResult<Vec<f64>> {
    let bad = || invalid("multivariate_normal: cov is not a covariance matrix".into());
    let mut spread = vec![0.0; d];
    for i in 0..d {
        let variance = cov[i * d + i];
        if !(variance >= 0.0 && variance.is_finite()) {
            return Err(bad());
        }
        spread[i] = variance.sqrt();
    }
    let mut r = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            let value = cov[i * d + j];
            if spread[i] == 0.0 || spread[j] == 0.0 {
                // A constant cannot vary together with anything.
                if value != 0.0 {
                    return Err(bad());
                }
                continue;
            }
            r[i * d + j] = value / spread[i] / spread[j];
            let mirrored = cov[j * d + i] / spread[i] / spread[j];
            if !(r[i * d + j].abs() <= 1.0 + 1e-8 && (r[i * d + j] - mirrored).abs() <= 1e-8) {
                return Err(bad());
            }
        }
    }
    let mut l = vec![0.0; d * d];
    for j in 0..d {
        let pivot = r[j * d + j] - (0..j).map(|k| l[j * d + k] * l[j * d + k]).sum::<f64>();
        if pivot < -1e-10 {
            return Err(bad());
        }
        let root = if pivot > 1e-10 { pivot.sqrt() } else { 0.0 };
        l[j * d + j] = root;
        for i in j + 1..d {
            let rest = r[i * d + j] - (0..j).map(|k| l[i * d + k] * l[j * d + k]).sum::<f64>();
            if root > 0.0 {
                l[i * d + j] = rest / root;
            } else if rest.abs() > 1e-5 {
                return Err(bad());
            }
        }
    }
    for i in 0..d {
        l[i * d..(i + 1) * d].iter_mut().for_each(|x| *x *= spread[i]);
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
    if d == 0 {
        return Err(invalid("multivariate_normal: mean must not be empty".into()));
    }
    let (cov, size) = matrix("multivariate_normal", "cov", cov)?;
    if size != d {
        return Err(invalid(format!(
            "multivariate_normal: cov must be {d} x {d} to match mean, got {size} x {size}"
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

/// Equal-length Vectors side by side as a `rows x columns` Array.
#[pyfunction]
pub fn _column_stack(columns: Vec<PyRef<'_, Vector>>) -> PyResult<Array> {
    let k = columns.len();
    let rows = columns.first().map_or(0, |c| c.with_slice(|s| s.len()));
    if columns.iter().any(|c| c.with_slice(|s| s.len()) != rows) {
        return Err(invalid("columns differ in length".into()));
    }
    let n = crate::alloc::checked_len(&[rows, k])?;
    crate::alloc::check_fits::<f64>(n)?;
    let mut out = vec![0.0; n];
    for (c, column) in columns.iter().enumerate() {
        column.with_slice(|s| {
            out.par_chunks_mut(k)
                .zip(s.par_iter())
                .for_each(|(row, &x)| row[c] = x)
        });
    }
    Ok(Array::from_flat(out, vec![rows, k]))
}

/// True wherever `values` is not zero.
#[pyfunction]
pub fn _nonzero(values: &Vector) -> VectorBool {
    values.with_slice(|s| VectorBool::from_bools(&s.iter().map(|&x| x != 0.0).collect::<Vec<_>>()))
}

/// Raises `MemoryError` if `n` numbers cannot be held.
#[pyfunction]
pub fn _check_fits(n: usize) -> PyResult<()> {
    crate::alloc::check_fits::<f64>(n)
}
