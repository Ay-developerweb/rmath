// src/rng.rs
// Deterministic, parallel-safe random engine shared by Vector / Array / Tensor.
//
// Design (audit Area 1):
//   * Unseeded draws use thread_rng (legacy fast path, non-reproducible).
//   * Seeded draws are split into fixed CHUNK-element pieces; piece i is
//     seeded with splitmix64(base + i) and filled serially by one worker.
//     Results are reproducible for a given (seed, n) REGARDLESS of thread
//     count, and generation stays parallel (fixes the old serial-seeded
//     ~10-20x slowdown).
//   * `manual_seed(s)` makes every subsequent *unseeded* draw deterministic
//     (torch.manual_seed / np.random.seed pattern).
//   * `Generator` keeps a base seed plus an element offset, so stateful
//     streams (numpy default_rng style) get parallel speed too: a draw of n
//     elements at offset o reads chunk-window [o, o+n).

use pyo3::prelude::*;
use rand::rngs::StdRng;
use rand::{Rng, RngCore, SeedableRng};
use rand_distr::{Distribution, StandardNormal};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::array::Array;
use crate::vector::VectorInt;

/// Elements per independently-seeded chunk.
pub const CHUNK: usize = 65_536;
const PAR_MIN: usize = 8_192;

static GLOBAL_SEED: AtomicU64 = AtomicU64::new(0);
static GLOBAL_SEED_SET: AtomicBool = AtomicBool::new(false);

/// Set the crate-wide default seed. After this, all unseeded generation
/// becomes deterministic AND parallel.
pub fn set_global_seed(seed: u64) {
    GLOBAL_SEED.store(seed, Ordering::Relaxed);
    GLOBAL_SEED_SET.store(true, Ordering::Relaxed);
}

/// Current global seed, if one was set.
pub fn global_seed() -> Option<u64> {
    if GLOBAL_SEED_SET.load(Ordering::Relaxed) {
        Some(GLOBAL_SEED.load(Ordering::Relaxed))
    } else {
        None
    }
}

/// Fresh unpredictable base (for unseeded Generator objects).
pub fn random_base() -> u64 {
    mix(rand::thread_rng().next_u64())
}

/// splitmix64 finalizer — decorrelates neighbouring seeds.
#[inline]
pub fn mix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// What to sample. Covers the existing public generators.
#[derive(Clone, Copy)]
pub enum Dist {
    Uniform01,
    Normal01,
    UniformRange(f64, f64),
    NormalLocScale(f64, f64),
}

#[inline]
fn draw_one<R: Rng + ?Sized>(rng: &mut R, dist: &Dist) -> f64 {
    match dist {
        Dist::Uniform01 => rng.gen(),
        Dist::Normal01 => rng.sample(StandardNormal),
        Dist::UniformRange(lo, hi) => lo + rng.gen::<f64>() * (hi - lo),
        Dist::NormalLocScale(loc, scale) => loc + rng.sample::<f64, _>(StandardNormal) * scale,
    }
}

/// Fill `n` f64s. `seed = None` → thread_rng fast path; `Some(base)` →
/// deterministic chunked stream starting at offset 0.
pub fn fill_f64(n: usize, dist: &Dist, seed: Option<u64>) -> Vec<f64> {
    match seed {
        None => {
            if n >= PAR_MIN {
                (0..n)
                    .into_par_iter()
                    .map_init(rand::thread_rng, |rng, _| draw_one(rng, dist))
                    .collect()
            } else {
                let mut rng = rand::thread_rng();
                (0..n).map(|_| draw_one(&mut rng, dist)).collect()
            }
        }
        Some(base) => fill_f64_window(base, 0, n, dist),
    }
}

/// Windowed draw: n elements of the deterministic stream `base` starting at
/// element offset `start`. Chunk-aligned pieces are generated in parallel;
/// partial edge chunks are drawn sequentially and subsliced, so a big draw's
/// prefix exactly equals a small draw from the same base.
pub fn fill_f64_window(base: u64, start: usize, n: usize, dist: &Dist) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let end = start + n;
    let first = start / CHUNK;
    let last = (end - 1) / CHUNK;

    let pieces: Vec<(usize, Vec<f64>)> = (first..=last)
        .into_par_iter()
        .map(|ci| {
            let mut rng = StdRng::seed_from_u64(mix(base.wrapping_add(ci as u64)));
            let cstart = ci * CHUNK;
            let skip = start.saturating_sub(cstart);
            let take = end.min(cstart + CHUNK) - (cstart + skip);
            let vals: Vec<f64> = (0..skip + take).map(|_| draw_one(&mut rng, dist)).collect();
            (ci, vals[skip..].to_vec())
        })
        .collect();

    let mut out = vec![0.0f64; n];
    for (ci, vals) in pieces {
        let cstart = ci * CHUNK;
        let dest = cstart.max(start) - start;
        out[dest..dest + vals.len()].copy_from_slice(&vals);
    }
    out
}

/// Uniform integers in [low, high), chunked + parallel + deterministic.
pub fn integers_i64(n: usize, low: i64, high: i64, seed: u64) -> PyResult<Vec<i64>> {
    if high <= low {
        return Err(pyo3::exceptions::PyValueError::new_err("integers: require high > low"));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let span = (high - low) as u64;
    let mut out = vec![0i64; n];
    out.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, chunk)| {
        let mut rng = StdRng::seed_from_u64(mix(seed.wrapping_add(ci as u64)));
        for v in chunk.iter_mut() {
            // Lemire's widening-multiply method (bias negligible for u64 span).
            let r = ((rng.next_u64() as u128 * span as u128) >> 64) as u64;
            *v = low + r as i64;
        }
    });
    Ok(out)
}

/// Fisher-Yates permutation of 0..n, seeded from the stream base.
pub fn permutation_indices(n: usize, seed: u64) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n).collect();
    let mut rng = StdRng::seed_from_u64(mix(seed));
    for i in (1..n).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        idx.swap(i, j);
    }
    idx
}

/// Choice indices from 0..n (numpy semantics: replace=True default).
pub fn choice_indices(n: usize, size: usize, replace: bool, seed: u64) -> PyResult<Vec<usize>> {
    if n == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("choice: cannot sample from an empty range"));
    }
    if replace {
        let v = integers_i64(size, 0, n as i64, seed)?;
        Ok(v.into_iter().map(|x| x as usize).collect())
    } else {
        if size > n {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "choice: cannot take {} samples from {} without replacement", size, n)));
        }
        Ok(permutation_indices(n, seed)[..size].to_vec())
    }
}

fn indices_to_vectorint(idxs: Vec<usize>) -> VectorInt {
    VectorInt::new(idxs.into_iter().map(|x| x as i64).collect())
}

/// Stateful generator (numpy `default_rng` / torch `Generator` style).
#[pyclass(module = "rmath.array", name = "Generator")]
pub struct Generator {
    base: u64,
    offset: AtomicU64,
}

impl Generator {
    fn draw(&self, n: usize, dist: Dist) -> Vec<f64> {
        let start = self.offset.fetch_add(n as u64, Ordering::Relaxed) as usize;
        fill_f64_window(self.base, start, n, &dist)
    }
}

#[pymethods]
impl Generator {
    /// Generator(seed=None). No seed → fresh unpredictable stream.
    #[new]
    #[pyo3(signature = (seed = None))]
    pub fn new(seed: Option<u64>) -> Self {
        Generator {
            base: seed.unwrap_or_else(random_base),
            offset: AtomicU64::new(0),
        }
    }

    /// Elements consumed so far (stream position).
    #[getter]
    pub fn position(&self) -> usize {
        self.offset.load(Ordering::Relaxed) as usize
    }

    /// Uniform [0, 1) samples (varargs shape, same as module `rand`).
    #[pyo3(signature = (*shape))]
    pub fn rand(&self, shape: Vec<usize>) -> Array {
        let n = shape.iter().product();
        Array::from_flat(self.draw(n, Dist::Uniform01), shape)
    }

    /// Standard-normal samples.
    #[pyo3(signature = (*shape))]
    pub fn randn(&self, shape: Vec<usize>) -> Array {
        let n = shape.iter().product();
        Array::from_flat(self.draw(n, Dist::Normal01), shape)
    }

    /// Uniform [low, high) samples.
    #[pyo3(signature = (low, high, *shape))]
    pub fn uniform(&self, low: f64, high: f64, shape: Vec<usize>) -> Array {
        let n = shape.iter().product();
        Array::from_flat(self.draw(n, Dist::UniformRange(low, high)), shape)
    }

    /// Normal(loc, scale) samples.
    #[pyo3(signature = (loc, scale, *shape))]
    pub fn normal(&self, loc: f64, scale: f64, shape: Vec<usize>) -> Array {
        let n = shape.iter().product();
        Array::from_flat(self.draw(n, Dist::NormalLocScale(loc, scale)), shape)
    }

    /// Uniform integers in [low, high) — 1-D VectorInt (Array has no int storage).
    #[pyo3(signature = (low, high, n))]
    pub fn integers(&self, low: i64, high: i64, n: usize) -> PyResult<VectorInt> {
        let start = self.offset.fetch_add(n as u64, Ordering::Relaxed) as usize;
        let seed = mix(self.base.wrapping_add(start as u64));
        Ok(VectorInt::new(integers_i64(n, low, high, seed)?))
    }

    /// Torch-style alias of `integers`.
    #[pyo3(signature = (low, high, n))]
    pub fn randint(&self, low: i64, high: i64, n: usize) -> PyResult<VectorInt> {
        self.integers(low, high, n)
    }

    /// Random permutation of 0..n as an index VectorInt.
    #[pyo3(signature = (n,))]
    pub fn permutation(&self, n: usize) -> VectorInt {
        let start = self.offset.fetch_add(n as u64, Ordering::Relaxed) as usize;
        let seed = mix(self.base.wrapping_add(start as u64));
        indices_to_vectorint(permutation_indices(n, seed))
    }

    /// Choice indices from 0..n (numpy semantics: replace=True default).
    #[pyo3(signature = (n, size = None, replace = true))]
    pub fn choice(&self, n: usize, size: Option<usize>, replace: bool) -> PyResult<VectorInt> {
        let size = size.unwrap_or(1);
        let start = self.offset.fetch_add(size as u64, Ordering::Relaxed) as usize;
        let seed = mix(self.base.wrapping_add(start as u64));
        Ok(indices_to_vectorint(choice_indices(n, size, replace, seed)?))
    }
}

// ── Module-level functions (registered in rmath.array and rmath.vector) ──

/// torch.manual_seed / np.random.seed pattern: fixes the seed for all
/// subsequent unseeded generation (parallel + reproducible).
#[pyfunction]
#[pyo3(signature = (seed,))]
pub fn manual_seed(seed: u64) {
    set_global_seed(seed);
}

/// numpy-style alias of `manual_seed`.
#[pyfunction(name = "seed")]
#[pyo3(signature = (seed,))]
pub fn seed_alias(seed: u64) {
    set_global_seed(seed);
}

/// Uniform integers in [low, high) → VectorInt.
#[pyfunction]
#[pyo3(signature = (low, high, n, seed = None))]
pub fn integers(low: i64, high: i64, n: usize, seed: Option<u64>) -> PyResult<VectorInt> {
    let base = seed.or_else(global_seed).unwrap_or_else(random_base);
    Ok(VectorInt::new(integers_i64(n, low, high, base)?))
}

/// torch-style alias of `integers`.
#[pyfunction(name = "randint")]
#[pyo3(signature = (low, high, n, seed = None))]
pub fn randint(low: i64, high: i64, n: usize, seed: Option<u64>) -> PyResult<VectorInt> {
    integers(low, high, n, seed)
}

/// Random permutation of 0..n as an index VectorInt.
#[pyfunction]
#[pyo3(signature = (n, seed = None))]
pub fn permutation(n: usize, seed: Option<u64>) -> VectorInt {
    let base = seed.or_else(global_seed).unwrap_or_else(random_base);
    indices_to_vectorint(permutation_indices(n, base))
}

/// Choice indices from 0..n (numpy semantics: replace=True default).
#[pyfunction]
#[pyo3(signature = (n, size = None, replace = true, seed = None))]
pub fn choice(n: usize, size: Option<usize>, replace: bool, seed: Option<u64>) -> PyResult<VectorInt> {
    let size = size.unwrap_or(1);
    let base = seed.or_else(global_seed).unwrap_or_else(random_base);
    Ok(indices_to_vectorint(choice_indices(n, size, replace, base)?))
}
