// src/rng.rs
// Deterministic, parallel-safe random engine shared by Vector / Array / Tensor.
//
// Design (audit Area 1):
//   * Unseeded draws use thread_rng (legacy fast path, non-reproducible).
//   * Seeded draws are split into fixed CHUNK-element pieces; piece i is
//     seeded with chunk_seed(base, i) and filled serially by one worker.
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
use rand_distr::{Beta, Binomial, Distribution, Exp, Gamma, LogNormal, Poisson, StandardNormal};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::array::Array;
use crate::processes::finite;
use crate::sampling::{fill_in_pieces, Ptrs, array_from, cumulative, fill, invalid, numbers, pick};
use crate::vector::{Vector, VectorBool};
use crate::vector::VectorInt;

/// Elements per independently-seeded chunk.
pub const CHUNK: usize = 65_536;
const PAR_MIN: usize = 8_192;

static GLOBAL_SEED: AtomicU64 = AtomicU64::new(0);
static GLOBAL_SEED_SET: AtomicBool = AtomicBool::new(false);
/// Unseeded draws made since the last `manual_seed`.
static GLOBAL_DRAWS: AtomicU64 = AtomicU64::new(0);

/// Set the crate-wide default seed. After this, all unseeded generation
/// becomes deterministic AND parallel.
pub fn set_global_seed(seed: u64) {
    GLOBAL_SEED.store(seed, Ordering::Relaxed);
    GLOBAL_DRAWS.store(0, Ordering::Relaxed);
    GLOBAL_SEED_SET.store(true, Ordering::Relaxed);
}

/// Seed for the next unseeded draw, if a global seed was set.
///
/// Each call advances the stream, so successive draws differ and the whole
/// sequence repeats after the next `manual_seed`. The first draw uses the seed
/// itself, so it matches passing `seed=` explicitly.
pub fn next_global_seed() -> Option<u64> {
    if !GLOBAL_SEED_SET.load(Ordering::Relaxed) {
        return None;
    }
    let seed = GLOBAL_SEED.load(Ordering::Relaxed);
    Some(match GLOBAL_DRAWS.fetch_add(1, Ordering::Relaxed) {
        0 => seed,
        k => mix(mix(seed ^ 0x6A09_E667_F3BC_C908).wrapping_add(k)),
    })
}

/// Seed of piece `ci` of the stream `base`.
///
/// `mix(base + ci)` would make stream `base + 1` a shifted copy of stream
/// `base`, so later pieces are derived from the mixed base instead.
#[inline]
fn chunk_seed(base: u64, ci: u64) -> u64 {
    if ci == 0 {
        mix(base)
    } else {
        mix(mix(base).wrapping_add(ci))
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
/// element offset `start`.
///
/// The stream is cut into fixed [`CHUNK`]-element pieces; piece `ci` is seeded
/// with `chunk_seed(base, ci)` and filled serially by one worker.  That makes the
/// output reproducible for a given (seed, start, n) regardless of thread count
/// while still generating in parallel.
///
/// Interior chunks — the ones entirely inside the requested window — are
/// generated *directly into their slice of the output*: no per-chunk scratch
/// buffer, no second copy.  Only the (at most two) edge chunks, which are
/// partly outside the window, go through [`draw_window_into`], because the
/// elements before `start` still have to be *drawn* (to keep the stream
/// positional) even though they are not returned.
///
/// Reproducibility invariant: a draw of n elements at offset 0 is the exact
/// prefix of a draw of m > n elements at offset 0 from the same base.
pub fn fill_f64_window(base: u64, start: usize, n: usize, dist: &Dist) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0f64; n];
    let end = start + n;
    let first = start / CHUNK;
    let last = (end - 1) / CHUNK;

    if first == last {
        // Single chunk: everything is an edge, do it inline.  This is also the
        // common small-draw case, so it never touches the thread pool.
        draw_window_into(base, first, start, end, dist, &mut out);
        return out;
    }

    // Chunks (first+1)..last lie wholly inside [start, end): each one's output
    // slice is disjoint, so `par_chunks_mut` parallelises them safely.
    let inner_from = (first + 1) * CHUNK;
    let inner_to = last * CHUNK;
    if inner_from < inner_to {
        out[inner_from - start..inner_to - start]
            .par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(k, dest)| {
                let ci = first + 1 + k;
                let mut rng = StdRng::seed_from_u64(chunk_seed(base, ci as u64));
                for v in dest.iter_mut() {
                    *v = draw_one(&mut rng, dist);
                }
            });
    }

    // Edge chunks (serial, at most two, disjoint from the interior above).
    draw_window_into(base, first, start, end, dist, &mut out);
    draw_window_into(base, last, start, end, dist, &mut out);
    out
}

/// Draw the `[max(cstart, start), min(cend, end))` overlap of chunk `ci` into
/// `out`.  Elements of the chunk that fall before `start` are drawn and
/// discarded — the stream is positional, so they must still be consumed for a
/// windowed draw to line up with a full draw.
fn draw_window_into(
    base: u64,
    ci: usize,
    start: usize,
    end: usize,
    dist: &Dist,
    out: &mut [f64],
) {
    let cstart = ci * CHUNK;
    let from = start.max(cstart);
    let to = end.min(cstart + CHUNK);
    if from >= to {
        return;
    }
    let mut rng = StdRng::seed_from_u64(chunk_seed(base, ci as u64));
    for _ in 0..from - cstart {
        let _ = draw_one(&mut rng, dist);
    }
    for v in out[from - start..to - start].iter_mut() {
        *v = draw_one(&mut rng, dist);
    }
}

/// `uniform` needs a finite range that is not reversed.
pub(crate) fn check_uniform(low: f64, high: f64) -> PyResult<()> {
    if !(low <= high && (high - low).is_finite()) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "uniform: require finite bounds with low <= high, got low={low}, high={high}"
        )));
    }
    Ok(())
}

fn positive(name: &str, parameter: &str, value: f64) -> PyResult<()> {
    if !(value > 0.0 && value.is_finite()) {
        return Err(invalid(format!("{name}: {parameter} must be positive and finite, got {value}")));
    }
    Ok(())
}

/// `normal` needs a finite mean and a finite, non-negative spread.
pub(crate) fn check_normal(loc: f64, scale: f64) -> PyResult<()> {
    if !(loc.is_finite() && scale.is_finite() && scale >= 0.0) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "normal: require a finite loc and scale >= 0, got loc={loc}, scale={scale}"
        )));
    }
    Ok(())
}

/// Uniform integers in [low, high), chunked + parallel + deterministic.
pub fn integers_i64(n: usize, low: i64, high: i64, seed: u64) -> PyResult<Vec<i64>> {
    if high <= low {
        return Err(pyo3::exceptions::PyValueError::new_err("integers: require high > low"));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    // Wrapping: the width of the full i64 range does not fit in an i64.
    let span = high.wrapping_sub(low) as u64;
    crate::alloc::check_fits::<i64>(n)?;
    let mut out = vec![0i64; n];
    out.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, chunk)| {
        let mut rng = StdRng::seed_from_u64(chunk_seed(seed, ci as u64));
        for v in chunk.iter_mut() {
            // Lemire's widening-multiply method (bias negligible for u64 span).
            let r = ((rng.next_u64() as u128 * span as u128) >> 64) as u64;
            *v = low.wrapping_add(r as i64);
        }
    });
    Ok(out)
}

/// Fisher-Yates permutation of 0..n, seeded from the stream base.
///
/// The swap chain in Fisher-Yates is inherently sequential — swap i depends on
/// swap i-1 — but the *random index* generation is not, and generation is what
/// costs the time.  So all n random indices are drawn in parallel up front
/// (same chunked-scheme as [`integers_i64`], so it scales with cores), then the
/// cheap serial swap pass runs over them.
///
/// Uniformity is untouched: this is exactly the standard Fisher-Yates
/// distribution, only the order of work changed.
pub fn permutation_indices(n: usize, seed: u64) -> Vec<usize> {
    if n <= 1 {
        return (0..n).collect();
    }

    // i-th draw picks j in [0, i+1) (iterating i from 1..n), i.e. n-1 draws.
    let draws = n - 1;
    let ranges: Vec<(usize, usize)> = (0..draws)
        .step_by(CHUNK)
        .map(|s| (s, (s + CHUNK).min(draws)))
        .collect();

    let picks: Vec<u64> = ranges
        .par_iter()
        .flat_map_iter(|&(s, e)| {
            let mut rng = StdRng::seed_from_u64(chunk_seed(seed, (s / CHUNK) as u64));
            (s..e).map(move |_| rng.next_u64())
        })
        .collect();

    let mut idx: Vec<usize> = (0..n).collect();
    // i is 1-based here: idx is shuffled by drawing j in [0, i].
    for (k, &p) in picks.iter().enumerate() {
        let i = k + 1;
        let j = (p % (i as u64 + 1)) as usize;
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
        crate::alloc::check_fits::<[u64; 4]>(size)?; // draws, output and swap map
        Ok(sample_without_replacement(n, size, seed))
    }
}

/// Sample `size` distinct indices from `0..n` in O(size) — a *partial*
/// Fisher-Yates that stops after `size` steps.
///
/// Sampling without replacement is not the same as permuting and slicing: a
/// full permutation costs O(n) even when only a handful of items are wanted,
/// which for a large `n` and small `size` is the entire cost of the call for no
/// benefit.  Here the swap partners for untouched slots are held in a sparse
/// map (`slot -> value`, absent = identity), so memory and time track `size`,
/// not `n`.
///
/// Uniformity matches "take the first `size` entries of a random permutation",
/// which is what the old full-permutation version produced.
fn sample_without_replacement(n: usize, size: usize, seed: u64) -> Vec<usize> {
    if size == 0 {
        return Vec::new();
    }
    let ranges: Vec<(usize, usize)> = (0..size)
        .step_by(CHUNK)
        .map(|s| (s, (s + CHUNK).min(size)))
        .collect();

    // Draw every random index up front so the swap loop stays a tight serial
    // pass and the draws still parallelise across cores.
    let draws: Vec<u64> = ranges
        .par_iter()
        .flat_map_iter(|&(s, e)| {
            let mut rng = StdRng::seed_from_u64(chunk_seed(seed, (s / CHUNK) as u64));
            (s..e).map(move |_| rng.next_u64())
        })
        .collect();

    // Taking a large share of `n`: shuffle a real array, which is several times
    // faster than the map below and picks exactly the same values.
    if size >= n / 8 {
        let mut slots: Vec<usize> = (0..n).collect();
        for (i, &d) in draws.iter().enumerate() {
            let span = (n - i) as u64;
            let j = i + ((d as u128 * span as u128) >> 64) as usize;
            slots.swap(i, j);
        }
        slots.truncate(size);
        slots.shrink_to_fit();
        return slots;
    }

    let mut map: HashMap<usize, usize> = HashMap::with_capacity(size * 2);
    let mut out = Vec::with_capacity(size);

    for (i, &d) in draws.iter().enumerate() {
        // Partner j ranges over [i, n): shrinking tail, exactly as FY does it.
        let span = (n - i) as u64;
        let j = i + ((d as u128 * span as u128) >> 64) as usize;
        let vi = *map.get(&i).unwrap_or(&i);
        let vj = *map.get(&j).unwrap_or(&j);
        map.insert(j, vi);
        map.insert(i, vj);
        out.push(vj);
    }
    out
}

fn indices_to_vectorint(idxs: Vec<usize>) -> VectorInt {
    VectorInt::new(idxs.into_iter().map(|x| x as i64).collect())
}

/// Stateful generator (numpy `default_rng` / torch `Generator` style).
#[pyclass(module = "rmath.array", name = "Generator")]
pub struct Generator {
    base: u64,
    offset: AtomicU64,
    spawned: AtomicU64,
}

impl Generator {
    fn draw(&self, n: usize, dist: Dist) -> Vec<f64> {
        let start = self.offset.fetch_add(n as u64, Ordering::Relaxed) as usize;
        fill_f64_window(self.base, start, n, &dist)
    }

    /// Seed for one call, advancing the stream by `n`. Kept apart from the
    /// seeds of the `rand` chunks, so no two draws share a stream.
    fn call_seed(&self, n: usize) -> u64 {
        let start = self.offset.fetch_add(n as u64, Ordering::Relaxed);
        mix(mix(self.base ^ 0x3C6E_F372_FE94_F82B).wrapping_add(start))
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
            spawned: AtomicU64::new(0),
        }
    }

    /// `n` new generators with their own streams, for parallel work.
    ///
    /// The same seed gives the same children, and each call gives new ones.
    pub fn spawn(&self, n: usize) -> PyResult<Vec<Generator>> {
        if n > 1 << 20 {
            return Err(pyo3::exceptions::PyValueError::new_err("spawn: n is too large"));
        }
        let first = self.spawned.fetch_add(n as u64, Ordering::Relaxed);
        let root = mix(self.base ^ 0xBB67_AE85_84CA_A73B);
        Ok((0..n as u64)
            .map(|i| Generator::new(Some(mix(root.wrapping_add(first + i)))))
            .collect())
    }

    /// Pickling and copying keep the stream position.
    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> (Bound<'py, pyo3::types::PyType>, (u64,), (u64, u64)) {
        let this = slf.borrow();
        let state = (
            this.offset.load(Ordering::Relaxed),
            this.spawned.load(Ordering::Relaxed),
        );
        (slf.get_type(), (this.base,), state)
    }

    fn __setstate__(&self, state: (u64, u64)) {
        self.offset.store(state.0, Ordering::Relaxed);
        self.spawned.store(state.1, Ordering::Relaxed);
    }

    /// Elements consumed so far (stream position).
    #[getter]
    pub fn position(&self) -> usize {
        self.offset.load(Ordering::Relaxed) as usize
    }

    /// Uniform [0, 1) samples (varargs shape, same as module `rand`).
    #[pyo3(signature = (*shape))]
    pub fn rand(&self, shape: Vec<usize>) -> PyResult<Array> {
        let n = crate::alloc::checked_len(&shape)?;
        Ok(Array::from_flat(self.draw(n, Dist::Uniform01), shape))
    }

    /// Standard-normal samples.
    #[pyo3(signature = (*shape))]
    pub fn randn(&self, shape: Vec<usize>) -> PyResult<Array> {
        let n = crate::alloc::checked_len(&shape)?;
        Ok(Array::from_flat(self.draw(n, Dist::Normal01), shape))
    }

    /// Uniform [low, high) samples.
    #[pyo3(signature = (low, high, *shape))]
    pub fn uniform(&self, low: f64, high: f64, shape: Vec<usize>) -> PyResult<Array> {
        check_uniform(low, high)?;
        let n = crate::alloc::checked_len(&shape)?;
        Ok(Array::from_flat(self.draw(n, Dist::UniformRange(low, high)), shape))
    }

    /// Normal(loc, scale) samples.
    #[pyo3(signature = (loc, scale, *shape))]
    pub fn normal(&self, loc: f64, scale: f64, shape: Vec<usize>) -> PyResult<Array> {
        check_normal(loc, scale)?;
        let n = crate::alloc::checked_len(&shape)?;
        Ok(Array::from_flat(self.draw(n, Dist::NormalLocScale(loc, scale)), shape))
    }

    /// Uniform integers in [low, high) — 1-D VectorInt (Array has no int storage).
    #[pyo3(signature = (low, high, n))]
    pub fn integers(&self, low: i64, high: i64, n: usize) -> PyResult<VectorInt> {
        Ok(VectorInt::new(integers_i64(n, low, high, self.call_seed(n))?))
    }

    /// Torch-style alias of `integers`.
    #[pyo3(signature = (low, high, n))]
    pub fn randint(&self, low: i64, high: i64, n: usize) -> PyResult<VectorInt> {
        self.integers(low, high, n)
    }

    /// Random permutation of 0..n as an index VectorInt.
    #[pyo3(signature = (n,))]
    pub fn permutation(&self, n: usize) -> PyResult<VectorInt> {
        crate::alloc::check_fits::<[u64; 3]>(n)?;
        Ok(indices_to_vectorint(permutation_indices(n, self.call_seed(n))))
    }

    /// Choice indices from 0..n (numpy semantics: replace=True default).
    #[pyo3(signature = (n, size = None, replace = true))]
    pub fn choice(&self, n: usize, size: Option<usize>, replace: bool) -> PyResult<VectorInt> {
        let size = size.unwrap_or(1);
        Ok(indices_to_vectorint(choice_indices(n, size, replace, self.call_seed(size))?))
    }

    /// `n` True/False values, True with probability `p`.
    #[pyo3(signature = (p, n))]
    pub fn bernoulli(&self, p: f64, n: usize) -> PyResult<VectorBool> {
        if !(0.0..=1.0).contains(&p) {
            return Err(invalid(format!("bernoulli: p must be between 0 and 1, got {p}")));
        }
        let bits = fill(n, self.call_seed(n), |rng| rng.gen::<f64>() < p)?;
        Ok(VectorBool::from_bools(&bits))
    }

    /// Successes in `trials` attempts that each succeed with probability `p`.
    #[pyo3(signature = (trials, p, n))]
    pub fn binomial(&self, trials: u64, p: f64, n: usize) -> PyResult<VectorInt> {
        if !(0.0..=1.0).contains(&p) || trials > i32::MAX as u64 {
            return Err(invalid(format!(
                "binomial: require 0 <= p <= 1 and trials <= {}, got trials={trials}, p={p}",
                i32::MAX
            )));
        }
        let dist = Binomial::new(trials, p).map_err(|e| invalid(format!("binomial: {e}")))?;
        Ok(VectorInt::new(fill(n, self.call_seed(n), |rng| dist.sample(rng) as i64)?))
    }

    /// Event counts with an average of `lam`.
    #[pyo3(signature = (lam, n))]
    pub fn poisson(&self, lam: f64, n: usize) -> PyResult<VectorInt> {
        if !(lam > 0.0 && lam <= 1e15) {
            return Err(invalid(format!("poisson: require 0 < lam <= 1e15, got {lam}")));
        }
        // Smaller pieces than usual: a Poisson draw costs several times a normal one.
        const PIECE: usize = 8192;
        let seed = self.call_seed(n);
        if lam >= 10.0 {
            let dist = Ptrs::new(lam);
            return Ok(VectorInt::new(fill_in_pieces(n, PIECE, seed, |rng| dist.sample(rng))?));
        }
        let dist = Poisson::new(lam).map_err(|e| invalid(format!("poisson: {e}")))?;
        // rand_distr gives -1 when `lam` is too small for exp(-lam) to differ from 1.
        let draw = |rng: &mut StdRng| (dist.sample(rng) as i64).max(0);
        Ok(VectorInt::new(fill_in_pieces(n, PIECE, seed, draw)?))
    }

    /// Indices from `0..len(weights)`, each picked in proportion to its weight.
    #[pyo3(signature = (weights, n))]
    pub fn categorical(&self, weights: &Bound<'_, PyAny>, n: usize) -> PyResult<VectorInt> {
        let totals = cumulative(&numbers(weights)?)?;
        Ok(VectorInt::new(fill(n, self.call_seed(n), |rng| pick(&totals, rng.gen()))?))
    }

    /// Waiting times between events that happen `rate` times per unit of time.
    #[pyo3(signature = (rate, *shape))]
    pub fn exponential(&self, rate: f64, shape: Vec<usize>) -> PyResult<Array> {
        positive("exponential", "rate", rate)?;
        let dist = Exp::new(rate).map_err(|e| invalid(format!("exponential: {e}")))?;
        let n = crate::alloc::checked_len(&shape)?;
        array_from(dist, shape, self.call_seed(n))
    }

    /// Gamma samples; the mean is `shape_k * scale`.
    #[pyo3(signature = (shape_k, scale, *shape))]
    pub fn gamma(&self, shape_k: f64, scale: f64, shape: Vec<usize>) -> PyResult<Array> {
        positive("gamma", "shape_k", shape_k)?;
        positive("gamma", "scale", scale)?;
        let dist = Gamma::new(shape_k, scale).map_err(|e| invalid(format!("gamma: {e}")))?;
        let n = crate::alloc::checked_len(&shape)?;
        array_from(dist, shape, self.call_seed(n))
    }

    /// Beta samples in [0, 1]; the mean is `a / (a + b)`.
    #[pyo3(signature = (a, b, *shape))]
    pub fn beta(&self, a: f64, b: f64, shape: Vec<usize>) -> PyResult<Array> {
        positive("beta", "a", a)?;
        positive("beta", "b", b)?;
        let dist = Beta::new(a, b).map_err(|e| invalid(format!("beta: {e}")))?;
        let n = crate::alloc::checked_len(&shape)?;
        array_from(dist, shape, self.call_seed(n))
    }

    /// Values whose logarithm is Normal(mu, sigma).
    #[pyo3(signature = (mu, sigma, *shape))]
    pub fn lognormal(&self, mu: f64, sigma: f64, shape: Vec<usize>) -> PyResult<Array> {
        check_normal(mu, sigma)?;
        let dist = LogNormal::new(mu, sigma).map_err(|e| invalid(format!("lognormal: {e}")))?;
        let n = crate::alloc::checked_len(&shape)?;
        array_from(dist, shape, self.call_seed(n))
    }

    /// `n` rows of correlated normal variables, one column per entry of `mean`.
    #[pyo3(signature = (mean, cov, n))]
    pub fn multivariate_normal(
        &self,
        mean: &Bound<'_, PyAny>,
        cov: &Bound<'_, PyAny>,
        n: usize,
    ) -> PyResult<Array> {
        let mean = numbers(mean)?;
        let used = n.saturating_mul(mean.len());
        crate::sampling::multivariate_normal(&mean, cov, n, self.call_seed(used))
    }

    /// Random walks: each step adds `drift` plus Normal(0, `volatility`) noise.
    #[pyo3(signature = (steps, paths=1, start=0.0, drift=0.0, volatility=1.0))]
    pub fn random_walk(
        &self,
        steps: usize,
        paths: usize,
        start: f64,
        drift: f64,
        volatility: f64,
    ) -> PyResult<Array> {
        finite("random_walk", &[("start", start), ("drift", drift), ("volatility", volatility)])?;
        if volatility < 0.0 {
            return Err(invalid("random_walk: volatility must be >= 0".into()));
        }
        let seed = self.call_seed(steps.saturating_mul(paths));
        crate::processes::paths(start, steps, paths, seed, |x, z| x + drift + volatility * z)
    }

    /// Market prices following geometric Brownian motion. `mu` and `sigma` are
    /// yearly; the default `dt` is one trading day.
    #[pyo3(signature = (start, mu, sigma, steps, paths=1, dt=1.0 / 252.0))]
    pub fn price_paths(
        &self,
        start: f64,
        mu: f64,
        sigma: f64,
        steps: usize,
        paths: usize,
        dt: f64,
    ) -> PyResult<Array> {
        finite("price_paths", &[("start", start), ("mu", mu), ("sigma", sigma), ("dt", dt)])?;
        if !(start > 0.0 && sigma >= 0.0 && dt > 0.0) {
            return Err(invalid("price_paths: require start > 0, sigma >= 0 and dt > 0".into()));
        }
        let drift = (mu - 0.5 * sigma * sigma) * dt;
        let spread = sigma * dt.sqrt();
        let seed = self.call_seed(steps.saturating_mul(paths));
        crate::processes::paths(start, steps, paths, seed, |x, z| x * (drift + spread * z).exp())
    }

    /// Series pulled back towards `mean` (Ornstein-Uhlenbeck), such as
    /// temperatures or interest rates.
    #[pyo3(signature = (start, mean, speed, sigma, steps, paths=1, dt=1.0))]
    #[allow(clippy::too_many_arguments)]
    pub fn mean_reverting(
        &self,
        start: f64,
        mean: f64,
        speed: f64,
        sigma: f64,
        steps: usize,
        paths: usize,
        dt: f64,
    ) -> PyResult<Array> {
        finite(
            "mean_reverting",
            &[("start", start), ("mean", mean), ("speed", speed), ("sigma", sigma), ("dt", dt)],
        )?;
        if !(speed > 0.0 && sigma >= 0.0 && dt > 0.0) {
            return Err(invalid("mean_reverting: require speed > 0, sigma >= 0 and dt > 0".into()));
        }
        let keep = (-speed * dt).exp();
        let spread = sigma * (-(-2.0 * speed * dt).exp_m1() / (2.0 * speed)).sqrt();
        let seed = self.call_seed(steps.saturating_mul(paths));
        crate::processes::paths(start, steps, paths, seed, |x, z| {
            mean + (x - mean) * keep + spread * z
        })
    }

    /// States of a Markov chain: `transition[i][j]` is the probability of
    /// moving from state `i` to state `j`.
    #[pyo3(signature = (transition, steps, start=0))]
    pub fn markov_chain(
        &self,
        transition: &Bound<'_, PyAny>,
        steps: usize,
        start: usize,
    ) -> PyResult<VectorInt> {
        crate::processes::markov_chain(transition, steps, start, self.call_seed(steps))
    }

    /// Arrival times up to `until` of events that happen `rate` times per unit.
    #[pyo3(signature = (rate, until))]
    pub fn event_times(&self, rate: f64, until: f64) -> PyResult<Vector> {
        let used = (rate * until) as usize;
        crate::processes::event_times(rate, until, self.call_seed(used.max(1)))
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
    let base = seed.or_else(next_global_seed).unwrap_or_else(random_base);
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
pub fn permutation(n: usize, seed: Option<u64>) -> PyResult<VectorInt> {
    crate::alloc::check_fits::<[u64; 3]>(n)?;
    let base = seed.or_else(next_global_seed).unwrap_or_else(random_base);
    Ok(indices_to_vectorint(permutation_indices(n, base)))
}

/// Choice indices from 0..n (numpy semantics: replace=True default).
#[pyfunction]
#[pyo3(signature = (n, size = None, replace = true, seed = None))]
pub fn choice(n: usize, size: Option<usize>, replace: bool, seed: Option<u64>) -> PyResult<VectorInt> {
    let size = size.unwrap_or(1);
    let base = seed.or_else(next_global_seed).unwrap_or_else(random_base);
    Ok(indices_to_vectorint(choice_indices(n, size, replace, base)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- splitmix64 finalizer -------------------------------------------

    #[test]
    fn mix_matches_splitmix64_reference_value() {
        // splitmix64(0) from the reference implementation.  Pinning this
        // catches any accidental change to the finalizer, which would silently
        // reshuffle every seeded stream.
        assert_eq!(mix(0), 0xE220_A839_7B1D_CDAF);
        assert_eq!(mix(1), 0x910A_2DEC_8902_5CC1);
    }

    #[test]
    fn mix_is_deterministic_and_decorrelates_neighbours() {
        for x in [0u64, 1, 2, 42, u64::MAX] {
            assert_eq!(mix(x), mix(x));
        }
        // neighbouring seeds must not produce neighbouring outputs, or
        // seed=1 and seed=2 would generate near-identical arrays
        assert_ne!(mix(0), mix(1));
        assert_ne!(mix(1), mix(2));
        assert_ne!(mix(42), mix(43));
    }

    // ---- windowed f64 stream --------------------------------------------

    #[test]
    fn window_draw_of_zero_is_empty() {
        assert!(fill_f64_window(7, 0, 0, &Dist::Uniform01).is_empty());
        assert!(fill_f64_window(7, 100, 0, &Dist::Uniform01).is_empty());
    }

    #[test]
    fn seeded_draw_is_reproducible_and_seed_sensitive() {
        let a = fill_f64(1000, &Dist::Normal01, Some(123));
        let b = fill_f64(1000, &Dist::Normal01, Some(123));
        assert_eq!(a, b);
        let c = fill_f64(1000, &Dist::Normal01, Some(124));
        assert_ne!(a, c);
    }

    #[test]
    fn window_is_exact_prefix_of_longer_draw() {
        // Documented invariant: a draw of n elements at offset 0 is the exact
        // prefix of a longer draw from the same base.
        let full = fill_f64(3 * CHUNK + 100, &Dist::Uniform01, Some(9));
        for n in [1usize, CHUNK - 1, CHUNK, CHUNK + 1, 2 * CHUNK, 3 * CHUNK] {
            let prefix = fill_f64_window(9, 0, n, &Dist::Uniform01);
            assert_eq!(prefix, full[..n], "prefix mismatch at n={n}");
        }
    }

    #[test]
    fn window_is_exact_slice_of_longer_draw() {
        // The hard case: a window at a nonzero offset must equal the same
        // slice of a full draw.  Starts straddling chunk boundaries exercise
        // the two edge chunks (which must still consume the skipped draws),
        // and interior offsets exercise the parallel interior path.
        let base = 4242u64;
        let full = fill_f64(4 * CHUNK, &Dist::Uniform01, Some(base));
        let starts = [
            0usize,
            1,
            CHUNK - 1,
            CHUNK,
            CHUNK + 1,
            2 * CHUNK - 3,
            2 * CHUNK,
            3 * CHUNK + 17,
        ];
        for &s in &starts {
            for n in [1usize, 7, CHUNK, CHUNK + 5] {
                if s + n > full.len() {
                    continue;
                }
                let w = fill_f64_window(base, s, n, &Dist::Uniform01);
                assert_eq!(w, full[s..s + n], "window mismatch at start={s} n={n}");
            }
        }
    }

    #[test]
    fn window_result_is_independent_of_thread_count() {
        // Reproducibility must not depend on how the work happened to be
        // scheduled.  Scoped pools leave the global pool untouched.
        let base = 31337u64;
        let n = 3 * CHUNK + 500;
        let serial = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| fill_f64_window(base, CHUNK / 2, n, &Dist::Normal01));
        let parallel = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| fill_f64_window(base, CHUNK / 2, n, &Dist::Normal01));
        assert_eq!(serial, parallel);
    }

    #[test]
    fn uniform_range_respects_bounds() {
        let v = fill_f64(5000, &Dist::UniformRange(-2.0, 3.0), Some(11));
        assert!(v.iter().all(|x| (-2.0..3.0).contains(x)));
    }

    #[test]
    fn normal_loc_scale_shifts_the_mean() {
        // std-error of the mean is 0.5/sqrt(20000) ~= 0.0035, so 0.05 is ~14 sigma
        let v = fill_f64(20_000, &Dist::NormalLocScale(5.0, 0.5), Some(3));
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        assert!((mean - 5.0).abs() < 0.05, "mean was {mean}");
    }

    // ---- integers ---------------------------------------------------------

    #[test]
    fn integers_i64_stays_in_range() {
        let v = integers_i64(20_000, -5, 5, 77).unwrap();
        assert_eq!(v.len(), 20_000);
        assert!(v.iter().all(|&x| (-5..5).contains(&x)));
    }

    #[test]
    fn integers_i64_is_reproducible_and_seed_sensitive() {
        let a = integers_i64(5000, 0, 1_000_000, 5).unwrap();
        let b = integers_i64(5000, 0, 1_000_000, 5).unwrap();
        let c = integers_i64(5000, 0, 1_000_000, 6).unwrap();
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn integers_i64_spans_more_than_one_chunk() {
        // crosses the CHUNK boundary so the per-chunk seeding is exercised
        let v = integers_i64(CHUNK + 50, 0, i64::MAX, 2).unwrap();
        assert!(v.iter().all(|&x| (0..i64::MAX).contains(&x)));
        let distinct = v.iter().collect::<std::collections::HashSet<_>>();
        assert!(distinct.len() > CHUNK, "only {} distinct", distinct.len());
    }

    #[test]
    fn integers_i64_rejects_empty_range() {
        assert!(integers_i64(4, 5, 5, 0).is_err());
        assert!(integers_i64(4, 9, 2, 0).is_err());
    }

    #[test]
    fn integers_i64_zero_draws_is_empty() {
        assert!(integers_i64(0, 0, 10, 0).unwrap().is_empty());
    }

    // ---- permutation ------------------------------------------------------

    #[test]
    fn permutation_is_a_permutation_of_its_range() {
        for n in [0usize, 1, 2, 17, 1000, CHUNK + 3] {
            let p = permutation_indices(n, 8);
            assert_eq!(p.len(), n);
            let mut sorted = p.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..n).collect::<Vec<_>>(), "n={n}");
        }
    }

    #[test]
    fn permutation_trivial_sizes_are_identity() {
        assert!(permutation_indices(0, 1).is_empty());
        assert_eq!(permutation_indices(1, 1), vec![0]);
    }

    #[test]
    fn permutation_is_reproducible_and_seed_sensitive() {
        let a = permutation_indices(5000, 12345);
        let b = permutation_indices(5000, 12345);
        let c = permutation_indices(5000, 12346);
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn permutation_actually_shuffles() {
        // Returning identity for a large n would mean the swap chain is dead.
        // A genuine Fisher-Yates leaves ~1 - 1/e (~63%) of entries moved.
        let n = 1000;
        let p = permutation_indices(n, 99);
        let moved = p.iter().enumerate().filter(|(i, &v)| *i != v).count();
        assert!(moved > n / 4, "only {moved} of {n} entries moved");
    }

    // ---- choice -----------------------------------------------------------

    #[test]
    fn choice_with_replacement_stays_in_range() {
        let c = choice_indices(10, 500, true, 3).unwrap();
        assert_eq!(c.len(), 500);
        assert!(c.iter().all(|&x| x < 10));
    }

    #[test]
    fn choice_without_replacement_is_unique() {
        for (n, size) in [(10usize, 10usize), (1000, 999), (7, 1)] {
            let c = choice_indices(n, size, false, 17).unwrap();
            assert_eq!(c.len(), size, "n={n} size={size}");
            assert!(c.iter().all(|&x| x < n));
            let mut sorted = c.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), size, "duplicate draw for n={n} size={size}");
        }
    }

    #[test]
    fn choice_without_replacement_zero_size_is_empty() {
        assert!(choice_indices(10, 0, false, 1).unwrap().is_empty());
    }

    #[test]
    fn choice_rejects_impossible_requests() {
        // empty population
        assert!(choice_indices(0, 1, true, 1).is_err());
        assert!(choice_indices(0, 1, false, 1).is_err());
        // more samples than items, without replacement
        assert!(choice_indices(5, 6, false, 1).is_err());
    }

    #[test]
    fn choice_is_reproducible() {
        let a = choice_indices(50, 20, false, 4).unwrap();
        let b = choice_indices(50, 20, false, 4).unwrap();
        assert_eq!(a, b);
    }
}
