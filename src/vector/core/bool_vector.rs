//! VectorBool — bit-packed boolean mask dtype (1 bit per element).
//!
//! Storage is a plain `Vec<u64>` word array: N bools cost N/8 bytes
//! (8× less than a numpy bool array) and every logical op runs O(N/64)
//! word-parallel. Comparisons on all four numeric vector classes return
//! this type instead of a Python list of bool.

use numpy::{PyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PySlice};

use rayon::prelude::*;
use super::{Vector, Vector32, VectorInt, VectorInt32};

#[pyclass]
#[derive(Clone)]
pub struct VectorBool {
    words: Vec<u64>,
    len: usize,
}

/// Iterator struct for VectorBool — yields Python bools.
#[pyclass]
pub struct VectorBoolIter {
    words: Vec<u64>,
    len: usize,
    index: usize,
}

// ── core word-level operations (pure Rust) ────────────────────────────────

impl VectorBool {
    #[inline]
    pub(crate) fn tail_mask(len: usize) -> u64 {
        let r = len & 63;
        if r == 0 {
            u64::MAX
        } else {
            (1u64 << r) - 1
        }
    }

    pub fn from_bools(bits: &[bool]) -> Self {
        let n = bits.len();
        let mut words = vec![0u64; n.div_ceil(64)];
        for (i, &b) in bits.iter().enumerate() {
            words[i >> 6] |= (b as u64) << (i & 63);
        }
        Self { words, len: n }
    }

    pub fn zeros(n: usize) -> Self {
        Self {
            words: vec![0u64; n.div_ceil(64)],
            len: n,
        }
    }

    pub fn full(n: usize, v: bool) -> Self {
        let mut m = Self::zeros(n);
        m.fill(v);
        m
    }

    pub fn len_internal(&self) -> usize {
        self.len
    }

    /// Raw bit words (64 masks/word, tail bits guaranteed zero).
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// Consume the vector and return its bit words (no copy).
    pub fn into_words(self) -> Vec<u64> {
        self.words
    }

    #[inline]
    pub fn get_bit(&self, i: usize) -> bool {
        (self.words[i >> 6] >> (i & 63)) & 1 == 1
    }

    #[inline]
    pub fn set_bit(&mut self, i: usize, v: bool) {
        let w = &mut self.words[i >> 6];
        let m = 1u64 << (i & 63);
        if v {
            *w |= m;
        } else {
            *w &= !m;
        }
    }

    pub fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn any_words(&self) -> bool {
        self.words.iter().any(|&w| w != 0)
    }

    pub fn all_bits(&self) -> bool {
        let n = self.words.len();
        for (i, &w) in self.words.iter().enumerate() {
            let m = if i == n - 1 {
                Self::tail_mask(self.len)
            } else {
                u64::MAX
            };
            if w & m != m {
                return false;
            }
        }
        true
    }

    pub fn and_owned(&self, o: &Self) -> Self {
        Self {
            words: self.words.iter().zip(&o.words).map(|(a, b)| a & b).collect(),
            len: self.len,
        }
    }

    /// Compact: keep bits of `self` where `mask` is set (both same length).
    /// Word-driven count-then-fill: no per-element unpack, no Vec<bool>.
    pub(crate) fn compact_by_mask(&self, mask: &Self) -> Self {
        debug_assert_eq!(self.len, mask.len);
        let cnt: usize = mask.words.iter().map(|w| w.count_ones() as usize).sum();
        let mut out_words = vec![0u64; cnt.div_ceil(64)];
        let mut pos = 0usize;
        for (wi, &mw) in mask.words.iter().enumerate() {
            if mw == 0 {
                continue;
            }
            let sw = self.words.get(wi).copied().unwrap_or(0);
            let mut m = mw;
            while m != 0 {
                let b = m.trailing_zeros() as u32;
                m &= m - 1;
                if (sw >> b) & 1 == 1 {
                    out_words[pos >> 6] |= 1u64 << (pos & 63);
                }
                pos += 1;
            }
        }
        Self {
            words: out_words,
            len: pos,
        }
    }

    /// Scatter a scalar over a word-packed mask: `self.words[w] |= mask` or
    /// `&= !mask`. Mask tails are clean (invariant), so self tails stay clean.
    pub(crate) fn scatter_mask(&mut self, mask_words: &[u64], val: bool) {
        for (w, mw) in self.words.iter_mut().zip(mask_words.iter()) {
            if val {
                *w |= *mw;
            } else {
                *w &= !*mw;
            }
        }
    }

    pub fn or_owned(&self, o: &Self) -> Self {
        Self {
            words: self.words.iter().zip(&o.words).map(|(a, b)| a | b).collect(),
            len: self.len,
        }
    }

    pub fn xor_owned(&self, o: &Self) -> Self {
        Self {
            words: self.words.iter().zip(&o.words).map(|(a, b)| a ^ b).collect(),
            len: self.len,
        }
    }

    pub fn not_owned(&self) -> Self {
        let mut words: Vec<u64> = self.words.iter().map(|w| !w).collect();
        if let Some(l) = words.last_mut() {
            *l &= Self::tail_mask(self.len);
        }
        Self { words, len: self.len }
    }

    pub fn fill(&mut self, v: bool) {
        let w = if v { u64::MAX } else { 0u64 };
        for x in self.words.iter_mut() {
            *x = w;
        }
        if let Some(l) = self.words.last_mut() {
            *l &= Self::tail_mask(self.len);
        }
    }

    pub fn iand(&mut self, o: &Self) {
        for (a, b) in self.words.iter_mut().zip(&o.words) {
            *a &= b;
        }
    }

    pub fn ior(&mut self, o: &Self) {
        for (a, b) in self.words.iter_mut().zip(&o.words) {
            *a |= b;
        }
    }

    pub fn ixor(&mut self, o: &Self) {
        for (a, b) in self.words.iter_mut().zip(&o.words) {
            *a ^= b;
        }
    }

    /// Set-bit positions as i64, ascending.
    pub fn nonzero_words(&self) -> Vec<i64> {
        let mut out = Vec::with_capacity(self.count_ones());
        let mut base = 0usize;
        for &w in &self.words {
            let mut w = w;
            while w != 0 {
                let t = w.trailing_zeros() as usize;
                out.push((base + t) as i64);
                w &= w - 1;
            }
            base += 64;
        }
        out
    }

    /// Stable partition: all False first (original order), then True.
    pub fn sorted(&self) -> Self {
        let n = self.len;
        let k = self.count_ones();
        let nf = n - k;
        let mut words = vec![0u64; n.div_ceil(64)];
        if k > 0 {
            let w0 = nf >> 6;
            let b0 = nf & 63;
            if b0 == 0 {
                for x in words.iter_mut().skip(w0) {
                    *x = u64::MAX;
                }
            } else {
                words[w0] |= u64::MAX << b0;
                for x in words.iter_mut().skip(w0 + 1) {
                    *x = u64::MAX;
                }
            }
        }
        if let Some(l) = words.last_mut() {
            *l &= Self::tail_mask(n);
        }
        Self { words, len: n }
    }

    pub fn sorted_desc(&self) -> Self {
        self.not_owned().sorted().not_owned()
    }

    pub fn reversed(&self) -> Self {
        let n = self.len;
        let mut out = Self::zeros(n);
        for i in 0..n {
            if self.get_bit(i) {
                out.set_bit(n - 1 - i, true);
            }
        }
        out
    }

    /// Indices that stably sort this mask: False positions, then True.
    pub fn argsort_words(&self) -> Vec<usize> {
        let n = self.len;
        let t = Self::tail_mask(n);
        let last = self.words.len().saturating_sub(1);
        let mut out = Vec::with_capacity(n);
        for (i, &w) in self.words.iter().enumerate() {
            let m = if i == last { t } else { u64::MAX };
            let mut z = !w & m;
            while z != 0 {
                let b = z.trailing_zeros() as usize;
                out.push(i * 64 + b);
                z &= z - 1;
            }
        }
        for (i, &w) in self.words.iter().enumerate() {
            let m = if i == last { t } else { u64::MAX };
            let mut b = w & m;
            while b != 0 {
                let t = b.trailing_zeros() as usize;
                out.push(i * 64 + t);
                b &= b - 1;
            }
        }
        out
    }

    pub fn to_bool_vec(&self) -> Vec<bool> {
        let n = self.len;
        let mut out = Vec::with_capacity(n);
        for (i, &w) in self.words.iter().enumerate() {
            for b in 0..64usize {
                let p = i * 64 + b;
                if p >= n {
                    break;
                }
                out.push((w >> b) & 1 == 1);
            }
        }
        out
    }

    /// Elementwise map producing a new mask.
    pub fn map_bits(&self, f: impl Fn(bool) -> bool) -> Self {
        let n = self.len;
        let mut words = vec![0u64; n.div_ceil(64)];
        for i in 0..n {
            if f(self.get_bit(i)) {
                words[i >> 6] |= 1u64 << (i & 63);
            }
        }
        Self { words, len: n }
    }
}

impl From<Vec<bool>> for VectorBool {
    fn from(bits: Vec<bool>) -> Self {
        Self::from_bools(&bits)
    }
}


// ---------------------------------------------------------------------------
// comparison kernel: shared op enum + packed output kernels
//
// All 24 numeric dunders and the 6 mask dunders funnel through `Cmp`.
// Packed output writes straight into u64 words (no Vec<bool> intermediate);
// the f64/f32 kernels use AVX2 compare+movemask when available and rayon
// chunking above PACK_PAR_MIN.

/// Canonical elementwise comparison kinds (mirrors Python dunders).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Cmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

const PACK_PAR_MIN: usize = 250_000;
const PACK_CHUNK: usize = 4096;

impl Cmp {
    #[inline(always)]
    pub fn f64(self, a: f64, b: f64) -> bool {
        match self {
            Cmp::Eq => a == b,
            Cmp::Ne => a != b,
            Cmp::Lt => a < b,
            Cmp::Le => a <= b,
            Cmp::Gt => a > b,
            Cmp::Ge => a >= b,
        }
    }
    #[inline(always)]
    pub fn f32(self, a: f32, b: f32) -> bool {
        match self {
            Cmp::Eq => a == b,
            Cmp::Ne => a != b,
            Cmp::Lt => a < b,
            Cmp::Le => a <= b,
            Cmp::Gt => a > b,
            Cmp::Ge => a >= b,
        }
    }
    #[inline(always)]
    pub fn i64(self, a: i64, b: i64) -> bool {
        match self {
            Cmp::Eq => a == b,
            Cmp::Ne => a != b,
            Cmp::Lt => a < b,
            Cmp::Le => a <= b,
            Cmp::Gt => a > b,
            Cmp::Ge => a >= b,
        }
    }
    #[inline(always)]
    #[allow(dead_code)]
    pub fn i32(self, a: i32, b: i32) -> bool {
        match self {
            Cmp::Eq => a == b,
            Cmp::Ne => a != b,
            Cmp::Lt => a < b,
            Cmp::Le => a <= b,
            Cmp::Gt => a > b,
            Cmp::Ge => a >= b,
        }
    }

}

/// AVX packed compare, predicate chosen per match arm (imm8 must be const).
#[cfg(target_arch = "x86_64")]
#[inline]
fn cmp_pd(a: std::arch::x86_64::__m256d, b: std::arch::x86_64::__m256d, op: Cmp) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;
    unsafe {
        match op {
            Cmp::Eq => _mm256_cmp_pd(a, b, _CMP_EQ_OQ),
            Cmp::Ne => _mm256_cmp_pd(a, b, _CMP_NEQ_OQ),
            Cmp::Lt => _mm256_cmp_pd(a, b, _CMP_LT_OQ),
            Cmp::Le => _mm256_cmp_pd(a, b, _CMP_LE_OQ),
            Cmp::Gt => _mm256_cmp_pd(a, b, _CMP_GT_OQ),
            Cmp::Ge => _mm256_cmp_pd(a, b, _CMP_GE_OQ),
        }
    }
}

/// AVX packed f32 compare, same predicate dispatch.
#[cfg(target_arch = "x86_64")]
#[inline]
fn cmp_ps(a: std::arch::x86_64::__m256, b: std::arch::x86_64::__m256, op: Cmp) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    unsafe {
        match op {
            Cmp::Eq => _mm256_cmp_ps(a, b, _CMP_EQ_OQ),
            Cmp::Ne => _mm256_cmp_ps(a, b, _CMP_NEQ_OQ),
            Cmp::Lt => _mm256_cmp_ps(a, b, _CMP_LT_OQ),
            Cmp::Le => _mm256_cmp_ps(a, b, _CMP_LE_OQ),
            Cmp::Gt => _mm256_cmp_ps(a, b, _CMP_GT_OQ),
            Cmp::Ge => _mm256_cmp_ps(a, b, _CMP_GE_OQ),
        }
    }
}

/// Split n elements into PACK_CHUNK slices; parallel above PACK_PAR_MIN.
fn pack_parallel(
    n: usize,
    range: impl Fn(usize, usize) -> Vec<u64> + Sync + Send,
) -> VectorBool {
    if n >= PACK_PAR_MIN && rayon::current_num_threads() > 1 {
        let parts: Vec<Vec<u64>> = (0..n.div_ceil(PACK_CHUNK))
            .into_par_iter()
            .map(|ci| range(ci * PACK_CHUNK, ((ci + 1) * PACK_CHUNK).min(n)))
            .collect();
        let mut words = Vec::with_capacity(n.div_ceil(64));
        for p in parts {
            words.extend_from_slice(&p);
        }
        VectorBool { words, len: n }
    } else {
        VectorBool {
            words: range(0, n),
            len: n,
        }
    }
}

/// Pack an arbitrary index predicate into bit words (scalar + rayon).
pub(crate) fn pack_pred(
    n: usize,
    f: impl Fn(usize) -> bool + Sync + Send,
) -> VectorBool {
    pack_parallel(n, |st, en| {
        let mut words = vec![0u64; (en - st).div_ceil(64)];
        for (widx, w) in words.iter_mut().enumerate() {
            let base = st + (widx << 6);
            let end = (base + 64).min(en);
            let mut acc = 0u64;
            for (k, i) in (base..end).enumerate() {
                acc |= (f(i) as u64) << k;
            }
            *w = acc;
        }
        words
    })
}

/// f64 vs scalar: AVX2 compare+movemask (4 lanes/iter), scalar fallback.
pub(crate) fn pack_f64_scalar(src: &[f64], op: Cmp, s: f64) -> VectorBool {
    pack_parallel(src.len(), |st, en| {
        pack_f64_scalar_range(src, op, s, st, en)
    })
}

pub(crate) fn pack_f64_scalar_range(src: &[f64], op: Cmp, s: f64, st: usize, en: usize) -> Vec<u64> {
    let mut words = vec![0u64; (en - st).div_ceil(64)];
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { pack_f64_scalar_avx(src, op, s, st, en, &mut words) };
            return words;
        }
    }
    for (widx, w) in words.iter_mut().enumerate() {
        let base = st + (widx << 6);
        let end = (base + 64).min(en);
        let mut acc = 0u64;
        for (k, i) in (base..end).enumerate() {
            acc |= (op.f64(src[i], s) as u64) << k;
        }
        *w = acc;
    }
    words
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_f64_scalar_avx(
    src: &[f64],
    op: Cmp,
    s: f64,
    st: usize,
    en: usize,
    words: &mut [u64],
) {
    use std::arch::x86_64::*;
    let sv = _mm256_set1_pd(s);
    let mut widx = 0usize;
    let mut i = st;
    while i + 64 <= en {
        let mut acc = 0u64;
        for k in (0..64).step_by(4) {
            let v = _mm256_loadu_pd(src.as_ptr().add(i + k));
            let c = cmp_pd(v, sv, op);
            acc |= (_mm256_movemask_pd(c) as u64) << k;
        }
        words[widx] = acc;
        widx += 1;
        i += 64;
    }
    if i < en {
        let mut acc = 0u64;
        for (k, j) in (i..en).enumerate() {
            acc |= (op.f64(src[j], s) as u64) << k;
        }
        words[widx] = acc;
    }
}

/// f64 vs f64: AVX2 compare+movemask, scalar fallback.
pub(crate) fn pack_f64_zip(a: &[f64], b: &[f64], op: Cmp) -> VectorBool {
    pack_parallel(a.len(), |st, en| pack_f64_zip_range(a, b, op, st, en))
}

pub(crate) fn pack_f64_zip_range(a: &[f64], b: &[f64], op: Cmp, st: usize, en: usize) -> Vec<u64> {
    let mut words = vec![0u64; (en - st).div_ceil(64)];
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { pack_f64_zip_avx(a, b, op, st, en, &mut words) };
            return words;
        }
    }
    for (widx, w) in words.iter_mut().enumerate() {
        let base = st + (widx << 6);
        let end = (base + 64).min(en);
        let mut acc = 0u64;
        for (k, i) in (base..end).enumerate() {
            acc |= (op.f64(a[i], b[i]) as u64) << k;
        }
        *w = acc;
    }
    words
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_f64_zip_avx(
    a: &[f64],
    b: &[f64],
    op: Cmp,
    st: usize,
    en: usize,
    words: &mut [u64],
) {
    use std::arch::x86_64::*;
    let mut widx = 0usize;
    let mut i = st;
    while i + 64 <= en {
        let mut acc = 0u64;
        for k in (0..64).step_by(4) {
            let va = _mm256_loadu_pd(a.as_ptr().add(i + k));
            let vb = _mm256_loadu_pd(b.as_ptr().add(i + k));
            let c = cmp_pd(va, vb, op);
            acc |= (_mm256_movemask_pd(c) as u64) << k;
        }
        words[widx] = acc;
        widx += 1;
        i += 64;
    }
    if i < en {
        let mut acc = 0u64;
        for (k, j) in (i..en).enumerate() {
            acc |= (op.f64(a[j], b[j]) as u64) << k;
        }
        words[widx] = acc;
    }
}

/// f32 vs f64 scalar: widen each f32 to f64 (exact) then AVX2 packed compare,
/// preserving the historical f64-domain semantics of Vector32 vs float.
pub(crate) fn pack_f32_scalar(src: &[f32], op: Cmp, s: f64) -> VectorBool {
    pack_parallel(src.len(), |st, en| {
        pack_f32_scalar_range(src, op, s, st, en)
    })
}

pub(crate) fn pack_f32_scalar_range(src: &[f32], op: Cmp, s: f64, st: usize, en: usize) -> Vec<u64> {
    let mut words = vec![0u64; (en - st).div_ceil(64)];
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { pack_f32_scalar_avx(src, op, s, st, en, &mut words) };
            return words;
        }
    }
    for (widx, w) in words.iter_mut().enumerate() {
        let base = st + (widx << 6);
        let end = (base + 64).min(en);
        let mut acc = 0u64;
        for (k, i) in (base..end).enumerate() {
            acc |= (op.f64(src[i] as f64, s) as u64) << k;
        }
        *w = acc;
    }
    words
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_f32_scalar_avx(
    src: &[f32],
    op: Cmp,
    s: f64,
    st: usize,
    en: usize,
    words: &mut [u64],
) {
    use std::arch::x86_64::*;
    let sv = _mm256_set1_pd(s);
    let mut widx = 0usize;
    let mut i = st;
    while i + 64 <= en {
        let mut acc = 0u64;
        for k in (0..64).step_by(4) {
            let v4 = _mm_loadu_ps(src.as_ptr().add(i + k));
            let v8 = _mm256_cvtps_pd(v4);
            let c = cmp_pd(v8, sv, op);
            acc |= (_mm256_movemask_pd(c) as u64) << k;
        }
        words[widx] = acc;
        widx += 1;
        i += 64;
    }
    if i < en {
        let mut acc = 0u64;
        for (k, j) in (i..en).enumerate() {
            acc |= (op.f64(src[j] as f64, s) as u64) << k;
        }
        words[widx] = acc;
    }
}

/// f32 vs f32: AVX2 packed f32 compare (8 lanes/iter). Exact equivalence with
/// widening both sides to f64: the widening is lossless and IEEE comparisons
/// on exact representations agree in both domains (including NaN).
pub(crate) fn pack_f32_zip(a: &[f32], b: &[f32], op: Cmp) -> VectorBool {
    pack_parallel(a.len(), |st, en| pack_f32_zip_range(a, b, op, st, en))
}

pub(crate) fn pack_f32_zip_range(a: &[f32], b: &[f32], op: Cmp, st: usize, en: usize) -> Vec<u64> {
    let mut words = vec![0u64; (en - st).div_ceil(64)];
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { pack_f32_zip_avx(a, b, op, st, en, &mut words) };
            return words;
        }
    }
    for (widx, w) in words.iter_mut().enumerate() {
        let base = st + (widx << 6);
        let end = (base + 64).min(en);
        let mut acc = 0u64;
        for (k, i) in (base..end).enumerate() {
            acc |= (op.f32(a[i], b[i]) as u64) << k;
        }
        *w = acc;
    }
    words
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_f32_zip_avx(
    a: &[f32],
    b: &[f32],
    op: Cmp,
    st: usize,
    en: usize,
    words: &mut [u64],
) {
    use std::arch::x86_64::*;
    let mut widx = 0usize;
    let mut i = st;
    while i + 64 <= en {
        let mut acc = 0u64;
        for k in (0..64).step_by(8) {
            let va = _mm256_loadu_ps(a.as_ptr().add(i + k));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i + k));
            let c = cmp_ps(va, vb, op);
            acc |= (_mm256_movemask_ps(c) as u64) << k;
        }
        words[widx] = acc;
        widx += 1;
        i += 64;
    }
    if i < en {
        let mut acc = 0u64;
        for (k, j) in (i..en).enumerate() {
            acc |= (op.f32(a[j], b[j]) as u64) << k;
        }
        words[widx] = acc;
    }
}

/// AVX2 signed i64 compare (4 lanes/iter). Signed semantics match `op.i64`.
#[cfg(target_arch = "x86_64")]
#[inline]
fn cmp_epi64(
    a: std::arch::x86_64::__m256i,
    b: std::arch::x86_64::__m256i,
    op: Cmp,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    unsafe {
        match op {
            Cmp::Eq => _mm256_cmpeq_epi64(a, b),
            Cmp::Ne => _mm256_xor_si256(_mm256_cmpeq_epi64(a, b), _mm256_set1_epi32(-1)),
            Cmp::Lt => _mm256_cmpgt_epi64(b, a),
            Cmp::Le => _mm256_xor_si256(_mm256_cmpgt_epi64(a, b), _mm256_set1_epi32(-1)),
            Cmp::Gt => _mm256_cmpgt_epi64(a, b),
            Cmp::Ge => _mm256_xor_si256(_mm256_cmpgt_epi64(b, a), _mm256_set1_epi32(-1)),
        }
    }
}

/// AVX2 signed i32 compare (8 lanes/iter). Signed semantics match `op.i64`
/// on sign-extended operands (order-preserving).
#[cfg(target_arch = "x86_64")]
#[inline]
fn cmp_epi32(
    a: std::arch::x86_64::__m256i,
    b: std::arch::x86_64::__m256i,
    op: Cmp,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    unsafe {
        match op {
            Cmp::Eq => _mm256_cmpeq_epi32(a, b),
            Cmp::Ne => _mm256_xor_si256(_mm256_cmpeq_epi32(a, b), _mm256_set1_epi32(-1)),
            Cmp::Lt => _mm256_cmpgt_epi32(b, a),
            Cmp::Le => _mm256_xor_si256(_mm256_cmpgt_epi32(a, b), _mm256_set1_epi32(-1)),
            Cmp::Gt => _mm256_cmpgt_epi32(a, b),
            Cmp::Ge => _mm256_xor_si256(_mm256_cmpgt_epi32(b, a), _mm256_set1_epi32(-1)),
        }
    }
}

/// i64 vs i64 scalar: AVX2 signed compare+movemask (4 lanes/iter).
pub(crate) fn pack_i64_scalar(src: &[i64], op: Cmp, s: i64) -> VectorBool {
    pack_parallel(src.len(), |st, en| pack_i64_scalar_range(src, op, s, st, en))
}

fn pack_i64_scalar_range(src: &[i64], op: Cmp, s: i64, st: usize, en: usize) -> Vec<u64> {
    let mut words = vec![0u64; (en - st).div_ceil(64)];
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { pack_i64_scalar_avx(src, op, s, st, en, &mut words) };
            return words;
        }
    }
    for (widx, w) in words.iter_mut().enumerate() {
        let base = st + (widx << 6);
        let end = (base + 64).min(en);
        let mut acc = 0u64;
        for (k, i) in (base..end).enumerate() {
            acc |= (op.i64(src[i], s) as u64) << k;
        }
        *w = acc;
    }
    words
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_i64_scalar_avx(
    src: &[i64],
    op: Cmp,
    s: i64,
    st: usize,
    en: usize,
    words: &mut [u64],
) {
    use std::arch::x86_64::*;
    let sv = _mm256_set1_epi64x(s);
    let mut widx = 0usize;
    let mut i = st;
    while i + 64 <= en {
        let mut acc = 0u64;
        for k in (0..64).step_by(4) {
            let v = _mm256_loadu_si256(src.as_ptr().add(i + k) as *const __m256i);
            let c = cmp_epi64(v, sv, op);
            acc |= (_mm256_movemask_pd(_mm256_castsi256_pd(c)) as u64) << k;
        }
        words[widx] = acc;
        widx += 1;
        i += 64;
    }
    if i < en {
        let mut acc = 0u64;
        for (k, j) in (i..en).enumerate() {
            acc |= (op.i64(src[j], s) as u64) << k;
        }
        words[widx] = acc;
    }
}

/// i64 vs i64: AVX2 signed compare+movemask (4 lanes/iter).
pub(crate) fn pack_i64_zip(a: &[i64], b: &[i64], op: Cmp) -> VectorBool {
    pack_parallel(a.len(), |st, en| pack_i64_zip_range(a, b, op, st, en))
}

fn pack_i64_zip_range(a: &[i64], b: &[i64], op: Cmp, st: usize, en: usize) -> Vec<u64> {
    let mut words = vec![0u64; (en - st).div_ceil(64)];
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { pack_i64_zip_avx(a, b, op, st, en, &mut words) };
            return words;
        }
    }
    for (widx, w) in words.iter_mut().enumerate() {
        let base = st + (widx << 6);
        let end = (base + 64).min(en);
        let mut acc = 0u64;
        for (k, i) in (base..end).enumerate() {
            acc |= (op.i64(a[i], b[i]) as u64) << k;
        }
        *w = acc;
    }
    words
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_i64_zip_avx(
    a: &[i64],
    b: &[i64],
    op: Cmp,
    st: usize,
    en: usize,
    words: &mut [u64],
) {
    use std::arch::x86_64::*;
    let mut widx = 0usize;
    let mut i = st;
    while i + 64 <= en {
        let mut acc = 0u64;
        for k in (0..64).step_by(4) {
            let va = _mm256_loadu_si256(a.as_ptr().add(i + k) as *const __m256i);
            let vb = _mm256_loadu_si256(b.as_ptr().add(i + k) as *const __m256i);
            let c = cmp_epi64(va, vb, op);
            acc |= (_mm256_movemask_pd(_mm256_castsi256_pd(c)) as u64) << k;
        }
        words[widx] = acc;
        widx += 1;
        i += 64;
    }
    if i < en {
        let mut acc = 0u64;
        for (k, j) in (i..en).enumerate() {
            acc |= (op.i64(a[j], b[j]) as u64) << k;
        }
        words[widx] = acc;
    }
}

/// i32 vs i64 scalar: widen 4×i32→4×i64 (exact, signed) then AVX2 i64 compare.
pub(crate) fn pack_i32_scalar(src: &[i32], op: Cmp, s: i64) -> VectorBool {
    pack_parallel(src.len(), |st, en| pack_i32_scalar_range(src, op, s, st, en))
}

fn pack_i32_scalar_range(src: &[i32], op: Cmp, s: i64, st: usize, en: usize) -> Vec<u64> {
    let mut words = vec![0u64; (en - st).div_ceil(64)];
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { pack_i32_scalar_avx(src, op, s, st, en, &mut words) };
            return words;
        }
    }
    for (widx, w) in words.iter_mut().enumerate() {
        let base = st + (widx << 6);
        let end = (base + 64).min(en);
        let mut acc = 0u64;
        for (k, i) in (base..end).enumerate() {
            acc |= (op.i64(src[i] as i64, s) as u64) << k;
        }
        *w = acc;
    }
    words
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_i32_scalar_avx(
    src: &[i32],
    op: Cmp,
    s: i64,
    st: usize,
    en: usize,
    words: &mut [u64],
) {
    use std::arch::x86_64::*;
    let sv = _mm256_set1_epi64x(s);
    let mut widx = 0usize;
    let mut i = st;
    while i + 64 <= en {
        let mut acc = 0u64;
        for k in (0..64).step_by(4) {
            let v4 = _mm_loadu_si128(src.as_ptr().add(i + k) as *const __m128i);
            let v8 = _mm256_cvtepi32_epi64(v4);
            let c = cmp_epi64(v8, sv, op);
            acc |= (_mm256_movemask_pd(_mm256_castsi256_pd(c)) as u64) << k;
        }
        words[widx] = acc;
        widx += 1;
        i += 64;
    }
    if i < en {
        let mut acc = 0u64;
        for (k, j) in (i..en).enumerate() {
            acc |= (op.i64(src[j] as i64, s) as u64) << k;
        }
        words[widx] = acc;
    }
}

/// i32 vs i32: AVX2 signed i32 compare (8 lanes/iter).
pub(crate) fn pack_i32_zip(a: &[i32], b: &[i32], op: Cmp) -> VectorBool {
    pack_parallel(a.len(), |st, en| pack_i32_zip_range(a, b, op, st, en))
}

fn pack_i32_zip_range(a: &[i32], b: &[i32], op: Cmp, st: usize, en: usize) -> Vec<u64> {
    let mut words = vec![0u64; (en - st).div_ceil(64)];
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { pack_i32_zip_avx(a, b, op, st, en, &mut words) };
            return words;
        }
    }
    for (widx, w) in words.iter_mut().enumerate() {
        let base = st + (widx << 6);
        let end = (base + 64).min(en);
        let mut acc = 0u64;
        for (k, i) in (base..end).enumerate() {
            acc |= (op.i64(a[i] as i64, b[i] as i64) as u64) << k;
        }
        *w = acc;
    }
    words
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_i32_zip_avx(
    a: &[i32],
    b: &[i32],
    op: Cmp,
    st: usize,
    en: usize,
    words: &mut [u64],
) {
    use std::arch::x86_64::*;
    let mut widx = 0usize;
    let mut i = st;
    while i + 64 <= en {
        let mut acc = 0u64;
        for k in (0..64).step_by(8) {
            let va = _mm256_loadu_si256(a.as_ptr().add(i + k) as *const __m256i);
            let vb = _mm256_loadu_si256(b.as_ptr().add(i + k) as *const __m256i);
            let c = cmp_epi32(va, vb, op);
            acc |= (_mm256_movemask_ps(_mm256_castsi256_ps(c)) as u64) << k;
        }
        words[widx] = acc;
        widx += 1;
        i += 64;
    }
    if i < en {
        let mut acc = 0u64;
        for (k, j) in (i..en).enumerate() {
            acc |= (op.i64(a[j] as i64, b[j] as i64) as u64) << k;
        }
        words[widx] = acc;
    }
}

/// i64 vs i32: widen 4×i32→4×i64 (exact, signed) then AVX2 i64 compare.
pub(crate) fn pack_i64_zip_i32(a: &[i64], b: &[i32], op: Cmp) -> VectorBool {
    pack_parallel(a.len(), |st, en| pack_i64_zip_i32_range(a, b, op, st, en))
}

fn pack_i64_zip_i32_range(a: &[i64], b: &[i32], op: Cmp, st: usize, en: usize) -> Vec<u64> {
    let mut words = vec![0u64; (en - st).div_ceil(64)];
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { pack_i64_zip_i32_avx(a, b, op, st, en, &mut words) };
            return words;
        }
    }
    for (widx, w) in words.iter_mut().enumerate() {
        let base = st + (widx << 6);
        let end = (base + 64).min(en);
        let mut acc = 0u64;
        for (k, i) in (base..end).enumerate() {
            acc |= (op.i64(a[i], b[i] as i64) as u64) << k;
        }
        *w = acc;
    }
    words
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_i64_zip_i32_avx(
    a: &[i64],
    b: &[i32],
    op: Cmp,
    st: usize,
    en: usize,
    words: &mut [u64],
) {
    use std::arch::x86_64::*;
    let mut widx = 0usize;
    let mut i = st;
    while i + 64 <= en {
        let mut acc = 0u64;
        for k in (0..64).step_by(4) {
            let va = _mm256_loadu_si256(a.as_ptr().add(i + k) as *const __m256i);
            let vb32 = _mm_loadu_si128(b.as_ptr().add(i + k) as *const __m128i);
            let vb = _mm256_cvtepi32_epi64(vb32);
            let c = cmp_epi64(va, vb, op);
            acc |= (_mm256_movemask_pd(_mm256_castsi256_pd(c)) as u64) << k;
        }
        words[widx] = acc;
        widx += 1;
        i += 64;
    }
    if i < en {
        let mut acc = 0u64;
        for (k, j) in (i..en).enumerate() {
            acc |= (op.i64(a[j], b[j] as i64) as u64) << k;
        }
        words[widx] = acc;
    }
}

/// i32 vs i64: widen 4×i32→4×i64 (exact, signed) then AVX2 i64 compare.
pub(crate) fn pack_i32_zip_i64(a: &[i32], b: &[i64], op: Cmp) -> VectorBool {
    pack_parallel(a.len(), |st, en| pack_i32_zip_i64_range(a, b, op, st, en))
}

fn pack_i32_zip_i64_range(a: &[i32], b: &[i64], op: Cmp, st: usize, en: usize) -> Vec<u64> {
    let mut words = vec![0u64; (en - st).div_ceil(64)];
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { pack_i32_zip_i64_avx(a, b, op, st, en, &mut words) };
            return words;
        }
    }
    for (widx, w) in words.iter_mut().enumerate() {
        let base = st + (widx << 6);
        let end = (base + 64).min(en);
        let mut acc = 0u64;
        for (k, i) in (base..end).enumerate() {
            acc |= (op.i64(a[i] as i64, b[i]) as u64) << k;
        }
        *w = acc;
    }
    words
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_i32_zip_i64_avx(
    a: &[i32],
    b: &[i64],
    op: Cmp,
    st: usize,
    en: usize,
    words: &mut [u64],
) {
    use std::arch::x86_64::*;
    let mut widx = 0usize;
    let mut i = st;
    while i + 64 <= en {
        let mut acc = 0u64;
        for k in (0..64).step_by(4) {
            let va32 = _mm_loadu_si128(a.as_ptr().add(i + k) as *const __m128i);
            let va = _mm256_cvtepi32_epi64(va32);
            let vb = _mm256_loadu_si256(b.as_ptr().add(i + k) as *const __m256i);
            let c = cmp_epi64(va, vb, op);
            acc |= (_mm256_movemask_pd(_mm256_castsi256_pd(c)) as u64) << k;
        }
        words[widx] = acc;
        widx += 1;
        i += 64;
    }
    if i < en {
        let mut acc = 0u64;
        for (k, j) in (i..en).enumerate() {
            acc |= (op.i64(a[j] as i64, b[j]) as u64) << k;
        }
        words[widx] = acc;
    }
}

/// Pack a byte-per-element bool slice into bit words (tail bits left zero).
pub(crate) fn pack_bool_slice(bits: &[bool]) -> Vec<u64> {
    let mut words = vec![0u64; bits.len().div_ceil(64)];
    for (i, &b) in bits.iter().enumerate() {
        if b {
            words[i >> 6] |= 1u64 << (i & 63);
        }
    }
    words
}


// ── comparison / logic dispatch against arbitrary operands ─────────────────
//
// Semantics mirror the numeric classes: junk operand → TypeError, length
// mismatch → ValueError("length mismatch"). Comparisons are elementwise
// against everything (numpy semantics); bool vs numeric compares the mask
// bit as 1.0/0.0.

#[inline(always)]
fn b2f(b: bool) -> f64 {
    if b {
        1.0
    } else {
        0.0
    }
}

fn cmp_scalar_word(this: &VectorBool, op: Cmp, s: f64) -> VectorBool {
    let p0 = op.f64(0.0, s);
    let p1 = op.f64(1.0, s);
    let n = this.len;
    let mut words = if p0 && p1 {
        vec![u64::MAX; n.div_ceil(64)]
    } else if !p0 && !p1 {
        vec![0u64; n.div_ceil(64)]
    } else if p0 && !p1 {
        this.words.iter().map(|&w| !w).collect()
    } else {
        this.words.clone()
    };
    if let Some(l) = words.last_mut() {
        *l &= VectorBool::tail_mask(n);
    }
    VectorBool { words, len: n }
}

/// Word-level mix: out = (mask & p1) | (!mask & p0), where pK packs
/// `op(K as f64, x)` over xs. Two f64 compares per element, word combine.
fn word_mix<T: Copy + Sync>(
    this: &VectorBool,
    xs: &[T],
    op: Cmp,
    f: impl Fn(T) -> f64 + Sync + Send,
) -> VectorBool {
    let n = this.len;
    let mut out = vec![0u64; n.div_ceil(64)];
    let mix = |wi: usize| -> u64 {
        let a = this.words[wi];
        let start = wi << 6;
        let end = (start + 64).min(n);
        let mut p0 = 0u64;
        let mut p1 = 0u64;
        for (k, i) in (start..end).enumerate() {
            let x = f(xs[i]);
            if op.f64(0.0, x) {
                p0 |= 1u64 << k;
            }
            if op.f64(1.0, x) {
                p1 |= 1u64 << k;
            }
        }
        (a & p1) | (!a & p0)
    };
    if n >= PACK_PAR_MIN && rayon::current_num_threads() > 1 {
        out.par_iter_mut().enumerate().for_each(|(wi, slot)| *slot = mix(wi));
    } else {
        for (wi, slot) in out.iter_mut().enumerate() {
            *slot = mix(wi);
        }
    }
    VectorBool { words: out, len: n }
}

fn cmp_bits(this: &VectorBool, other: &Bound<'_, PyAny>, op: Cmp) -> PyResult<VectorBool> {
    if let Ok(s) = other.extract::<bool>() {
        return Ok(cmp_scalar_word(this, op, b2f(s)));
    }
    if let Ok(s) = other.extract::<i64>() {
        return Ok(cmp_scalar_word(this, op, s as f64));
    }
    if let Ok(s) = other.extract::<f64>() {
        return Ok(cmp_scalar_word(this, op, s));
    }
    if let Ok(v) = other.extract::<PyRef<VectorBool>>() {
        if this.len != v.len {
            return Err(PyValueError::new_err("length mismatch"));
        }
        let words: Vec<u64> = this
            .words
            .iter()
            .zip(v.words.iter())
            .map(|(&a, &b)| match op {
                Cmp::Eq => !(a ^ b),
                Cmp::Ne => a ^ b,
                Cmp::Lt => !a & b,
                Cmp::Le => !a | b,
                Cmp::Gt => a & !b,
                Cmp::Ge => a | !b,
            })
            .collect();
        let mut out = VectorBool { words, len: this.len };
        if let Some(l) = out.words.last_mut() {
            *l &= VectorBool::tail_mask(this.len);
        }
        return Ok(out);
    }
    if let Ok(npb) = crate::np_guard::extract_np::<PyReadonlyArrayDyn<bool>>(&other) {
        if npb.ndim() == 0 {
            let s = npb.as_array().iter().copied().next().unwrap_or(false);
            return Ok(cmp_scalar_word(this, op, b2f(s)));
        }
        let bits: Vec<bool> = npb.as_array().iter().copied().collect();
        if bits.len() != this.len {
            return Err(PyValueError::new_err("length mismatch"));
        }
        return Ok(word_mix(this, &bits, op, b2f));
    }
    if let Ok(v) = other.extract::<PyRef<Vector>>() {
        if this.len != v.len_internal() {
            return Err(PyValueError::new_err("length mismatch"));
        }
        return Ok(v.with_slice(|s| word_mix(this, s, op, |x| x)));
    }
    if let Ok(v) = other.extract::<PyRef<Vector32>>() {
        if this.len != v.len_internal() {
            return Err(PyValueError::new_err("length mismatch"));
        }
        return Ok(v.with_slice(|s| word_mix(this, s, op, |x| x as f64)));
    }
    if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
        if this.len != v.len_internal() {
            return Err(PyValueError::new_err("length mismatch"));
        }
        return Ok(v.with_slice(|s| word_mix(this, s, op, |x| x as f64)));
    }
    if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
        if this.len != v.len_internal() {
            return Err(PyValueError::new_err("length mismatch"));
        }
        return Ok(v.with_slice(|s| word_mix(this, s, op, |x| x as f64)));
    }
    if let Ok(bits) = other.extract::<Vec<bool>>() {
        if bits.len() != this.len {
            return Err(PyValueError::new_err("length mismatch"));
        }
        return Ok(word_mix(this, &bits, op, b2f));
    }
    if let Ok(vals) = other.extract::<Vec<i64>>() {
        if vals.len() != this.len {
            return Err(PyValueError::new_err("length mismatch"));
        }
        return Ok(word_mix(this, &vals, op, |x| x as f64));
    }
    if let Ok(vals) = other.extract::<Vec<f64>>() {
        if vals.len() != this.len {
            return Err(PyValueError::new_err("length mismatch"));
        }
        return Ok(word_mix(this, &vals, op, |x| x));
    }
    Err(PyTypeError::new_err(
        "Expected bool, number, or sequence",
    ))
}

#[derive(Clone, Copy)]
enum LogicOp {
    And,
    Or,
    Xor,
}

impl VectorBool {
    /// `self <op> scalar` with truthiness semantics.
    fn logic_scalar(&self, s: bool, op: LogicOp) -> VectorBool {
        match (op, s) {
            (LogicOp::And, true) | (LogicOp::Or, false) | (LogicOp::Xor, false) => self.clone(),
            (LogicOp::Xor, true) => self.not_owned(),
            (LogicOp::And, false) => VectorBool::zeros(self.len),
            (LogicOp::Or, true) => {
                let mut all = VectorBool::zeros(self.len);
                all.fill(true);
                all
            }
        }
    }

    /// Resolve `other` to a standalone VectorBool mask using
    /// mask/truthiness semantics (non-zero numeric = True), without
    /// combining. Length mismatch → ValueError, junk → TypeError.
    fn resolve_mask(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        let check = |n: usize| -> PyResult<()> {
            if n != self.len {
                return Err(PyValueError::new_err("length mismatch"));
            }
            Ok(())
        };
        if let Ok(v) = other.extract::<PyRef<VectorBool>>() {
            check(v.len)?;
            return Ok((*v).clone());
        }
        if let Ok(npb) = crate::np_guard::extract_np::<PyReadonlyArrayDyn<bool>>(&other) {
            if npb.ndim() == 0 {
                let s = npb.as_array().iter().copied().next().unwrap_or(false);
                let mut m = VectorBool::zeros(self.len);
                m.fill(s);
                return Ok(m);
            }
            let bits = npb.as_array().iter().copied().collect::<Vec<bool>>();
            check(bits.len())?;
            return Ok(VectorBool::from_bools(&bits));
        }
        if let Ok(s) = other.extract::<i64>() {
            let mut m = VectorBool::zeros(self.len);
            m.fill(s != 0);
            return Ok(m);
        }
        if let Ok(s) = other.extract::<f64>() {
            let mut m = VectorBool::zeros(self.len);
            m.fill(s != 0.0);
            return Ok(m);
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            check(v.len_internal())?;
            return Ok(v.with_slice(|s| {
                VectorBool::from_bools(&s.iter().map(|&x| x != 0.0).collect::<Vec<bool>>())
            }));
        }
        if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            check(v.len_internal())?;
            return Ok(v.with_slice(|s| {
                VectorBool::from_bools(&s.iter().map(|&x| x != 0.0).collect::<Vec<bool>>())
            }));
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
            check(v.len_internal())?;
            return Ok(v.with_slice(|s| {
                VectorBool::from_bools(&s.iter().map(|&x| x != 0).collect::<Vec<bool>>())
            }));
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            check(v.len_internal())?;
            return Ok(v.with_slice(|s| {
                VectorBool::from_bools(&s.iter().map(|&x| x != 0).collect::<Vec<bool>>())
            }));
        }
        if let Ok(bits) = other.extract::<Vec<bool>>() {
            check(bits.len())?;
            return Ok(VectorBool::from_bools(&bits));
        }
        if let Ok(vals) = other.extract::<Vec<i64>>() {
            check(vals.len())?;
            return Ok(VectorBool::from_bools(
                &vals.iter().map(|&x| x != 0).collect::<Vec<bool>>(),
            ));
        }
        if let Ok(vals) = other.extract::<Vec<f64>>() {
            check(vals.len())?;
            return Ok(VectorBool::from_bools(
                &vals.iter().map(|&x| x != 0.0).collect::<Vec<bool>>(),
            ));
        }
        Err(PyTypeError::new_err("Expected VectorBool or bool"))
    }

    /// Resolve `other`, then apply `op` elementwise.
    fn logic_op(&self, other: &Bound<'_, PyAny>, op: LogicOp) -> PyResult<VectorBool> {
        if let Ok(s) = other.extract::<bool>() {
            return Ok(self.logic_scalar(s, op));
        }
        let rhs = self.resolve_mask(other)?;
        Ok(match op {
            LogicOp::And => self.and_owned(&rhs),
            LogicOp::Or => self.or_owned(&rhs),
            LogicOp::Xor => self.xor_owned(&rhs),
        })
    }
}

// ── Python surface (ALL richcmp dunders in this single block) ─────────────

#[pymethods]
impl VectorBool {
    /// Construct from a VectorBool, 1-D numpy bool array, or list/sequence of bools.
    #[new]
    #[pyo3(signature = (data = None))]
    pub fn py_new(data: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let Some(data) = data else {
            return Ok(Self::from_bools(&[]));
        };
        if let Ok(v) = data.extract::<PyRef<VectorBool>>() {
            return Ok(v.clone());
        }
        if let Ok(npb) = crate::np_guard::extract_np::<PyReadonlyArrayDyn<bool>>(&data) {
            if npb.ndim() != 1 {
                return Err(PyTypeError::new_err(
                    "VectorBool() expects a 1-D boolean array",
                ));
            }
            let bits: Vec<bool> = npb.as_array().iter().copied().collect();
            return Ok(Self::from_bools(&bits));
        }
        if let Ok(bits) = data.extract::<Vec<bool>>() {
            return Ok(Self::from_bools(&bits));
        }
        Err(PyTypeError::new_err(
            "VectorBool() expects a bool sequence or numpy boolean array",
        ))
    }

    /// Number of elements.
    pub fn __len__(&self) -> usize {
        self.len
    }

    /// Proper iterator (matches the other vector classes).
    pub fn __iter__(slf: PyRef<'_, Self>) -> VectorBoolIter {
        VectorBoolIter {
            words: slf.words.clone(),
            len: slf.len,
            index: 0,
        }
    }

    /// `x in mask` — True if x equals at least one element.
    /// For a bool mask: `True in m` == m.any(), `False in m` == !m.all().
    pub fn __contains__(&self, val: bool) -> bool {
        if val {
            self.any_words()
        } else {
            !self.all_bits()
        }
    }

    /// int -> bool (negatives wrap); slice -> VectorBool;
    /// VectorBool mask of equal length -> filtered VectorBool.
    pub fn __getitem__(&self, index: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(i) = index.extract::<isize>() {
                let len = self.len as isize;
                let idx = if i < 0 { i + len } else { i };
                if idx < 0 || idx >= len {
                    return Err(PyIndexError::new_err("index out of range"));
                }
                return Ok(PyBool::new(py, self.get_bit(idx as usize))
                    .to_owned()
                    .into_any()
                    .unbind());
            }
            if let Ok(sl) = index.downcast::<PySlice>() {
                let idx = sl.indices(self.len as isize)?;
                if idx.step == 1 && idx.slicelength > 0 {
                    let len = idx.slicelength as usize;
                    let words = crate::slicing::bit_range(&self.words, idx.start as usize, len);
                    return Ok(VectorBool { words, len }.into_pyobject(py)?.into_any().unbind());
                }
                let (mut i, stop, step) = (idx.start, idx.stop, idx.step);
                let mut bits = Vec::new();
                if step > 0 {
                    while i < stop {
                        bits.push(self.get_bit(i as usize));
                        i += step;
                    }
                } else {
                    while i > stop {
                        if i >= 0 {
                            bits.push(self.get_bit(i as usize));
                        }
                        i += step;
                    }
                }
                return Ok(VectorBool::from_bools(&bits)
                    .into_pyobject(py)?
                    .into_any()
                    .unbind());
            }
            if let Ok(m) = index.extract::<PyRef<VectorBool>>() {
                if m.len != self.len {
                    return Err(PyValueError::new_err("length mismatch"));
                }
                return Ok(self
                    .compact_by_mask(&m)
                    .into_pyobject(py)?
                    .into_any()
                    .unbind());
            }
            if let Ok(npb) = crate::np_guard::extract_np::<PyReadonlyArrayDyn<bool>>(&index) {
                if let Ok(slice) = npb.as_slice() {
                    if slice.len() != self.len {
                        return Err(PyValueError::new_err("length mismatch"));
                    }
                    let mw = VectorBool {
                        words: pack_bool_slice(slice),
                        len: self.len,
                    };
                    return Ok(self
                        .compact_by_mask(&mw)
                        .into_pyobject(py)?
                        .into_any()
                        .unbind());
                }
            }
            if let Ok(mask) = index.extract::<Vec<bool>>() {
                if mask.len() != self.len {
                    return Err(PyValueError::new_err("length mismatch"));
                }
                let mw = VectorBool {
                    words: pack_bool_slice(&mask),
                    len: self.len,
                };
                return Ok(self
                    .compact_by_mask(&mw)
                    .into_pyobject(py)?
                    .into_any()
                    .unbind());
            }
            Err(PyTypeError::new_err(
                "__getitem__ requires int, slice or boolean mask (VectorBool, numpy bool, list of bool)",
            ))
        })
    }

    /// Set one element (negative index wraps; out of range -> IndexError),
    /// or scatter a scalar bool over a boolean mask (VectorBool / numpy bool /
    /// list of bools — same forms ``__getitem__`` accepts as a mask).
    pub fn __setitem__(&mut self, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let len = self.len as isize;
        let val = value.extract::<bool>().map_err(|_| {
            PyTypeError::new_err("Expected bool")
        })?;

        if let Ok(idx) = key.extract::<isize>() {
            let actual = if idx < 0 { idx + len } else { idx };
            if actual < 0 || actual >= len {
                return Err(PyIndexError::new_err("index out of range"));
            }
            self.set_bit(actual as usize, val);
            return Ok(());
        }

        // Mask scatter: VectorBool / numpy bool / list of bools (word-driven)
        if let Ok(vb) = key.extract::<PyRef<VectorBool>>() {
            if vb.len as isize != len {
                return Err(PyValueError::new_err(
                    "mask length must match vector length",
                ));
            }
            self.scatter_mask(&vb.words, val);
            return Ok(());
        }
        if let Ok(npb) = crate::np_guard::extract_np::<PyReadonlyArrayDyn<bool>>(&key) {
            if let Ok(sl) = npb.as_slice() {
                if sl.len() as isize != len {
                    return Err(PyValueError::new_err(
                        "mask length must match vector length",
                    ));
                }
                let mw = pack_bool_slice(sl);
                self.scatter_mask(&mw, val);
                return Ok(());
            }
        }
        if let Ok(mb) = key.extract::<Vec<bool>>() {
            if mb.len() as isize != len {
                return Err(PyValueError::new_err(
                    "mask length must match vector length",
                ));
            }
            let mw = pack_bool_slice(&mb);
            self.scatter_mask(&mw, val);
            return Ok(());
        }
        Err(PyTypeError::new_err(
            "Index must be int or mask (VectorBool, numpy bool, list of bool)",
        ))
    }

    /// Materialize as a Python list of bools.
    pub fn tolist(&self) -> Vec<bool> {
        self.to_bool_vec()
    }

    /// Alias of `tolist`.
    pub fn to_list(&self) -> Vec<bool> {
        self.to_bool_vec()
    }

    /// Number of True (default) or of the given value.
    #[pyo3(signature = (value=None))]
    pub fn count(&self, value: Option<bool>) -> usize {
        let t = self.count_ones();
        match value {
            None | Some(true) => t,
            Some(false) => self.len - t,
        }
    }

    /// True if at least one bit is set (empty -> False).
    pub fn any(&self) -> bool {
        self.any_words()
    }

    /// True if every bit is set (empty -> True).
    pub fn all(&self) -> bool {
        self.all_bits()
    }

    /// Number of True bits (alias of count()).
    pub fn sum(&self) -> usize {
        self.count_ones()
    }

    /// Positions of True bits as VectorInt.
    pub fn nonzero(&self) -> VectorInt {
        VectorInt::new(self.nonzero_words())
    }

    /// Stable partition: False first, then True.
    pub fn sort(&self) -> VectorBool {
        self.sorted()
    }

    /// Stable partition: True first, then False.
    pub fn sort_desc(&self) -> VectorBool {
        self.sorted_desc()
    }

    /// Indices that stably sort this mask (False positions, then True).
    pub fn argsort(&self) -> Vec<usize> {
        self.argsort_words()
    }

    /// Bit order reversed (new mask).
    pub fn reverse(&self) -> VectorBool {
        self.reversed()
    }

    /// Truth value: numpy semantics — only a single element is truthy,
    /// anything else raises (empty masks included).
    pub fn __bool__(&self) -> PyResult<bool> {
        if self.len == 1 {
            return Ok(self.get_bit(0));
        }
        Err(PyValueError::new_err(format!(
            "the truth value of a VectorBool with {} elements is ambiguous; \
             use .any(), .all() or .count()",
            self.len
        )))
    }

    // ── logic operations ──────────────────────────────────────────────────

    /// Elementwise ``&`` (mask, bool or nonzero sequence on the right).
    pub fn __and__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        self.logic_op(other, LogicOp::And)
    }
    /// Reflected ``&`` (same semantics).
    pub fn __rand__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        self.logic_op(other, LogicOp::And)
    }
    /// Elementwise ``|`` (mask, bool or nonzero sequence on the right).
    pub fn __or__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        self.logic_op(other, LogicOp::Or)
    }
    /// Reflected ``|`` (same semantics).
    pub fn __ror__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        self.logic_op(other, LogicOp::Or)
    }
    /// Elementwise ``^`` (mask, bool or nonzero sequence on the right).
    pub fn __xor__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        self.logic_op(other, LogicOp::Xor)
    }
    /// Reflected ``^`` (same semantics).
    pub fn __rxor__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        self.logic_op(other, LogicOp::Xor)
    }

    /// Elementwise ``~`` (new mask).
    pub fn __invert__(&self) -> VectorBool {
        self.not_owned()
    }

    /// In-place ``&=`` (self-rhs is a no-op; scalar False fills all).
    pub fn __iand__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if other.as_ptr() == slf.as_ptr() {
            return Ok(());
        }
        if let Ok(s) = other.extract::<bool>() {
            if !s {
                crate::borrow_mut_waiting(slf).fill(false);
            }
            return Ok(());
        }
        let rhs = slf.borrow().resolve_mask(other)?;
        crate::borrow_mut_waiting(slf).iand(&rhs);
        Ok(())
    }

    /// In-place ``|=`` (self-rhs is a no-op; scalar True fills all).
    pub fn __ior__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if other.as_ptr() == slf.as_ptr() {
            return Ok(());
        }
        if let Ok(s) = other.extract::<bool>() {
            if s {
                crate::borrow_mut_waiting(slf).fill(true);
            }
            return Ok(());
        }
        let rhs = slf.borrow().resolve_mask(other)?;
        crate::borrow_mut_waiting(slf).ior(&rhs);
        Ok(())
    }

    /// In-place ``^=`` (self-rhs clears everything).
    pub fn __ixor__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if other.as_ptr() == slf.as_ptr() {
            crate::borrow_mut_waiting(slf).fill(false);
            return Ok(());
        }
        if let Ok(s) = other.extract::<bool>() {
            if s {
                let new = slf.borrow().not_owned();
                *crate::borrow_mut_waiting(slf) = new;
            }
            return Ok(());
        }
        let rhs = slf.borrow().resolve_mask(other)?;
        crate::borrow_mut_waiting(slf).ixor(&rhs);
        Ok(())
    }

    // ── elementwise ordered comparisons (numpy semantics) ─────────────────

    /// Elementwise ``self == other`` → VectorBool mask.
    pub fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_bits(self, other, Cmp::Eq)
    }
    /// Elementwise ``self != other`` → VectorBool mask.
    pub fn __ne__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_bits(self, other, Cmp::Ne)
    }
    /// Elementwise ``self < other`` → VectorBool mask (False < True).
    pub fn __lt__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_bits(self, other, Cmp::Lt)
    }
    /// Elementwise ``self <= other`` → VectorBool mask.
    pub fn __le__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_bits(self, other, Cmp::Le)
    }
    /// Elementwise ``self > other`` → VectorBool mask.
    pub fn __gt__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_bits(self, other, Cmp::Gt)
    }
    /// Elementwise ``self >= other`` → VectorBool mask.
    pub fn __ge__(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorBool> {
        cmp_bits(self, other, Cmp::Ge)
    }

    // ── numpy-style properties ────────────────────────────────────────────

    /// numpy-style dtype name (``"bool"``).
    #[getter]
    fn dtype(&self) -> &'static str {
        "bool"
    }

    /// numpy-style shape tuple ``(n,)``.
    #[getter]
    fn shape(&self) -> (usize,) {
        (self.len,)
    }

    /// numpy-style number of dimensions (always 1).
    #[getter]
    fn ndim(&self) -> usize {
        1
    }

    /// numpy-style element count.
    #[getter]
    fn size(&self) -> usize {
        self.len
    }

    /// Actual storage bytes (bit-packed: ``ceil(n / 8)``).
    #[getter]
    fn nbytes(&self) -> usize {
        self.len.div_ceil(8)
    }

    // ── numpy / display interop ───────────────────────────────────────────

    /// numpy.bool_ 1-D copy of this mask.
    pub fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<bool>>> {
        crate::np_guard::require_numpy(py)?;
        let bits = self.to_bool_vec();
        Ok(PyArray1::from_slice(py, &bits))
    }

    /// __array__ protocol — np.array(mask) / np.asarray(mask) work directly.
    #[pyo3(signature = (dtype=None, copy=None))]
    pub fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let arr = self.to_numpy(py)?.into_any();
        if let Some(dt) = dtype {
            let kwargs = pyo3::types::PyDict::new(py);
            kwargs.set_item("dtype", dt)?;
            if let Some(c) = copy {
                kwargs.set_item("copy", c)?;
            }
            let np = py.import("numpy")?;
            return Ok(np.call_method("asarray", (&arr,), Some(&kwargs))?.into_any());
        }
        Ok(arr)
    }

    /// ``VectorBool([...], dtype=bool)`` (head/tail ellipsis past 8 elements).
    pub fn __repr__(&self) -> String {
        fn fmt(b: bool) -> &'static str {
            if b {
                "True"
            } else {
                "False"
            }
        }
        let n = self.len;
        if n == 0 {
            return "VectorBool([], dtype=bool)".to_string();
        }
        if n > 8 {
            let head: Vec<&str> = (0..4).map(|i| fmt(self.get_bit(i))).collect();
            let tail: Vec<&str> = (n - 4..n).map(|i| fmt(self.get_bit(i))).collect();
            format!(
                "VectorBool([{}, ..., {}], shape=({},), dtype=bool)",
                head.join(", "),
                tail.join(", "),
                n
            )
        } else {
            let vals: Vec<&str> = (0..n).map(|i| fmt(self.get_bit(i))).collect();
            format!("VectorBool([{}], dtype=bool)", vals.join(", "))
        }
    }

    /// Same rendering as __repr__.
    pub fn __str__(&self) -> String {
        self.__repr__()
    }
}

#[pymethods]
impl VectorBoolIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self) -> Option<bool> {
        if self.index < self.len {
            let bit = (self.words[self.index >> 6] >> (self.index & 63)) & 1 == 1;
            self.index += 1;
            Some(bit)
        } else {
            None
        }
    }
}
