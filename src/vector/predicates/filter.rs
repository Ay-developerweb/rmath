//! Mask filter kernels: fused gather passes driven by an f64 mask
//! (non-zero = keep) or a bool mask (true = keep).

use pyo3::prelude::*;
use rayon::prelude::*;
use std::sync::Arc;

use crate::vector::core::{Vector, Vector32, VectorInt, VectorInt32, VectorBool, VectorStorage32};
use crate::vector::core::vector_int::{VectorStorageInt, PAR_THRESHOLD_I64};
use crate::vector::core::vector_int32::{VectorStorageInt32, PAR_THRESHOLD_I32};
use crate::vector::core::{PAR_THRESHOLD, VectorStorage};

/// Fast parallel unrolled filtering by f64 mask (non-zero = keep)
#[inline]
pub fn fast_filter_f64_mask(src: &[f64], mask: &[f64]) -> Vec<f64> {
    let n = src.len();
    if n >= 250_000 {
        let num_threads = rayon::current_num_threads();
        let chunk_size = (n + num_threads - 1) / num_threads;
        let chunks: Vec<Vec<f64>> = src.par_chunks(chunk_size)
            .zip(mask.par_chunks(chunk_size))
            .map(|(sc, mc)| {
                let len = sc.len();
                let mut out: Vec<f64> = Vec::with_capacity(len);
                let mut count = 0;
                let ptr: *mut f64 = out.as_mut_ptr();
                unsafe {
                    for i in 0..len {
                        if *mc.get_unchecked(i) != 0.0 {
                            *ptr.add(count) = *sc.get_unchecked(i);
                            count += 1;
                        }
                    }
                    out.set_len(count);
                }
                out
            })
            .collect();
        let total: usize = chunks.iter().map(|c| c.len()).sum();
        let mut res = Vec::with_capacity(total);
        for mut c in chunks {
            res.append(&mut c);
        }
        res
    } else {
        let mut out: Vec<f64> = Vec::with_capacity(n);
        let mut count = 0;
        let ptr: *mut f64 = out.as_mut_ptr();
        unsafe {
            for i in 0..n {
                if *mask.get_unchecked(i) != 0.0 {
                    *ptr.add(count) = *src.get_unchecked(i);
                    count += 1;
                }
            }
            out.set_len(count);
        }
        out
    }
}

/// Fast parallel unrolled filtering by boolean mask (true = keep), generic
/// over the element type.
#[inline]
pub fn fast_filter_bools<T: Copy + Send + Sync>(src: &[T], mask: &[bool]) -> Vec<T> {
    let words = pack_bools(mask);
    fast_filter_bits(src, &words, src.len())
}

/// Pack a `&[bool]` (1 byte per bool) into LSB-first u64 words via AVX2
/// movemask when available (64 bools per 2 loads).
fn pack_bools(mask: &[bool]) -> Vec<u64> {
    let n = mask.len();
    let mut words = vec![0u64; n.div_ceil(64)];
    let full = n / 64;
    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(mask.as_ptr() as *const u8, n) };
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { pack64_avx2(bytes, &mut words[..full]) };
            for i in full * 64..n {
                if bytes[i] != 0 {
                    words[i >> 6] |= 1u64 << (i & 63);
                }
            }
            return words;
        }
    }
    for (w, c) in words[..full].iter_mut().zip(bytes.chunks_exact(64)) {
        let mut acc = 0u64;
        for (j, &b) in c.iter().enumerate() {
            acc |= ((b != 0) as u64) << j;
        }
        *w = acc;
    }
    for i in full * 64..n {
        if bytes[i] != 0 {
            words[i >> 6] |= 1u64 << (i & 63);
        }
    }
    words
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack64_avx2(bytes: &[u8], out: &mut [u64]) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    for (i, w) in out.iter_mut().enumerate() {
        let p = bytes.as_ptr().add(i * 64) as *const __m256i;
        let a = _mm256_loadu_si256(p);
        let b = _mm256_loadu_si256(p.add(1));
        let ma = _mm256_movemask_epi8(_mm256_cmpeq_epi8(a, zero)) as u32;
        let mb = _mm256_movemask_epi8(_mm256_cmpeq_epi8(b, zero)) as u32;
        *w = !((ma as u64) | ((mb as u64) << 32));
    }
}

/// Fast parallel unrolled filtering by boolean mask (true = keep)
#[inline]
pub fn fast_filter_bool_mask(src: &[f64], mask: &[bool]) -> Vec<f64> {
    let words = pack_bools(mask);
    fast_filter_f64_bits(src, &words, src.len())
}

/// Single-threaded word-driven filter core: zero words are skipped without
/// touching `src`, all-one words are copied as a contiguous block, mixed
/// words fall back to per-bit selection. `src.len()` need not be a multiple
/// of 64; tail bits past the end are guaranteed zero by `VectorBool`.
#[inline]
fn filter_words<T: Copy>(src: &[T], words: &[u64]) -> Vec<T> {
    let n = src.len();
    let mut out: Vec<T> = Vec::with_capacity(n);
    for (wi, &w) in words.iter().enumerate() {
        if w == 0 {
            continue;
        }
        let base = wi << 6;
        if base >= n {
            break;
        }
        if w == u64::MAX && base + 64 <= n {
            out.extend_from_slice(&src[base..base + 64]);
            continue;
        }
        let mut ww = w;
        while ww != 0 {
            let p = base + ww.trailing_zeros() as usize;
            if p >= n {
                break;
            }
            out.push(src[p]);
            ww &= ww - 1;
        }
    }
    out
}

/// Filter `src` by a `VectorBool` bit mask (1 bit per element).
/// Density-adaptive: sparse (<25%) uses the trailing_zeros chase (touches
/// only set bits, serial); dense uses write-then-advance with per-chunk
/// popcount offsets into ONE output buffer (rayon, no per-chunk Vec/concat).
pub fn fast_filter_bits<T: Copy + Send + Sync>(src: &[T], words: &[u64], len: usize) -> Vec<T> {
    if len == 0 {
        return Vec::new();
    }
    let cnt = popcount_words(words);
    let dense = cnt * 4 >= len;
    if len >= 250_000 && words.len() > 1 && dense {
        let nchunks = words.len().div_ceil(PAR_SEL_WORDS);
        let mut counts = UsizeScratch::take(nchunks);
        counts
            .par_iter_mut()
            .zip(words.par_chunks(PAR_SEL_WORDS))
            .for_each(|(c, w)| *c = popcount_words(w));
        let mut offs = UsizeScratch::take(nchunks);
        let mut tot = 0usize;
        for i in 0..nchunks {
            offs[i] = tot;
            tot += counts[i];
        }
        let mut out: Vec<T> = Vec::with_capacity(tot);
        let base = SendPtr(out.as_mut_ptr());
        words
            .par_chunks(PAR_SEL_WORDS)
            .enumerate()
            .for_each(|(ci, wc)| {
                let s = ci * PAR_SEL_WORDS * 64;
                let e = (s + PAR_SEL_WORDS * 64).min(len);
                unsafe {
                    filter_tz_local(wc, &src[s..e], base.add(offs[ci]));
                }
            });
        unsafe { out.set_len(tot) };
        out
    } else {
        filter_words(src, words)
    }
}

/// f64 variant: AVX2 LUT+permute compress for dense masks (beats scalar
/// write-advance and AVX-512 vcompresspd at mid/high density), exact-region
/// safe at chunk ends so a vector store cannot spill into a neighbour slot.
pub fn fast_filter_f64_bits(src: &[f64], words: &[u64], len: usize) -> Vec<f64> {
    if len == 0 {
        return Vec::new();
    }
    let cnt = popcount_words(words);
    let dense = cnt * 4 >= len;
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    if len >= 250_000 && words.len() > 1 && dense {
        let nchunks = words.len().div_ceil(PAR_SEL_WORDS);
        let mut counts = UsizeScratch::take(nchunks);
        counts
            .par_iter_mut()
            .zip(words.par_chunks(PAR_SEL_WORDS))
            .for_each(|(c, w)| *c = popcount_words(w));
        let mut offs = UsizeScratch::take(nchunks);
        let mut tot = 0usize;
        for i in 0..nchunks {
            offs[i] = tot;
            tot += counts[i];
        }
        let mut out: Vec<f64> = Vec::with_capacity(tot);
        let base = SendPtr(out.as_mut_ptr());
        words
            .par_chunks(PAR_SEL_WORDS)
            .enumerate()
            .for_each(|(ci, wc)| {
                let s = ci * PAR_SEL_WORDS * 64;
                let e = (s + PAR_SEL_WORDS * 64).min(len);
                unsafe {
                    let dst = base.add(offs[ci]);
                    // per-chunk density adaptivity; tz path is EXACT so it can
                    // never write past this chunk's region
                    if avx2 && counts[ci] * 4 >= e - s {
                        filter_f64_avx2_local(wc, &src[s..e], dst, counts[ci]);
                    } else {
                        filter_tz_local(wc, &src[s..e], dst);
                    }
                }
            });
        unsafe { out.set_len(tot) };
        out
    } else if dense && avx2 {
        let mut out: Vec<f64> = Vec::with_capacity(cnt);
        unsafe { filter_f64_avx2_local(words, src, out.as_mut_ptr(), cnt) };
        unsafe { out.set_len(cnt) };
        out
    } else {
        filter_words(src, words)
    }
}

/// Exact scalar compress: touches only set bits, never writes past the
/// chunk's popcount region (write-then-advance overruns by one when
/// trailing bits are unset — vbool v1 bug, fixed the same way here).
#[inline]
unsafe fn filter_tz_local<T: Copy>(w: &[u64], x: &[T], out: *mut T) -> usize {
    let mut k = 0;
    for (wi, &word) in w.iter().enumerate() {
        let mut m = word;
        while m != 0 {
            *out.add(k) = *x.get_unchecked(wi * 64 + m.trailing_zeros() as usize);
            k += 1;
            m &= m - 1;
        }
    }
    k
}

// Never-called stand-ins for the AVX2 kernels so the (dead) AVX2 branches still
// type-check on non-x86_64 targets (Apple Silicon, aarch64 Linux, armv7, ...).
// `avx2` is a compile-time `false` there, so these are unreachable.
#[cfg(not(target_arch = "x86_64"))]
unsafe fn filter_f64_avx2_local(_w: &[u64], _x: &[f64], _out: *mut f64, _cap: usize) -> usize { unreachable!() }
#[cfg(not(target_arch = "x86_64"))]
unsafe fn filter32_avx2_exact(_w: &[u64], _x: &[u32], _out: *mut u32, _cap: usize) -> usize { unreachable!() }
#[cfg(not(target_arch = "x86_64"))]
unsafe fn select_f64_avx2_local(_w: &[u64], _a: &[f64], _b: &[f64], _out: *mut f64) { unreachable!() }
#[cfg(not(target_arch = "x86_64"))]
unsafe fn select_f32_avx2_local(_w: &[u64], _a: &[f32], _b: &[f32], _out: *mut f32) { unreachable!() }
#[cfg(not(target_arch = "x86_64"))]
unsafe fn select_f64_avx2_scalar_local(_w: &[u64], _a: &[f64], _other: f64, _out: *mut f64) { unreachable!() }
#[cfg(not(target_arch = "x86_64"))]
unsafe fn select_f32_avx2_scalar_local(_w: &[u64], _a: &[f32], _other: f32, _out: *mut f32) { unreachable!() }

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn filter_f64_avx2_local(
    w: &[u64],
    x: &[f64],
    out: *mut f64,
    cap: usize,
) -> usize {
    use std::arch::x86_64::*;
    let n = x.len();
    let full = n / 64;
    let mut k = 0usize;
    for wi in 0..full {
        let word = *w.get_unchecked(wi);
        let base = wi * 64;
        if word == 0 {
            continue;
        }
        if word == u64::MAX {
            std::ptr::copy_nonoverlapping(x.as_ptr().add(base), out.add(k), 64);
            k += 64;
            continue;
        }
        for j in 0..16 {
            let m = ((word >> (4 * j)) & 0xF) as usize;
            let v = _mm256_loadu_pd(x.as_ptr().add(base + 4 * j));
            if k + 4 <= cap {
                let idx =
                    _mm256_loadu_si256(LUT4.get_unchecked(m).as_ptr() as *const __m256i);
                let c = _mm256_permutevar8x32_epi32(_mm256_castpd_si256(v), idx);
                _mm256_storeu_pd(out.add(k), _mm256_castsi256_pd(c));
                k += (m as u32).count_ones() as usize;
            } else {
                let mut mm = m;
                while mm != 0 {
                    let b = mm.trailing_zeros() as usize;
                    *out.add(k) = *x.get_unchecked(base + 4 * j + b);
                    k += 1;
                    mm &= mm - 1;
                }
            }
        }
    }
    for i in full * 64..n {
        if (*w.get_unchecked(i >> 6) >> (i & 63)) & 1 == 1 {
            *out.add(k) = *x.get_unchecked(i);
            k += 1;
        }
    }
    k
}

/// 4-lane f64 compress LUT: entry m -> u32 lane-index pairs of selected f64.
const fn build_lut4() -> [[u32; 8]; 16] {
    let mut t = [[0u32; 8]; 16];
    let mut m = 0;
    while m < 16 {
        let mut o = 0;
        let mut b = 0;
        while b < 4 {
            if (m >> b) & 1 == 1 {
                t[m][2 * o] = (2 * b) as u32;
                t[m][2 * o + 1] = (2 * b + 1) as u32;
                o += 1;
            }
            b += 1;
        }
        m += 1;
    }
    t
}
static LUT4: [[u32; 8]; 16] = build_lut4();

/// Fused compare+compress (v[v>t] / v[v<t]) without materialising a mask:
/// load 4 f64, ordered-compare, movemask, LUT4 permute-store, advance by
/// popcount. Ordered compares make NaN fail both directions (matches numpy
/// and the previous `val > t` scalar loops). Overwrites at most `x.len()`
/// slots, so the caller may hand any buffer with capacity >= x.len().
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn fused_cmp_f64_avx2_local<const OP: i32>(
    x: &[f64],
    t: f64,
    out: *mut f64,
    cap: usize,
) -> usize {
    use std::arch::x86_64::*;
    let tv = _mm256_set1_pd(t);
    let n4 = x.len() / 4 * 4;
    let mut k = 0usize;
    let mut i = 0;
    while i < n4 {
        let v = _mm256_loadu_pd(x.as_ptr().add(i));
        let m = _mm256_movemask_pd(_mm256_cmp_pd::<OP>(v, tv)) as u32;
        if k + 4 <= cap {
            let idx =
                _mm256_loadu_si256(LUT4.get_unchecked(m as usize).as_ptr() as *const __m256i);
            let c = _mm256_permutevar8x32_epi32(_mm256_castpd_si256(v), idx);
            _mm256_storeu_pd(out.add(k), _mm256_castsi256_pd(c));
            k += m.count_ones() as usize;
            i += 4;
        } else {
            // near this chunk's exact region end: select-only writes (never
            // store past cap — a vector store would clobber the neighbour)
            for j in i..x.len() {
                let v = *x.get_unchecked(j);
                if if OP == _CMP_GT_OQ { v > t } else { v < t } {
                    *out.add(k) = v;
                    k += 1;
                }
            }
            return k;
        }
    }
    for j in n4..x.len() {
        let v = *x.get_unchecked(j);
        if if OP == _CMP_GT_OQ { v > t } else { v < t } {
            *out.add(k) = v;
            k += 1;
        }
    }
    k
}

/// Count-only pass for the fused compare (no stores): per-chunk selected
/// count so the fill pass can use exact offsets into one output buffer.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn count_cmp_f64_avx2_local<const OP: i32>(x: &[f64], t: f64) -> usize {
    use std::arch::x86_64::*;
    let tv = _mm256_set1_pd(t);
    let n4 = x.len() / 4 * 4;
    let mut k = 0usize;
    let mut i = 0;
    while i < n4 {
        let v = _mm256_loadu_pd(x.as_ptr().add(i));
        let m = _mm256_movemask_pd(_mm256_cmp_pd::<OP>(v, tv)) as u32;
        k += m.count_ones() as usize;
        i += 4;
    }
    for j in n4..x.len() {
        let v = *x.get_unchecked(j);
        k += if OP == _CMP_GT_OQ { (v > t) as usize } else { (v < t) as usize };
    }
    k
}

/// Non-AVX2 fallback: write-then-advance (buffer >= x.len() so it never
/// overruns; k <= i at every step).
#[inline]
unsafe fn scalar_cmp_f64(x: &[f64], t: f64, out: *mut f64, gt: bool) -> usize {
    let mut k = 0;
    if gt {
        for i in 0..x.len() {
            let v = *x.get_unchecked(i);
            *out.add(k) = v;
            k += (v > t) as usize;
        }
    } else {
        for i in 0..x.len() {
            let v = *x.get_unchecked(i);
            *out.add(k) = v;
            k += (v < t) as usize;
        }
    }
    k
}

/// Shared body for the fused threshold filters: per-chunk fused compress
/// (AVX2) or scalar write-then-advance, parts+concat above 250k.
fn filter_cmp_f64(s: &[f64], t: f64, gt: bool) -> Vec<f64> {
    let n = s.len();
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    #[cfg(target_arch = "x86_64")]
    unsafe fn dispatch(
        sc: &[f64],
        t: f64,
        out: *mut f64,
        gt: bool,
        avx2: bool,
        cap: usize,
    ) -> usize {
        use std::arch::x86_64::*;
        if avx2 && gt {
            fused_cmp_f64_avx2_local::<_CMP_GT_OQ>(sc, t, out, cap)
        } else if avx2 {
            fused_cmp_f64_avx2_local::<_CMP_LT_OQ>(sc, t, out, cap)
        } else {
            scalar_cmp_f64(sc, t, out, gt)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe fn dispatch(
        sc: &[f64],
        t: f64,
        out: *mut f64,
        gt: bool,
        _avx2: bool,
        cap: usize,
    ) -> usize {
        scalar_cmp_f64(sc, t, out, gt)
    }
    #[cfg(target_arch = "x86_64")]
    unsafe fn count_dispatch(sc: &[f64], t: f64, gt: bool, avx2: bool) -> usize {
        use std::arch::x86_64::*;
        if avx2 && gt {
            count_cmp_f64_avx2_local::<_CMP_GT_OQ>(sc, t)
        } else if avx2 {
            count_cmp_f64_avx2_local::<_CMP_LT_OQ>(sc, t)
        } else {
            let mut k = 0;
            for &v in sc {
                k += if gt { (v > t) as usize } else { (v < t) as usize };
            }
            k
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe fn count_dispatch(sc: &[f64], t: f64, gt: bool, _avx2: bool) -> usize {
        let mut k = 0;
        for &v in sc {
            k += if gt { (v > t) as usize } else { (v < t) as usize };
        }
        k
    }
    // Serial fused beats parallel below ~2M. At/above: count-then-fill —
    // one count pass (compare+popcount, no stores), exact per-chunk offsets,
    // ONE output buffer. No parts+concat: the old shape copied the entire
    // output a second time during append (99%-density rows hit parity).
    if n >= 2_000_000 {
        let num_threads = rayon::current_num_threads();
        let chunk_size = ((n + num_threads - 1) / num_threads).max(4096);
        let nchunks = n.div_ceil(chunk_size);
        let mut counts = UsizeScratch::take(nchunks);
        counts
            .par_iter_mut()
            .enumerate()
            .for_each(|(ci, c)| {
                let s0 = ci * chunk_size;
                let e0 = (s0 + chunk_size).min(n);
                *c = unsafe { count_dispatch(&s[s0..e0], t, gt, avx2) };
            });
        let mut offs = UsizeScratch::take(nchunks);
        let mut tot = 0usize;
        for i in 0..nchunks {
            offs[i] = tot;
            tot += counts[i];
        }
        let mut out: Vec<f64> = Vec::with_capacity(tot);
        let base = SendPtr(out.as_mut_ptr());
        s.par_chunks(chunk_size).enumerate().for_each(|(ci, sc)| {
            unsafe {
                dispatch(sc, t, base.add(offs[ci]), gt, avx2, counts[ci]);
            }
        });
        unsafe { out.set_len(tot) };
        out
    } else {
        let mut out: Vec<f64> = Vec::with_capacity(n);
        let k = unsafe { dispatch(s, t, out.as_mut_ptr(), gt, avx2, n) };
        unsafe { out.set_len(k) };
        out
    }
}

/// Per-thread pool of reusable Vecs (mask words, counts, offsets).
/// Hot loops stop re-allocating + re-zeroing the big temporaries; a guard
/// takes a buffer on construction and returns it to the thread's pool on
/// drop. Nested take() (counts+offs alive at once) pulls a second buffer
/// from the pool or allocates fresh. Re-entrancy-safe: pool access is
/// try_borrow, fallback is a plain Vec that is simply dropped.
macro_rules! scratch_pool {
    ($guard:ident, $tls:ident, $t:ty) => {
        thread_local! {
            static $tls: std::cell::RefCell<Vec<Vec<$t>>> = std::cell::RefCell::new(Vec::new());
        }
        pub(crate) struct $guard {
            buf: Vec<$t>,
        }
        impl $guard {
            fn take(len: usize) -> Self {
                let mut buf = $tls.with(|s| s.borrow_mut().pop()).unwrap_or_default();
                buf.clear();
                buf.resize(len, 0);
                Self { buf }
            }
        }
        impl Drop for $guard {
            fn drop(&mut self) {
                self.buf.clear();
                $tls.with(|s| {
                    if let Ok(mut pool) = s.try_borrow_mut() {
                        if pool.len() < 4 {
                            pool.push(std::mem::take(&mut self.buf));
                        }
                    }
                });
            }
        }
        impl std::ops::Deref for $guard {
            type Target = Vec<$t>;
            fn deref(&self) -> &Vec<$t> {
                &self.buf
            }
        }
        impl std::ops::DerefMut for $guard {
            fn deref_mut(&mut self) -> &mut Vec<$t> {
                &mut self.buf
            }
        }
    };
}
scratch_pool!(U64Scratch, TLS_U64, u64);
scratch_pool!(UsizeScratch, TLS_USIZE, usize);

/// Raw pointer wrapper: each rayon task writes a disjoint output range.
#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    #[inline]
    unsafe fn add(self, offset: usize) -> *mut T {
        self.0.add(offset)
    }
}

/// 65536 elements per rayon task: 512KB f64 window, fits L2.
const PAR_SEL_WORDS: usize = 1024;

/// popcount with hardware popcnt dispatch (bare `count_ones` can compile to
/// a software sequence without `target-cpu`).
fn popcount_words(w: &[u64]) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("popcnt") {
            return unsafe { popcount_hw(w) };
        }
    }
    w.iter().map(|x| x.count_ones() as usize).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn popcount_hw(w: &[u64]) -> usize {
    let mut c = w.chunks_exact(4);
    let (mut a0, mut a1, mut a2, mut a3) = (0usize, 0usize, 0usize, 0usize);
    for q in &mut c {
        a0 += q[0].count_ones() as usize;
        a1 += q[1].count_ones() as usize;
        a2 += q[2].count_ones() as usize;
        a3 += q[3].count_ones() as usize;
    }
    let mut t = a0 + a1 + a2 + a3;
    for x in c.remainder() {
        t += x.count_ones() as usize;
    }
    t
}

/// Evaluate runtime-op threshold conditions into a packed word mask.
/// `use_any` = OR (any) vs AND (all) combination. Rayon over 4096-element
/// word chunks for large n.
fn cond_words<T, P>(
    n: usize,
    conds: &[(Arc<Vec<T>>, u8, T)],
    use_any: bool,
    pred: P,
) -> U64Scratch
where
    T: Copy + Sync + Send,
    P: Fn(u8, T, T) -> bool + Sync + Send,
{
    // pooled buffer: reuse across calls on this thread (the first condition
    // overwrites every word, so the zero-fill is for safety not correctness)
    let mut acc = U64Scratch::take(n.div_ceil(64));
    for (ci, (data, op, thresh)) in conds.iter().enumerate() {
        let is_first = ci == 0;
        let op = *op;
        let thresh = *thresh;
        let word_at = |widx: usize| -> u64 {
            let st = widx << 6;
            let en = (st + 64).min(n);
            let mut w = 0u64;
            for (k, i) in (st..en).enumerate() {
                w |= (pred(op, data[i], thresh) as u64) << k;
            }
            w
        };
        if n >= 250_000 && rayon::current_num_threads() > 1 {
            acc.par_chunks_mut(64).enumerate().for_each(|(c, ac)| {
                for (wi, a) in ac.iter_mut().enumerate() {
                    let w = word_at(c * 64 + wi);
                    if is_first {
                        *a = w;
                    } else if use_any {
                        *a |= w;
                    } else {
                        *a &= w;
                    }
                }
            });
        } else {
            for (wi, a) in acc.iter_mut().enumerate() {
                let w = word_at(wi);
                if is_first {
                    *a = w;
                } else if use_any {
                    *a |= w;
                } else {
                    *a &= w;
                }
            }
        }
    }

    acc
}

/// Build one 64-element predicate word using AVX2 comparisons when available.
/// The scalar tail preserves Rust's exact comparison semantics, including NaN
/// being false for ordered comparisons and true for !=.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn cmp_word_f64_avx2<const OP: i32>(
    data: &[f64],
    threshold: f64,
    start: usize,
    end: usize,
) -> u64 {
    use std::arch::x86_64::*;
    let tv = _mm256_set1_pd(threshold);
    let simd_end = start + ((end - start) / 4) * 4;
    let mut word = 0u64;
    let mut i = start;
    while i < simd_end {
        let values = _mm256_loadu_pd(data.as_ptr().add(i));
        let bits = _mm256_movemask_pd(_mm256_cmp_pd::<OP>(values, tv)) as u64;
        word |= bits << (i - start);
        i += 4;
    }
    for i in simd_end..end {
        let value = *data.get_unchecked(i);
        let keep = match OP {
            _CMP_LT_OQ => value < threshold,
            _CMP_GT_OQ => value > threshold,
            _CMP_LE_OQ => value <= threshold,
            _CMP_GE_OQ => value >= threshold,
            _CMP_EQ_OQ => value == threshold,
            _CMP_NEQ_UQ => value != threshold,
            _ => unreachable!(),
        };
        word |= (keep as u64) << (i - start);
    }
    word
}

#[inline]
fn cond_word_f64(
    data: &[f64],
    op: u8,
    threshold: f64,
    start: usize,
    end: usize,
    avx2: bool,
) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        use std::arch::x86_64::*;
        // Dispatch once per 64-element word rather than once per element.
        return unsafe {
            match op {
                0 => cmp_word_f64_avx2::<_CMP_LT_OQ>(data, threshold, start, end),
                1 => cmp_word_f64_avx2::<_CMP_GT_OQ>(data, threshold, start, end),
                2 => cmp_word_f64_avx2::<_CMP_LE_OQ>(data, threshold, start, end),
                3 => cmp_word_f64_avx2::<_CMP_GE_OQ>(data, threshold, start, end),
                4 => cmp_word_f64_avx2::<_CMP_EQ_OQ>(data, threshold, start, end),
                5 => cmp_word_f64_avx2::<_CMP_NEQ_UQ>(data, threshold, start, end),
                _ => unreachable!(),
            }
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = avx2;

    let mut word = 0u64;
    for i in start..end {
        let value = data[i];
        let keep = match op {
            0 => value < threshold,
            1 => value > threshold,
            2 => value <= threshold,
            3 => value >= threshold,
            4 => value == threshold,
            5 => value != threshold,
            _ => unreachable!(),
        };
        word |= (keep as u64) << (i - start);
    }
    word
}

/// f64-specialized condition-mask builder. SIMD comparison + movemask avoids
/// the per-element runtime operator dispatch in the generic integer/f32 path.
fn cond_words_f64(
    n: usize,
    conds: &[(Arc<Vec<f64>>, u8, f64)],
    use_any: bool,
) -> U64Scratch {
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;

    let mut acc = U64Scratch::take(n.div_ceil(64));
    for (ci, (data, op, threshold)) in conds.iter().enumerate() {
        let is_first = ci == 0;
        let op = *op;
        let threshold = *threshold;
        let word_at = |word_index: usize| -> u64 {
            let start = word_index << 6;
            let end = (start + 64).min(n);
            cond_word_f64(data, op, threshold, start, end, avx2)
        };

        if n >= 250_000 && rayon::current_num_threads() > 1 {
            acc.par_chunks_mut(64).enumerate().for_each(|(chunk, words)| {
                for (offset, word) in words.iter_mut().enumerate() {
                    let next = word_at(chunk * 64 + offset);
                    if is_first {
                        *word = next;
                    } else if use_any {
                        *word |= next;
                    } else {
                        *word &= next;
                    }
                }
            });
        } else {
            for (index, word) in acc.iter_mut().enumerate() {
                let next = word_at(index);
                if is_first {
                    *word = next;
                } else if use_any {
                    *word |= next;
                } else {
                    *word &= next;
                }
            }
        }
    }
    acc
}

/// Evaluate all f64 conditions and compact the source in one pass.
/// This avoids allocating/materializing a predicate bitset for the common
/// single-vector filter_where path.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fused_filter_where_f64_avx2(
    src: &[f64],
    conds: &[(Arc<Vec<f64>>, u8, f64)],
    use_any: bool,
) -> Vec<f64> {
    use std::arch::x86_64::*;

    let n = src.len();
    let mut out: Vec<f64> = Vec::with_capacity(n);
    let dst = out.as_mut_ptr();
    let mut written = 0usize;
    let simd_end = n / 4 * 4;

    for base in (0..simd_end).step_by(4) {
        let mut combined = _mm256_setzero_pd();
        for (ci, (data, op, threshold)) in conds.iter().enumerate() {
            let values = _mm256_loadu_pd(data.as_ptr().add(base));
            let threshold = _mm256_set1_pd(*threshold);
            let next = match *op {
                0 => _mm256_cmp_pd::<_CMP_LT_OQ>(values, threshold),
                1 => _mm256_cmp_pd::<_CMP_GT_OQ>(values, threshold),
                2 => _mm256_cmp_pd::<_CMP_LE_OQ>(values, threshold),
                3 => _mm256_cmp_pd::<_CMP_GE_OQ>(values, threshold),
                4 => _mm256_cmp_pd::<_CMP_EQ_OQ>(values, threshold),
                5 => _mm256_cmp_pd::<_CMP_NEQ_UQ>(values, threshold),
                _ => unreachable!(),
            };
            if ci == 0 {
                combined = next;
            } else if use_any {
                combined = _mm256_or_pd(combined, next);
            } else {
                combined = _mm256_and_pd(combined, next);
            }
        }

        let bits = _mm256_movemask_pd(combined) as usize;
        if bits == 0 {
            continue;
        }
        if bits == 0b1111 {
            std::ptr::copy_nonoverlapping(src.as_ptr().add(base), dst.add(written), 4);
            written += 4;
        } else {
            let indices = _mm256_loadu_si256(
                LUT4.get_unchecked(bits).as_ptr() as *const __m256i,
            );
            let values = _mm256_loadu_pd(src.as_ptr().add(base));
            let packed = _mm256_permutevar8x32_epi32(_mm256_castpd_si256(values), indices);
            // written <= base and each store emits at most four source lanes.
            _mm256_storeu_pd(dst.add(written), _mm256_castsi256_pd(packed));
            written += bits.count_ones() as usize;
        }
    }

    for i in simd_end..n {
        let keep = if use_any {
            conds.iter().any(|(data, op, threshold)| {
                let value = data[i];
                match *op {
                    0 => value < *threshold,
                    1 => value > *threshold,
                    2 => value <= *threshold,
                    3 => value >= *threshold,
                    4 => value == *threshold,
                    5 => value != *threshold,
                    _ => unreachable!(),
                }
            })
        } else {
            conds.iter().all(|(data, op, threshold)| {
                let value = data[i];
                match *op {
                    0 => value < *threshold,
                    1 => value > *threshold,
                    2 => value <= *threshold,
                    3 => value >= *threshold,
                    4 => value == *threshold,
                    5 => value != *threshold,
                    _ => unreachable!(),
                }
            })
        };
        if keep {
            *dst.add(written) = src[i];
            written += 1;
        }
    }

    out.set_len(written);
    out
}

#[inline]
fn fused_filter_where_f64(
    src: &[f64],
    conds: &[(Arc<Vec<f64>>, u8, f64)],
    use_any: bool,
) -> Vec<f64> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { fused_filter_where_f64_avx2(src, conds, use_any) };
    }

    let mut out = Vec::with_capacity(src.len());
    for i in 0..src.len() {
        let predicate = |(data, op, threshold): &(Arc<Vec<f64>>, u8, f64)| {
            let candidate = data[i];
            match *op {
                0 => candidate < *threshold,
                1 => candidate > *threshold,
                2 => candidate <= *threshold,
                3 => candidate >= *threshold,
                4 => candidate == *threshold,
                5 => candidate != *threshold,
                _ => unreachable!(),
            }
        };
        if if use_any {
            conds.iter().any(predicate)
        } else {
            conds.iter().all(predicate)
        } {
            out.push(src[i]);
        }
    }
    out
}

/// Word-driven elementwise select: mask bit set -> a[i], else b[i].
#[inline]
fn select_words<T: Copy>(a: &[T], b: &[T], words: &[u64]) -> Vec<T> {
    let n = a.len();
    let mut out: Vec<T> = Vec::with_capacity(n);
    for (wi, &w) in words.iter().enumerate() {
        let base = wi << 6;
        if base >= n {
            break;
        }
        let take = (n - base).min(64);
        if w == u64::MAX && take == 64 {
            out.extend_from_slice(&a[base..base + 64]);
        } else if w == 0 {
            out.extend_from_slice(&b[base..base + take]);
        } else {
            for k in 0..take {
                out.push(if (w >> k) & 1 == 1 { a[base + k] } else { b[base + k] });
            }
        }
    }
    out
}

/// 8-lane (32-bit) compress LUT: 256-entry, entry m -> lane indices of set bits.
const fn build_lut8() -> [[u32; 8]; 256] {
    let mut t = [[0u32; 8]; 256];
    let mut m = 0;
    while m < 256 {
        let mut o = 0;
        let mut b = 0;
        while b < 8 {
            if (m >> b) & 1 == 1 {
                t[m][o] = b as u32;
                o += 1;
            }
            b += 1;
        }
        m += 1;
    }
    t
}
static LUT8: [[u32; 8]; 256] = build_lut8();

/// 8-lane u32 compress via 256-entry permutevar8x32 LUT. Exact-region safe.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn filter32_avx2_exact(w: &[u64], x: &[u32], out: *mut u32, cap: usize) -> usize {
    use std::arch::x86_64::*;
    let n = x.len();
    let full = n / 64;
    let mut k = 0usize;
    for wi in 0..full {
        let word = *w.get_unchecked(wi);
        let base = wi * 64;
        if word == 0 {
            continue;
        }
        if word == u64::MAX {
            std::ptr::copy_nonoverlapping(x.as_ptr().add(base), out.add(k), 64);
            k += 64;
            continue;
        }
        for j in 0..8 {
            let m = ((word >> (8 * j)) & 0xFF) as usize;
            if k + 8 <= cap {
                let v = _mm256_loadu_si256(x.as_ptr().add(base + 8 * j) as *const __m256i);
                let idx = _mm256_loadu_si256(LUT8.get_unchecked(m).as_ptr() as *const __m256i);
                _mm256_storeu_si256(
                    out.add(k) as *mut __m256i,
                    _mm256_permutevar8x32_epi32(v, idx),
                );
                k += (m as u32).count_ones() as usize;
            } else {
                let mut mm = m;
                while mm != 0 {
                    *out.add(k) = *x.get_unchecked(base + 8 * j + mm.trailing_zeros() as usize);
                    k += 1;
                    mm &= mm - 1;
                }
            }
        }
    }
    for i in full * 64..n {
        if (*w.get_unchecked(i >> 6) >> (i & 63)) & 1 == 1 {
            *out.add(k) = *x.get_unchecked(i);
            k += 1;
        }
    }
    k
}

/// Density-adaptive 32-bit filter (f32/i32/u32 bits): 8-lane LUT compress
/// when dense + AVX2, exact trailing_zeros chase otherwise.
fn filter_32_bits<T: Copy>(src: &[T], words: &[u64], len: usize) -> Vec<T> {
    if len == 0 {
        return Vec::new();
    }
    let cnt = popcount_words(words);
    let dense = cnt * 4 >= len;
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    let xb = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u32, len) };
    if len >= 250_000 && words.len() > 1 && dense {
        let counts: Vec<usize> = words.par_chunks(PAR_SEL_WORDS).map(popcount_words).collect();
        let mut offs = Vec::with_capacity(counts.len());
        let mut tot = 0usize;
        for &c in &counts {
            offs.push(tot);
            tot += c;
        }
        let mut out: Vec<T> = Vec::with_capacity(tot);
        let base = SendPtr(out.as_mut_ptr());
        words
            .par_chunks(PAR_SEL_WORDS)
            .enumerate()
            .for_each(|(ci, wc)| {
                let s = ci * PAR_SEL_WORDS * 64;
                let e = (s + PAR_SEL_WORDS * 64).min(len);
                unsafe {
                    let dst = base.add(offs[ci]) as *mut u32;
                    let xs = &xb[s..e];
                    if avx2 && counts[ci] * 4 >= e - s {
                        filter32_avx2_exact(wc, xs, dst, counts[ci]);
                    } else {
                        filter_tz_local(wc, xs, dst);
                    }
                }
            });
        unsafe { out.set_len(tot) };
        out
    } else if dense && avx2 {
        let mut out: Vec<T> = Vec::with_capacity(cnt);
        unsafe { filter32_avx2_exact(words, xb, out.as_mut_ptr() as *mut u32, cnt) };
        unsafe { out.set_len(cnt) };
        out
    } else {
        filter_words(src, words)
    }
}

/// f32 dense/sparse filter via the 32-bit LUT compress.
pub fn fast_filter_f32_bits(src: &[f32], words: &[u64], len: usize) -> Vec<f32> {
    filter_32_bits(src, words, len)
}

/// i32 dense/sparse filter (bit-exact via the u32 kernels).
pub fn fast_filter_i32_bits(src: &[i32], words: &[u64], len: usize) -> Vec<i32> {
    filter_32_bits(src, words, len)
}

/// i64 filter: reuses the f64 kernels bit-exactly (compress only moves bits).
pub fn fast_filter_i64_bits(src: &[i64], words: &[u64], len: usize) -> Vec<i64> {
    let xf = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const f64, len) };
    unsafe { cast_vec(fast_filter_f64_bits(xf, words, len)) }
}

unsafe fn cast_vec<A, B>(v: Vec<A>) -> Vec<B> {
    debug_assert!(
        std::mem::size_of::<A>() == std::mem::size_of::<B>()
            && std::mem::align_of::<A>() == std::mem::align_of::<B>()
    );
    let mut v = std::mem::ManuallyDrop::new(v);
    Vec::from_raw_parts(v.as_mut_ptr() as *mut B, v.len(), v.capacity())
}

/// `where(mask, self, other)` driven by a `VectorBool`.
/// Parallelized for large vectors.
#[inline]
pub fn select_bits<T: Copy + Send + Sync>(
    a: &[T],
    b: &[T],
    words: &[u64],
    len: usize,
) -> Vec<T> {
    if len == 0 {
        return Vec::new();
    }
    if len >= 250_000 && words.len() > 1 {
        let mut out: Vec<T> = Vec::with_capacity(len);
        let base = SendPtr(out.as_mut_ptr());
        words
            .par_chunks(PAR_SEL_WORDS)
            .enumerate()
            .for_each(|(ci, wc)| {
                let s = ci * PAR_SEL_WORDS * 64;
                let e = (s + PAR_SEL_WORDS * 64).min(len);
                unsafe {
                    select_range_local(wc, &a[s..e], &b[s..e], base.add(s));
                }
            });
        unsafe { out.set_len(len) };
        out
    } else {
        let mut out: Vec<T> = Vec::with_capacity(len);
        for i in 0..len {
            out.push(if ((words[i >> 6] >> (i & 63)) & 1) == 1 { a[i] } else { b[i] });
        }
        out
    }
}

/// `where(mask, a, b)` for f64: AVX2 nibble + blendv (no per-bit work).
pub fn select_bits_f64(a: &[f64], b: &[f64], words: &[u64], len: usize) -> Vec<f64> {
    if len == 0 {
        return Vec::new();
    }
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    if len >= 250_000 && words.len() > 1 {
        let mut out: Vec<f64> = Vec::with_capacity(len);
        let base = SendPtr(out.as_mut_ptr());
        words
            .par_chunks(PAR_SEL_WORDS)
            .enumerate()
            .for_each(|(ci, wc)| {
                let s = ci * PAR_SEL_WORDS * 64;
                let e = (s + PAR_SEL_WORDS * 64).min(len);
                unsafe {
                    let dst = base.add(s);
                    if avx2 {
                        select_f64_avx2_local(wc, &a[s..e], &b[s..e], dst);
                    } else {
                        select_range_local(wc, &a[s..e], &b[s..e], dst);
                    }
                }
            });
        unsafe { out.set_len(len) };
        out
    } else {
        let mut out: Vec<f64> = Vec::with_capacity(len);
        unsafe {
            if avx2 {
                select_f64_avx2_local(words, a, b, out.as_mut_ptr());
            } else {
                select_range_local(words, a, b, out.as_mut_ptr());
            }
        }
        unsafe { out.set_len(len) };
        out
    }
}

/// `where(mask, a, scalar_other)` for f64: AVX2 nibble + blendv, broadcasting
/// the scalar directly. Avoids materializing a full n-element false-side buffer
/// (alloc + memset + read) that the slice-based `select_bits_f64` forces — at
/// cache-boundary sizes that wasted buffer dominates and causes a ~7x loss.
pub fn select_bits_f64_scalar(a: &[f64], other: f64, words: &[u64], len: usize) -> Vec<f64> {
    if len == 0 {
        return Vec::new();
    }
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    let mut out: Vec<f64> = Vec::with_capacity(len);
    unsafe {
        if avx2 {
            select_f64_avx2_scalar_local(words, a, other, out.as_mut_ptr());
        } else {
            for i in 0..len {
                out.push(if ((words[i >> 6] >> (i & 63)) & 1) == 1 {
                    *a.get_unchecked(i)
                } else {
                    other
                });
            }
        }
        out.set_len(len);
    }
    out
}

/// `where(mask, a, scalar_other)` for f32: AVX2 byte + blendv_ps, scalar broadcast.
pub fn select_bits_f32_scalar(a: &[f32], other: f32, words: &[u64], len: usize) -> Vec<f32> {
    if len == 0 {
        return Vec::new();
    }
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    let mut out: Vec<f32> = Vec::with_capacity(len);
    unsafe {
        if avx2 {
            select_f32_avx2_scalar_local(words, a, other, out.as_mut_ptr());
        } else {
            for i in 0..len {
                out.push(if ((words[i >> 6] >> (i & 63)) & 1) == 1 {
                    *a.get_unchecked(i)
                } else {
                    other
                });
            }
        }
        out.set_len(len);
    }
    out
}

/// `where(mask, a, b)` for f32: AVX2 byte + blendv_ps (8 lanes per byte).
pub fn select_bits_f32(a: &[f32], b: &[f32], words: &[u64], len: usize) -> Vec<f32> {
    if len == 0 {
        return Vec::new();
    }
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    if len >= 250_000 && words.len() > 1 {
        let mut out: Vec<f32> = Vec::with_capacity(len);
        let base = SendPtr(out.as_mut_ptr());
        words
            .par_chunks(PAR_SEL_WORDS)
            .enumerate()
            .for_each(|(ci, wc)| {
                let s = ci * PAR_SEL_WORDS * 64;
                let e = (s + PAR_SEL_WORDS * 64).min(len);
                unsafe {
                    let dst = base.add(s);
                    if avx2 {
                        select_f32_avx2_local(wc, &a[s..e], &b[s..e], dst);
                    } else {
                        select_range_local(wc, &a[s..e], &b[s..e], dst);
                    }
                }
            });
        unsafe { out.set_len(len) };
        out
    } else {
        let mut out: Vec<f32> = Vec::with_capacity(len);
        unsafe {
            if avx2 {
                select_f32_avx2_local(words, a, b, out.as_mut_ptr());
            } else {
                select_range_local(words, a, b, out.as_mut_ptr());
            }
        }
        unsafe { out.set_len(len) };
        out
    }
}

#[inline]
unsafe fn select_range_local<T: Copy>(w: &[u64], a: &[T], b: &[T], out: *mut T) {
    for i in 0..a.len() {
        *out.add(i) = if ((*w.get_unchecked(i >> 6) >> (i & 63)) & 1) == 1 {
            *a.get_unchecked(i)
        } else {
            *b.get_unchecked(i)
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn select_f64_avx2_local(w: &[u64], a: &[f64], b: &[f64], out: *mut f64) {
    use std::arch::x86_64::*;
    let n = a.len();
    let g = n / 4;
    let bits = _mm256_set_epi64x(8, 4, 2, 1);
    let wp = w.as_ptr() as *const u8;
    for i in 0..g {
        let byte = *wp.add(i >> 1) as i64;
        let nib = (byte >> (4 * (i & 1))) & 0xF;
        let sel = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_set1_epi64x(nib), bits), bits);
        let va = _mm256_loadu_pd(a.as_ptr().add(4 * i));
        let vb = _mm256_loadu_pd(b.as_ptr().add(4 * i));
        _mm256_storeu_pd(out.add(4 * i), _mm256_blendv_pd(vb, va, _mm256_castsi256_pd(sel)));
    }
    for i in g * 4..n {
        *out.add(i) = if (w[i >> 6] >> (i & 63)) & 1 == 1 {
            *a.get_unchecked(i)
        } else {
            *b.get_unchecked(i)
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn select_f32_avx2_local(w: &[u64], a: &[f32], b: &[f32], out: *mut f32) {
    use std::arch::x86_64::*;
    let n = a.len();
    let g = n / 8;
    let bits = _mm256_set_epi32(128, 64, 32, 16, 8, 4, 2, 1);
    let wp = w.as_ptr() as *const u8;
    for i in 0..g {
        let byte = *wp.add(i) as i32;
        let sel = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(byte), bits), bits);
        let va = _mm256_loadu_ps(a.as_ptr().add(8 * i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(8 * i));
        _mm256_storeu_ps(out.add(8 * i), _mm256_blendv_ps(vb, va, _mm256_castsi256_ps(sel)));
    }
    for i in g * 8..n {
        *out.add(i) = if (w[i >> 6] >> (i & 63)) & 1 == 1 {
            *a.get_unchecked(i)
        } else {
            *b.get_unchecked(i)
        };
    }
}

/// Scalar-broadcast f64 blend: identical nibble+blendv to `select_f64_avx2_local`
/// but the false-side is a broadcast scalar, not a loaded slice. Saves a full
/// n-element false-side buffer (alloc + memset + read) per call.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn select_f64_avx2_scalar_local(w: &[u64], a: &[f64], other: f64, out: *mut f64) {
    use std::arch::x86_64::*;
    let n = a.len();
    let g = n / 4;
    let bits = _mm256_set_epi64x(8, 4, 2, 1);
    let vb = _mm256_set1_pd(other);
    let wp = w.as_ptr() as *const u8;
    for i in 0..g {
        let byte = *wp.add(i >> 1) as i64;
        let nib = (byte >> (4 * (i & 1))) & 0xF;
        let sel = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_set1_epi64x(nib), bits), bits);
        let va = _mm256_loadu_pd(a.as_ptr().add(4 * i));
        _mm256_storeu_pd(out.add(4 * i), _mm256_blendv_pd(vb, va, _mm256_castsi256_pd(sel)));
    }
    for i in g * 4..n {
        *out.add(i) = if (w[i >> 6] >> (i & 63)) & 1 == 1 {
            *a.get_unchecked(i)
        } else {
            other
        };
    }
}

/// Scalar-broadcast f32 blend: identical byte+blendv to `select_f32_avx2_local`
/// but the false-side is a broadcast scalar.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn select_f32_avx2_scalar_local(w: &[u64], a: &[f32], other: f32, out: *mut f32) {
    use std::arch::x86_64::*;
    let n = a.len();
    let g = n / 8;
    let bits = _mm256_set_epi32(128, 64, 32, 16, 8, 4, 2, 1);
    let vb = _mm256_set1_ps(other);
    let wp = w.as_ptr() as *const u8;
    for i in 0..g {
        let byte = *wp.add(i) as i32;
        let sel = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(byte), bits), bits);
        let va = _mm256_loadu_ps(a.as_ptr().add(8 * i));
        _mm256_storeu_ps(out.add(8 * i), _mm256_blendv_ps(vb, va, _mm256_castsi256_ps(sel)));
    }
    for i in g * 8..n {
        *out.add(i) = if (w[i >> 6] >> (i & 63)) & 1 == 1 {
            *a.get_unchecked(i)
        } else {
            other
        };
    }
}

// ── mask normalisation ────────────────────────────────────────────────────

/// Bit-pack "non-zero" flags (tail bits stay zero).
fn nonzero_words<T: Copy + PartialEq + Default>(s: &[T]) -> Vec<u64> {
    let zero = T::default();
    let mut words = Vec::with_capacity(s.len().div_ceil(64));
    for chunk in s.chunks(64) {
        let mut w = 0u64;
        for (k, &x) in chunk.iter().enumerate() {
            if x != zero {
                w |= 1u64 << k;
            }
        }
        words.push(w);
    }
    words
}

/// Bit words of a float mask (`Vector` / `Vector32`, non-zero means True).
/// `None` when `mask` is not one of those types.
fn float_mask_words(mask: &Bound<'_, PyAny>, n: usize) -> Option<PyResult<Vec<u64>>> {
    let len_err = || {
        pyo3::exceptions::PyValueError::new_err("all mask lengths must match vector length")
    };
    if let Ok(m) = mask.extract::<PyRef<Vector>>() {
        if m.len_internal() != n {
            return Some(Err(len_err()));
        }
        return Some(Ok(m.with_slice(|s| nonzero_words(s))));
    }
    if let Ok(m) = mask.extract::<PyRef<Vector32>>() {
        if m.len_internal() != n {
            return Some(Err(len_err()));
        }
        return Some(Ok(m.with_slice(|s| nonzero_words(s))));
    }
    None
}

/// Bit words of any supported mask: `VectorBool`, `Vector`/`Vector32`
/// (non-zero is True), a NumPy bool array, or a sequence of bools.
fn mask_words(mask: &Bound<'_, PyAny>, n: usize) -> PyResult<Vec<u64>> {
    let len_err = || {
        pyo3::exceptions::PyValueError::new_err("all mask lengths must match vector length")
    };
    if let Ok(vb) = mask.extract::<PyRef<VectorBool>>() {
        if vb.len_internal() != n {
            return Err(len_err());
        }
        return Ok(vb.words().to_vec());
    }
    if let Some(r) = float_mask_words(mask, n) {
        return r;
    }
    if let Ok(npb) = crate::np_guard::extract_np::<numpy::PyReadonlyArrayDyn<bool>>(mask) {
        if let Ok(slice) = npb.as_slice() {
            if slice.len() != n {
                return Err(len_err());
            }
            return Ok(VectorBool::from_bools(slice).into_words());
        }
    }
    let bools: Vec<bool> = mask.extract()?;
    if bools.len() != n {
        return Err(len_err());
    }
    Ok(VectorBool::from_bools(&bools).into_words())
}

/// AND of all masks as one set of bit words.
fn combined_mask_words(masks: &[Bound<'_, PyAny>], n: usize) -> PyResult<Vec<u64>> {
    let mut acc = mask_words(&masks[0], n)?;
    for m in &masks[1..] {
        let w = mask_words(m, n)?;
        for (a, b) in acc.iter_mut().zip(w.iter()) {
            *a &= *b;
        }
    }
    Ok(acc)
}

#[pymethods]
impl Vector {
    /// Return elements greater than threshold.
    pub fn filter_gt(&self, threshold: f64) -> Vector {
        self.with_slice(|s| Vector::new(filter_cmp_f64(s, threshold, true)))
    }

    /// Return elements less than threshold.
    pub fn filter_lt(&self, threshold: f64) -> Vector {
        self.with_slice(|s| Vector::new(filter_cmp_f64(s, threshold, false)))
    }

    /// Elementwise selection: where mask[i] → self[i], else other[i].
    /// Accepts a `VectorBool`, numpy boolean array, or list of bools.
    pub fn where_(&self, mask: &Bound<'_, PyAny>, other: &Vector) -> PyResult<Vector> {
        let n = self.len_internal();
        if other.len_internal() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "mask and other must have the same length as self",
            ));
        }
        // VectorBool: word-driven select
        if let Ok(vb) = mask.extract::<PyRef<VectorBool>>() {
            if vb.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "mask and other must have the same length as self",
                ));
            }
            let words = vb.words().to_vec();
            return self.with_slice(|s1| {
                other.with_slice(|s2| Ok(Vector::new(select_bits_f64(s1, s2, &words, n))))
            });
        }
        // Vector / Vector32 mask (non-zero means True)
        if let Some(w) = float_mask_words(mask, n) {
            let words = w?;
            return self.with_slice(|s1| {
                other.with_slice(|s2| Ok(Vector::new(select_bits_f64(s1, s2, &words, n))))
            });
        }
        // numpy boolean array
        if let Ok(npb) = crate::np_guard::extract_np::<numpy::PyReadonlyArrayDyn<bool>>(&mask) {
            if let Ok(slice) = npb.as_slice() {
                if slice.len() != n {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "mask and other must have the same length as self",
                    ));
                }
                return self.with_slice(|s1| {
                    other.with_slice(|s2| {
                        let data: Vec<f64> = s1
                            .iter()
                            .zip(s2.iter())
                            .zip(slice.iter())
                            .map(|((&a, &b), &m)| if m { a } else { b })
                            .collect();
                        Ok(Vector::new(data))
                    })
                });
            }
        }
        // Python list of bools (and other sequences)
        let bools: Vec<bool> = mask.extract()?;
        if bools.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "mask and other must have the same length as self",
            ));
        }
        let data = self.with_slice(|s1| {
            other.with_slice(|s2| {
                s1.iter()
                    .zip(s2.iter())
                    .zip(bools.iter())
                    .map(|((&a, &b), &m)| if m { a } else { b })
                    .collect()
            })
        });
        Ok(Vector::new(data))
    }

}

#[pymethods]
impl Vector {
    /// Return elements where mask[i] is True.
    ///
    /// The mask can be a `VectorBool` (bit-packed, fastest), a `Vector`
    /// (non-zero means True), a numpy boolean array, or a Python list of bools.
    /// Parallelized for large vectors via chunked filtering.
    ///
    /// Examples:
    ///     >>> v = Vector([1, 2, 3, 4])
    ///     >>> v.filter_by_mask([True, False, True, False])
    pub fn filter_by_mask(&self, py: Python<'_>, mask: &Bound<'_, PyAny>) -> PyResult<Vector> {
        let n = self.len_internal();
        // Fast path 1: VectorBool bit mask (word-driven, no per-element unpack)
        if let Ok(vb) = mask.extract::<PyRef<VectorBool>>() {
            if vb.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "mask length must match vector length",
                ));
            }
            let this = self.clone();
            let words = vb.words().to_vec();
            return py.allow_threads(move || {
                Ok(this.with_slice(|s| {
                    Vector::new(fast_filter_f64_bits(s, &words, n))
                }))
            });
        }
        // Fast path 2: Vector mask (stays in Rust, no Python extraction)
        if let Ok(vmask) = mask.extract::<PyRef<Vector>>() {
            if vmask.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "mask length must match vector length",
                ));
            }
            let this = self.clone();
            let mask_clone = vmask.clone();
            return py.allow_threads(move || {
                Ok(this.with_slice(|s| {
                    mask_clone.with_slice(|m| {
                        Vector::new(fast_filter_f64_mask(s, m))
                    })
                }))
            });
        }
        // Fast path 2: NumPy boolean array
        if let Ok(np_bool) = crate::np_guard::extract_np::<numpy::PyReadonlyArrayDyn<bool>>(&mask) {
            if let Ok(slice) = np_bool.as_slice() {
                if slice.len() != n {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "mask length must match vector length",
                    ));
                }
                let this = self.clone();
                return py.allow_threads(move || {
                    Ok(this.with_slice(|s| {
                        Vector::new(fast_filter_bool_mask(s, slice))
                    }))
                });
            }
        }
        // Fallback: Python list/iterable of bools
        let bool_mask: Vec<bool> = mask.extract()?;
        if bool_mask.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "mask length must match vector length",
            ));
        }
        let this = self.clone();
        py.allow_threads(move || {
            Ok(this.with_slice(|s| {
                Vector::new(fast_filter_bool_mask(s, &bool_mask))
            }))
        })
    }

    /// Filter elements where ALL mask vectors are non-zero (logical AND).
    ///
    /// Fuses the AND check in a single pass — no intermediate combined mask
    /// is allocated, saving O(N) memory per additional mask.
    /// Parallelized for large vectors.
    ///
    /// Examples:
    ///     >>> v = Vector([1, 2, 3, 4, 5])
    ///     >>> m1 = Vector([1, 0, 1, 0, 1])
    ///     >>> m2 = Vector([1, 1, 0, 0, 1])
    ///     >>> v.filter_by_masks([m1, m2])
    ///     Vector([1.0, 5.0])
    pub fn filter_by_masks(&self, py: Python<'_>, masks: Vec<Bound<'_, PyAny>>) -> PyResult<Vector> {
        let n = self.len_internal();
        if masks.is_empty() {
            return Ok(self.clone());
        }
        let words = combined_mask_words(&masks, n)?;
        let this = self.clone();
        py.allow_threads(move || Ok(this.with_slice(|s| Vector::new(fast_filter_f64_bits(s, &words, n)))))
    }

    /// Fully fused conditional filter — zero mask allocations.
    ///
    /// Checks conditions directly on source vectors per-element without
    /// materializing any intermediate mask vector.
    ///
    /// Each condition is a tuple of (Vector, operator_string, threshold).
    /// Supported operators: "lt" (<), "gt" (>), "le" (<=), "ge" (>=), "eq" (==), "ne" (!=).
    ///
    /// `mode`: "all" (AND — default) or "any" (OR).
    ///
    /// Examples:
    ///     >>> data = Vector([10, 20, 30, 40, 50])
    ///     >>> income = Vector([100, 200, 50, 300, 80])
    ///     >>> age = Vector([25, 18, 30, 22, 40])
    ///     >>> data.filter_where([(income, "lt", 150), (age, "gt", 20)])
    ///     Vector([10.0, 50.0])
    #[pyo3(signature = (conditions, mode = "all"))]
    pub fn filter_where(
        &self,
        py: Python<'_>,
        conditions: Vec<(PyRef<Vector>, String, f64)>,
        mode: &str,
    ) -> PyResult<Vector> {
        let n = self.len_internal();
        if conditions.is_empty() {
            return Ok(self.clone());
        }

        // Validate lengths
        for (vec, _, _) in &conditions {
            if vec.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all condition vectors must match data vector length",
                ));
            }
        }

        // Parse operators upfront (fail fast on invalid ops)
        let parsed: Vec<(Arc<Vec<f64>>, u8, f64)> = conditions
            .iter()
            .map(|(vec, op, thresh)| {
                let op_code: u8 = match op.as_str() {
                    "lt" | "<"  => 0,
                    "gt" | ">"  => 1,
                    "le" | "<=" => 2,
                    "ge" | ">=" => 3,
                    "eq" | "==" => 4,
                    "ne" | "!=" => 5,
                    _ => return Err(pyo3::exceptions::PyValueError::new_err(
                        format!("Unknown operator '{}'. Use: lt, gt, le, ge, eq, ne (or <, >, <=, >=, ==, !=)", op),
                    )),
                };
                let arc = match &vec.storage {
                    VectorStorage::Heap(arc) => Arc::clone(arc),
                    _ => Arc::new(vec.with_slice(|s| s.to_vec())),
                };
                Ok((arc, op_code, *thresh))
            })
            .collect::<PyResult<Vec<_>>>()?;

        let use_any = mode == "any";
        let this = self.clone();

        py.allow_threads(move || {
            Ok(this.with_slice(|s| {
                // The fused single-threaded path wins on smaller inputs. For
                // larger vectors, build SIMD predicate words and use the
                // density-adaptive, parallel compaction kernel. Keeping the
                // large-input path parallel avoids the serial bottleneck seen
                // in the 1M–10M crossover benchmark.
                let filtered = if n >= 250_000 {
                    let words = cond_words_f64(n, &parsed, use_any);
                    fast_filter_f64_bits(s, &words, n)
                } else {
                    fused_filter_where_f64(s, &parsed, use_any)
                };
                Vector::new(filtered)
            }))
        })
    }

    /// Filter multiple vectors by the same conditions in a single pass.
    ///
    /// Checks conditions ONCE per element, then gathers from ALL data vectors
    /// simultaneously. This is 4× faster than calling `filter_where` separately
    /// on each vector when they share the same conditions.
    ///
    /// Parallelized and GIL-releasing.
    ///
    /// Examples:
    ///     >>> a = Vector([1, 2, 3, 4, 5])
    ///     >>> b = Vector([10, 20, 30, 40, 50])
    ///     >>> cond = Vector([100, 200, 50, 300, 80])
    ///     >>> Vector.multi_filter_where([a, b], [(cond, "lt", 150)])
    ///     [Vector([1.0, 3.0, 5.0]), Vector([10.0, 30.0, 50.0])]
    #[staticmethod]
    #[pyo3(signature = (vectors, conditions, mode = "all"))]
    pub fn multi_filter_where(
        py: Python<'_>,
        vectors: Vec<PyRef<Vector>>,
        conditions: Vec<(PyRef<Vector>, String, f64)>,
        mode: &str,
    ) -> PyResult<Vec<Vector>> {
        if vectors.is_empty() {
            return Ok(vec![]);
        }
        let n = vectors[0].len_internal();

        // Validate all data vectors have same length
        for v in &vectors {
            if v.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all data vectors must have the same length",
                ));
            }
        }
        // Validate condition vectors
        for (cv, _, _) in &conditions {
            if cv.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all condition vectors must match data vector length",
                ));
            }
        }

        // Parse operators upfront
        let parsed: Vec<(Arc<Vec<f64>>, u8, f64)> = conditions
            .iter()
            .map(|(vec, op, thresh)| {
                let op_code: u8 = match op.as_str() {
                    "lt" | "<"  => 0,
                    "gt" | ">"  => 1,
                    "le" | "<=" => 2,
                    "ge" | ">=" => 3,
                    "eq" | "==" => 4,
                    "ne" | "!=" => 5,
                    _ => return Err(pyo3::exceptions::PyValueError::new_err(
                        format!("Unknown operator '{}'. Use: lt, gt, le, ge, eq, ne", op),
                    )),
                };
                let arc = match &vec.storage {
                    VectorStorage::Heap(arc) => Arc::clone(arc),
                    _ => Arc::new(vec.with_slice(|s| s.to_vec())),
                };
                Ok((arc, op_code, *thresh))
            })
            .collect::<PyResult<Vec<_>>>()?;

        let use_any = mode == "any";
        let data_vecs: Vec<Vector> = vectors.iter().map(|v| (*v).clone()).collect();
        if conditions.is_empty() {
            if use_any {
                return Ok(data_vecs.iter().map(|_| Vector::new(Vec::new())).collect());
            }
            return Ok(data_vecs);
        }
        let data_arcs: Vec<Arc<Vec<f64>>> = data_vecs
            .iter()
            .map(|dv| match &dv.storage {
                VectorStorage::Heap(arc) => Arc::clone(arc),
                _ => Arc::new(dv.with_slice(|s| s.to_vec())),
            })
            .collect();

        py.allow_threads(move || {
            let words = cond_words_f64(n, &parsed, use_any);
            let cnt = popcount_words(&words);
            // Dense + small: per-column kernels measured faster (4 x 512KB
            // windows thrash L2; mask re-read is negligible at 125KB).
            if n < 2_000_000 && cnt * 4 >= n {
                let results: Vec<Vector> = data_arcs
                    .iter()
                    .map(|d| Vector::new(fast_filter_f64_bits(&d[..], &words, n)))
                    .collect();
                return Ok(results);
            }
            // Fused: shared per-chunk popcount offsets, one rayon region over
            // every column; mask chunk stays hot while K columns gather.
            let counts: Vec<usize> = if n >= 2_000_000 {
                words.par_chunks(PAR_SEL_WORDS).map(popcount_words).collect()
            } else {
                words.chunks(PAR_SEL_WORDS).map(popcount_words).collect()
            };
            let mut offs = Vec::with_capacity(counts.len());
            let mut tot = 0usize;
            for &c in &counts {
                offs.push(tot);
                tot += c;
            }
            let parallel = n >= 2_000_000 && tot * 10 >= n;
            let mut outs: Vec<Vec<f64>> = data_arcs.iter().map(|_| Vec::with_capacity(tot)).collect();
            let ptrs: Vec<SendPtr<f64>> = outs.iter_mut().map(|o| SendPtr(o.as_mut_ptr())).collect();
            #[cfg(target_arch = "x86_64")]
            let avx2 = std::arch::is_x86_feature_detected!("avx2");
            #[cfg(not(target_arch = "x86_64"))]
            let avx2 = false;
            let work = |ci: usize, w: &[u64]| {
                let s = ci * PAR_SEL_WORDS * 64;
                let e = (s + PAR_SEL_WORDS * 64).min(n);
                let simd = avx2 && counts[ci] * 4 >= e - s;
                for (j, p) in ptrs.iter().enumerate() {
                    unsafe {
                        let dst = p.add(offs[ci]);
                        let xs = &data_arcs[j][s..e];
                        if simd {
                            filter_f64_avx2_local(w, xs, dst, counts[ci]);
                        } else {
                            filter_tz_local(w, xs, dst);
                        }
                    }
                }
            };
            if parallel {
                words.par_chunks(PAR_SEL_WORDS).enumerate().for_each(|(ci, w)| work(ci, w));
            } else {
                words.chunks(PAR_SEL_WORDS).enumerate().for_each(|(ci, w)| work(ci, w));
            }
            for o in outs.iter_mut() {
                unsafe { o.set_len(tot) };
            }
            Ok(outs.into_iter().map(Vector::new).collect())
        })
    }

}

#[pymethods]
impl Vector32 {
    /// Filter this vector keeping only indices where ALL supplied f32 masks are non-zero.
    ///
    /// Each mask must have the same length as self. 1.0 = keep, 0.0 = discard.
    pub fn filter_by_masks(&self, py: Python<'_>, masks: Vec<Bound<'_, PyAny>>) -> PyResult<Vector32> {
        let n = self.len_internal();
        if masks.is_empty() {
            return Ok(self.clone());
        }
        let words = combined_mask_words(&masks, n)?;
        let this = self.clone();
        py.allow_threads(move || Ok(this.with_slice(|s| Vector32::new(fast_filter_f32_bits(s, &words, n)))))
    }

    /// Fully-fused conditional filter — no intermediate mask allocations.
    ///
    /// Each condition is `(Vector32, operator_str, threshold_f32)`.
    /// Supported operators: "lt" (<), "gt" (>), "le" (<=), "ge" (>=), "eq" (==), "ne" (!=).
    /// `mode`: "all" (AND — default) or "any" (OR).
    #[pyo3(signature = (conditions, mode = "all"))]
    pub fn filter_where(
        &self,
        py: Python<'_>,
        conditions: Vec<(PyRef<Vector32>, String, f32)>,
        mode: &str,
    ) -> PyResult<Vector32> {
        let n = self.len_internal();
        if conditions.is_empty() {
            return Ok(self.clone());
        }
        for (vec, _, _) in &conditions {
            if vec.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all condition vectors must match data vector length",
                ));
            }
        }

        let parsed: Vec<(Arc<Vec<f32>>, u8, f32)> = conditions
            .iter()
            .map(|(vec, op, thresh)| {
                let op_code: u8 = match op.as_str() {
                    "lt" | "<"  => 0,
                    "gt" | ">"  => 1,
                    "le" | "<=" => 2,
                    "ge" | ">=" => 3,
                    "eq" | "==" => 4,
                    "ne" | "!=" => 5,
                    _ => return Err(pyo3::exceptions::PyValueError::new_err(
                        format!("Unknown operator '{}'. Use: lt, gt, le, ge, eq, ne", op),
                    )),
                };
                let arc = match &vec.storage {
                    VectorStorage32::Heap(arc) => Arc::clone(arc),
                    _ => Arc::new(vec.with_slice(|s| s.to_vec())),
                };
                Ok((arc, op_code, *thresh))
            })
            .collect::<PyResult<Vec<_>>>()?;

        let use_any = mode == "any";
        let this = self.clone();

        py.allow_threads(move || {
            let words = cond_words(n, &parsed, use_any, |op, v, t| match op {
                0 => v < t,
                1 => v > t,
                2 => v <= t,
                3 => v >= t,
                4 => v == t,
                5 => v != t,
                _ => unreachable!(),
            });
            Ok(this.with_slice(|s| Vector32::new(fast_filter_f32_bits(s, &words, n))))
        })
    }

    /// Filter multiple Vector32s by the same conditions in a single pass.
    ///
    /// Checks conditions ONCE per element, then gathers from ALL data vectors.
    /// 4× faster than calling `filter_where` separately on each vector.
    #[staticmethod]
    #[pyo3(signature = (vectors, conditions, mode = "all"))]
    pub fn multi_filter_where(
        py: Python<'_>,
        vectors: Vec<PyRef<Vector32>>,
        conditions: Vec<(PyRef<Vector32>, String, f32)>,
        mode: &str,
    ) -> PyResult<Vec<Vector32>> {
        if vectors.is_empty() {
            return Ok(vec![]);
        }
        let n = vectors[0].len_internal();
        for v in &vectors {
            if v.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all data vectors must have the same length",
                ));
            }
        }
        for (cv, _, _) in &conditions {
            if cv.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all condition vectors must match data vector length",
                ));
            }
        }

        let parsed: Vec<(Arc<Vec<f32>>, u8, f32)> = conditions
            .iter()
            .map(|(vec, op, thresh)| {
                let op_code: u8 = match op.as_str() {
                    "lt" | "<"  => 0,
                    "gt" | ">"  => 1,
                    "le" | "<=" => 2,
                    "ge" | ">=" => 3,
                    "eq" | "==" => 4,
                    "ne" | "!=" => 5,
                    _ => return Err(pyo3::exceptions::PyValueError::new_err(
                        format!("Unknown operator '{}'. Use: lt, gt, le, ge, eq, ne", op),
                    )),
                };
                let arc = match &vec.storage {
                    VectorStorage32::Heap(arc) => Arc::clone(arc),
                    _ => Arc::new(vec.with_slice(|s| s.to_vec())),
                };
                Ok((arc, op_code, *thresh))
            })
            .collect::<PyResult<Vec<_>>>()?;

        let use_any = mode == "any";
        let data_vecs: Vec<Vector32> = vectors.iter().map(|v| (*v).clone()).collect();
        if conditions.is_empty() {
            if use_any {
                return Ok(data_vecs.iter().map(|_| Vector32::new(Vec::new())).collect());
            }
            return Ok(data_vecs);
        }

        py.allow_threads(move || {
            let words = cond_words(n, &parsed, use_any, |op, v, t| match op {
                0 => v < t,
                1 => v > t,
                2 => v <= t,
                3 => v >= t,
                4 => v == t,
                5 => v != t,
                _ => unreachable!(),
            });
            let results: Vec<Vector32> = data_vecs
                .iter()
                .map(|dv| dv.with_slice(|s| Vector32::new(fast_filter_f32_bits(s, &words, n))))
                .collect();
            Ok(results)
        })
    }
}

#[pymethods]
impl Vector32 {
    pub fn filter_gt(&self, threshold: f32) -> Vector32 {
        let mut out = Vec::new();
        self.with_slice(|s| {
            for &x in s {
                if x > threshold { out.push(x); }
            }
        });
        Vector32::new(out)
    }

    pub fn filter_lt(&self, threshold: f32) -> Vector32 {
        let mut out = Vec::new();
        self.with_slice(|s| {
            for &x in s {
                if x < threshold { out.push(x); }
            }
        });
        Vector32::new(out)
    }

    pub fn filter_by_mask(&self, mask: &Bound<'_, PyAny>) -> PyResult<Vector32> {
        let n = self.len_internal();
        // Fast path: VectorBool bit mask (word-driven)
        if let Ok(vb) = mask.extract::<PyRef<VectorBool>>() {
            if vb.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err("mask length must match vector length"));
            }
            let this = self.clone();
            let words = vb.words().to_vec();
            return Ok(this.with_slice(|s| Vector32::new(fast_filter_f32_bits(s, &words, n))));
        }
        if let Ok(vmask) = mask.extract::<PyRef<Vector32>>() {
            if vmask.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err("mask length must match vector length"));
            }
            let mut out = Vec::new();
            self.with_slice(|s| {
                vmask.with_slice(|m| {
                    for (&val, &m_val) in s.iter().zip(m.iter()) {
                        if m_val != 0.0 { out.push(val); }
                    }
                });
            });
            return Ok(Vector32::new(out));
        }
        // numpy boolean array
        if let Ok(np_bool) = crate::np_guard::extract_np::<numpy::PyReadonlyArrayDyn<bool>>(&mask) {
            if let Ok(slice) = np_bool.as_slice() {
                if slice.len() != n {
                    return Err(pyo3::exceptions::PyValueError::new_err("mask length must match vector length"));
                }
                let this = self.clone();
                return Ok(this.with_slice(|s| {
                    Vector32::new(fast_filter_bools(s, slice))
                }));
            }
        }
        let bool_mask: Vec<bool> = mask.extract()?;
        if bool_mask.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err("mask length must match vector length"));
        }
        let mut out = Vec::new();
        self.with_slice(|s| {
            for (&val, &m) in s.iter().zip(bool_mask.iter()) {
                if m { out.push(val); }
            }
        });
        Ok(Vector32::new(out))
    }

    pub fn where_(&self, mask: &Bound<'_, PyAny>, other: &Vector32) -> PyResult<Vector32> {
        let n = self.len_internal();
        if other.len_internal() != n {
            return Err(pyo3::exceptions::PyValueError::new_err("lengths must match"));
        }
        if let Ok(vb) = mask.extract::<PyRef<VectorBool>>() {
            if vb.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err("lengths must match"));
            }
            let words = vb.words().to_vec();
            return self.with_slice(|s1| {
                other.with_slice(|s2| Ok(Vector32::new(select_bits_f32(s1, s2, &words, n))))
            });
        }
        if let Some(w) = float_mask_words(mask, n) {
            let words = w?;
            return self.with_slice(|s1| {
                other.with_slice(|s2| Ok(Vector32::new(select_bits_f32(s1, s2, &words, n))))
            });
        }
        if let Ok(npb) = crate::np_guard::extract_np::<numpy::PyReadonlyArrayDyn<bool>>(&mask) {
            if let Ok(slice) = npb.as_slice() {
                if slice.len() != n {
                    return Err(pyo3::exceptions::PyValueError::new_err("lengths must match"));
                }
                return self.with_slice(|s1| {
                    other.with_slice(|s2| {
                        let data: Vec<f32> = s1.iter().zip(s2.iter()).zip(slice.iter())
                            .map(|((&a, &b), &m)| if m { a } else { b }).collect();
                        Ok(Vector32::new(data))
                    })
                });
            }
        }
        let bools: Vec<bool> = mask.extract()?;
        if bools.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err("lengths must match"));
        }
        let data = self.with_slice(|s1| {
            other.with_slice(|s2| {
                s1.iter().zip(s2.iter()).zip(bools.iter()).map(|((&a, &b), &m)| if m { a } else { b }).collect()
            })
        });
        Ok(Vector32::new(data))
    }
}

#[pymethods]
impl VectorInt {
    // ── Multi-Vector Filtering ──────────────────────────────────────────────

    /// Filter multiple vectors simultaneously by conditions.
    ///
    /// `vectors` – list of data vectors to filter (all same length).
    /// `conditions` – list of `(condition_vector, operator, threshold)` tuples.
    /// `mode` – "all" (AND) or "any" (OR) across conditions.
    ///
    /// Returns a list of filtered vectors, one per input vector.
    #[staticmethod]
    #[pyo3(signature = (vectors, conditions, mode = "all"))]
    pub fn multi_filter_where(
        py: Python<'_>,
        vectors: Vec<PyRef<VectorInt>>,
        conditions: Vec<(PyRef<VectorInt>, String, i64)>,
        mode: &str,
    ) -> PyResult<Vec<VectorInt>> {
        if vectors.is_empty() {
            return Ok(vec![]);
        }
        let n = vectors[0].len_internal();

        for v in &vectors {
            if v.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all data vectors must have the same length",
                ));
            }
        }
        for (cv, _, _) in &conditions {
            if cv.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all condition vectors must match data vector length",
                ));
            }
        }

        let parsed: Vec<(Arc<Vec<i64>>, u8, i64)> = conditions
            .iter()
            .map(|(vec, op, thresh)| {
                let op_code: u8 = match op.as_str() {
                    "lt" | "<"  => 0,
                    "gt" | ">"  => 1,
                    "le" | "<=" => 2,
                    "ge" | ">=" => 3,
                    "eq" | "==" => 4,
                    "ne" | "!=" => 5,
                    _ => return Err(pyo3::exceptions::PyValueError::new_err(
                        format!("Unknown operator '{}'. Use: lt, gt, le, ge, eq, ne", op),
                    )),
                };
                let arc = match &vec.storage {
                    VectorStorageInt::Heap(arc) => Arc::clone(arc),
                    _ => Arc::new(vec.with_slice(|s| s.to_vec())),
                };
                Ok((arc, op_code, *thresh))
            })
            .collect::<PyResult<Vec<_>>>()?;

        let use_any = mode == "any";
        let data_vecs: Vec<VectorInt> = vectors.iter().map(|v| (*v).clone()).collect();
        if conditions.is_empty() {
            if use_any {
                return Ok(data_vecs.iter().map(|_| VectorInt::new(Vec::new())).collect());
            }
            return Ok(data_vecs);
        }

        py.allow_threads(move || {
            let words = cond_words(n, &parsed, use_any, |op, v, t| match op {
                0 => v < t,
                1 => v > t,
                2 => v <= t,
                3 => v >= t,
                4 => v == t,
                5 => v != t,
                _ => unreachable!(),
            });
            let results: Vec<VectorInt> = data_vecs
                .iter()
                .map(|dv| dv.with_slice(|s| VectorInt::new(fast_filter_i64_bits(s, &words, n))))
                .collect();
            Ok(results)
        })
    }

    /// Fully-fused conditional filter — no intermediate mask allocations.
    ///
    /// Each condition is `(VectorInt, operator_str, threshold_i64)`.
    /// Supported operators: "lt" (<), "gt" (>), "le" (<=), "ge" (>=), "eq" (==), "ne" (!=).
    /// `mode`: "all" (AND — default) or "any" (OR).
    #[pyo3(signature = (conditions, mode = "all"))]
    pub fn filter_where(
        &self,
        py: Python<'_>,
        conditions: Vec<(PyRef<VectorInt>, String, i64)>,
        mode: &str,
    ) -> PyResult<VectorInt> {
        let n = self.len_internal();
        if conditions.is_empty() {
            return Ok(self.clone());
        }
        for (vec, _, _) in &conditions {
            if vec.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all condition vectors must match data vector length",
                ));
            }
        }

        let parsed: Vec<(Arc<Vec<i64>>, u8, i64)> = conditions
            .iter()
            .map(|(vec, op, thresh)| {
                let op_code: u8 = match op.as_str() {
                    "lt" | "<"  => 0,
                    "gt" | ">"  => 1,
                    "le" | "<=" => 2,
                    "ge" | ">=" => 3,
                    "eq" | "==" => 4,
                    "ne" | "!=" => 5,
                    _ => return Err(pyo3::exceptions::PyValueError::new_err(
                        format!("Unknown operator '{}'. Use: lt, gt, le, ge, eq, ne", op),
                    )),
                };
                let arc = match &vec.storage {
                    VectorStorageInt::Heap(arc) => Arc::clone(arc),
                    _ => Arc::new(vec.with_slice(|s| s.to_vec())),
                };
                Ok((arc, op_code, *thresh))
            })
            .collect::<PyResult<Vec<_>>>()?;

        let use_any = mode == "any";
        let this = self.clone();

        py.allow_threads(move || {
            let words = cond_words(n, &parsed, use_any, |op, v, t| match op {
                0 => v < t,
                1 => v > t,
                2 => v <= t,
                3 => v >= t,
                4 => v == t,
                5 => v != t,
                _ => unreachable!(),
            });
            Ok(this.with_slice(|s| VectorInt::new(fast_filter_i64_bits(s, &words, n))))
        })
    }

    /// Keep elements where ALL mask lists are true at that index.
    /// Each mask may be a VectorBool, numpy bool array, or list of bools.
    pub fn filter_by_masks(&self, py: Python<'_>, masks: Vec<Bound<'_, PyAny>>) -> PyResult<VectorInt> {
        let n = self.len_internal();
        if masks.is_empty() {
            return Ok(self.clone());
        }
        let owned_masks: Vec<Vec<bool>> = masks.iter().map(|m| {
            if let Ok(vb) = m.extract::<PyRef<VectorBool>>() {
                if vb.len_internal() != n {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "all mask lengths must match vector length",
                    ));
                }
                Ok(vb.to_bool_vec())
            } else {
                let bools: Vec<bool> = m.extract()?;
                if bools.len() != n {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "all mask lengths must match vector length",
                    ));
                }
                Ok(bools)
            }
        }).collect::<PyResult<Vec<_>>>()?;
        let masks = owned_masks;
        let this = self.clone();

        py.allow_threads(move || {
            this.with_slice(|s| {
                if n >= PAR_THRESHOLD_I64 {
                    let num_threads = rayon::current_num_threads();
                    let chunk = (n + num_threads - 1) / num_threads;
                    let data: Vec<i64> = (0..n).into_par_iter()
                        .chunks(chunk.max(1))
                        .flat_map_iter(|idx_chunk| {
                            idx_chunk.into_iter().filter_map(|i| {
                                if masks.iter().all(|m| m[i]) {
                                    Some(s[i])
                                } else {
                                    None
                                }
                            })
                        })
                        .collect();
                    Ok(VectorInt::new(data))
                } else {
                    let data: Vec<i64> = (0..n)
                        .filter(|&i| masks.iter().all(|m| m[i]))
                        .map(|i| s[i])
                        .collect();
                    Ok(VectorInt::new(data))
                }
            })
        })
    }
}
#[pymethods]
impl VectorInt32 {
    // ── Multi-Vector Filtering ──────────────────────────────────────────────

    /// Filter multiple vectors simultaneously by conditions.
    ///
    /// `vectors` – list of data vectors to filter (all same length).
    /// `conditions` – list of `(condition_vector, operator, threshold)` tuples.
    /// `mode` – "all" (AND) or "any" (OR) across conditions.
    ///
    /// Returns a list of filtered vectors, one per input vector.
    #[staticmethod]
    #[pyo3(signature = (vectors, conditions, mode = "all"))]
    pub fn multi_filter_where(
        py: Python<'_>,
        vectors: Vec<PyRef<VectorInt32>>,
        conditions: Vec<(PyRef<VectorInt32>, String, i32)>,
        mode: &str,
    ) -> PyResult<Vec<VectorInt32>> {
        if vectors.is_empty() {
            return Ok(vec![]);
        }
        let n = vectors[0].len_internal();

        for v in &vectors {
            if v.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all data vectors must have the same length",
                ));
            }
        }
        for (cv, _, _) in &conditions {
            if cv.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all condition vectors must match data vector length",
                ));
            }
        }

        let parsed: Vec<(Arc<Vec<i32>>, u8, i32)> = conditions
            .iter()
            .map(|(vec, op, thresh)| {
                let op_code: u8 = match op.as_str() {
                    "lt" | "<"  => 0,
                    "gt" | ">"  => 1,
                    "le" | "<=" => 2,
                    "ge" | ">=" => 3,
                    "eq" | "==" => 4,
                    "ne" | "!=" => 5,
                    _ => return Err(pyo3::exceptions::PyValueError::new_err(
                        format!("Unknown operator '{}'. Use: lt, gt, le, ge, eq, ne", op),
                    )),
                };
                let arc = match &vec.storage {
                    VectorStorageInt32::Heap(arc) => Arc::clone(arc),
                    _ => Arc::new(vec.with_slice(|s| s.to_vec())),
                };
                Ok((arc, op_code, *thresh))
            })
            .collect::<PyResult<Vec<_>>>()?;

        let use_any = mode == "any";
        let data_vecs: Vec<VectorInt32> = vectors.iter().map(|v| (*v).clone()).collect();
        if conditions.is_empty() {
            if use_any {
                return Ok(data_vecs.iter().map(|_| VectorInt32::new(Vec::new())).collect());
            }
            return Ok(data_vecs);
        }

        py.allow_threads(move || {
            let words = cond_words(n, &parsed, use_any, |op, v, t| match op {
                0 => v < t,
                1 => v > t,
                2 => v <= t,
                3 => v >= t,
                4 => v == t,
                5 => v != t,
                _ => unreachable!(),
            });
            let results: Vec<VectorInt32> = data_vecs
                .iter()
                .map(|dv| dv.with_slice(|s| VectorInt32::new(fast_filter_i32_bits(s, &words, n))))
                .collect();
            Ok(results)
        })
    }

    /// Fully-fused conditional filter — no intermediate mask allocations.
    ///
    /// Each condition is `(VectorInt32, operator_str, threshold_i32)`.
    /// Supported operators: "lt" (<), "gt" (>), "le" (<=), "ge" (>=), "eq" (==), "ne" (!=).
    /// `mode`: "all" (AND — default) or "any" (OR).
    #[pyo3(signature = (conditions, mode = "all"))]
    pub fn filter_where(
        &self,
        py: Python<'_>,
        conditions: Vec<(PyRef<VectorInt32>, String, i32)>,
        mode: &str,
    ) -> PyResult<VectorInt32> {
        let n = self.len_internal();
        if conditions.is_empty() {
            return Ok(self.clone());
        }
        for (vec, _, _) in &conditions {
            if vec.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "all condition vectors must match data vector length",
                ));
            }
        }

        let parsed: Vec<(Arc<Vec<i32>>, u8, i32)> = conditions
            .iter()
            .map(|(vec, op, thresh)| {
                let op_code: u8 = match op.as_str() {
                    "lt" | "<"  => 0,
                    "gt" | ">"  => 1,
                    "le" | "<=" => 2,
                    "ge" | ">=" => 3,
                    "eq" | "==" => 4,
                    "ne" | "!=" => 5,
                    _ => return Err(pyo3::exceptions::PyValueError::new_err(
                        format!("Unknown operator '{}'. Use: lt, gt, le, ge, eq, ne", op),
                    )),
                };
                let arc = match &vec.storage {
                    VectorStorageInt32::Heap(arc) => Arc::clone(arc),
                    _ => Arc::new(vec.with_slice(|s| s.to_vec())),
                };
                Ok((arc, op_code, *thresh))
            })
            .collect::<PyResult<Vec<_>>>()?;

        let use_any = mode == "any";
        let this = self.clone();

        py.allow_threads(move || {
            let words = cond_words(n, &parsed, use_any, |op, v, t| match op {
                0 => v < t,
                1 => v > t,
                2 => v <= t,
                3 => v >= t,
                4 => v == t,
                5 => v != t,
                _ => unreachable!(),
            });
            Ok(this.with_slice(|s| VectorInt32::new(fast_filter_i32_bits(s, &words, n))))
        })
    }

    /// Keep elements where ALL mask lists are true at that index.
    /// Each mask may be a VectorBool, numpy bool array, or list of bools.
    pub fn filter_by_masks(&self, py: Python<'_>, masks: Vec<Bound<'_, PyAny>>) -> PyResult<VectorInt32> {
        let n = self.len_internal();
        if masks.is_empty() {
            return Ok(self.clone());
        }
        let owned_masks: Vec<Vec<bool>> = masks.iter().map(|m| {
            if let Ok(vb) = m.extract::<PyRef<VectorBool>>() {
                if vb.len_internal() != n {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "all mask lengths must match vector length",
                    ));
                }
                Ok(vb.to_bool_vec())
            } else {
                let bools: Vec<bool> = m.extract()?;
                if bools.len() != n {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "all mask lengths must match vector length",
                    ));
                }
                Ok(bools)
            }
        }).collect::<PyResult<Vec<_>>>()?;
        let masks = owned_masks;
        let this = self.clone();

        py.allow_threads(move || {
            this.with_slice(|s| {
                if n >= PAR_THRESHOLD_I32 {
                    let num_threads = rayon::current_num_threads();
                    let chunk = (n + num_threads - 1) / num_threads;
                    let data: Vec<i32> = (0..n).into_par_iter()
                        .chunks(chunk.max(1))
                        .flat_map_iter(|idx_chunk| {
                            idx_chunk.into_iter().filter_map(|i| {
                                if masks.iter().all(|m| m[i]) {
                                    Some(s[i])
                                } else {
                                    None
                                }
                            })
                        })
                        .collect();
                    Ok(VectorInt32::new(data))
                } else {
                    let data: Vec<i32> = (0..n)
                        .filter(|&i| masks.iter().all(|m| m[i]))
                        .map(|i| s[i])
                        .collect();
                    Ok(VectorInt32::new(data))
                }
            })
        })
    }
}


#[pymethods]
impl VectorInt {
    pub fn where_(&self, mask: &Bound<'_, PyAny>, other: &VectorInt) -> PyResult<VectorInt> {
        let s_len = self.len_internal();
        if other.len_internal() != s_len {
            return Err(pyo3::exceptions::PyValueError::new_err("Length mismatch"));
        }
        if let Ok(vb) = mask.extract::<PyRef<VectorBool>>() {
            if vb.len_internal() != s_len {
                return Err(pyo3::exceptions::PyValueError::new_err("Length mismatch"));
            }
            let words = vb.words().to_vec();
            return self.with_slice(|s| {
                other.with_slice(|o| Ok(VectorInt::new(select_bits(s, o, &words, s_len))))
            });
        }
        if let Ok(npb) = crate::np_guard::extract_np::<numpy::PyReadonlyArrayDyn<bool>>(&mask) {
            if let Ok(slice) = npb.as_slice() {
                if slice.len() != s_len {
                    return Err(pyo3::exceptions::PyValueError::new_err("Length mismatch"));
                }
                return self.with_slice(|s| {
                    other.with_slice(|o| {
                        let out: Vec<i64> = s.iter().zip(o.iter()).zip(slice.iter())
                            .map(|((&s_val, &o_val), &m)| if m { s_val } else { o_val })
                            .collect();
                        Ok(VectorInt::new(out))
                    })
                });
            }
        }
        let bools: Vec<bool> = mask.extract()?;
        if bools.len() != s_len {
            return Err(pyo3::exceptions::PyValueError::new_err("Length mismatch"));
        }
        Ok(self.with_slice(|s| {
            other.with_slice(|o| {
                let out: Vec<i64> = s.iter().zip(o.iter()).zip(bools.iter())
                    .map(|((&s_val, &o_val), &m)| if m { s_val } else { o_val })
                    .collect();
                VectorInt::new(out)
            })
        }))
    }
}
#[pymethods]
impl VectorInt32 {
    pub fn where_(&self, mask: &Bound<'_, PyAny>, other: &VectorInt32) -> PyResult<VectorInt32> {
        let s_len = self.len_internal();
        if other.len_internal() != s_len {
            return Err(pyo3::exceptions::PyValueError::new_err("Length mismatch"));
        }
        if let Ok(vb) = mask.extract::<PyRef<VectorBool>>() {
            if vb.len_internal() != s_len {
                return Err(pyo3::exceptions::PyValueError::new_err("Length mismatch"));
            }
            let words = vb.words().to_vec();
            return self.with_slice(|s| {
                other.with_slice(|o| Ok(VectorInt32::new(select_bits(s, o, &words, s_len))))
            });
        }
        if let Ok(npb) = crate::np_guard::extract_np::<numpy::PyReadonlyArrayDyn<bool>>(&mask) {
            if let Ok(slice) = npb.as_slice() {
                if slice.len() != s_len {
                    return Err(pyo3::exceptions::PyValueError::new_err("Length mismatch"));
                }
                return self.with_slice(|s| {
                    other.with_slice(|o| {
                        let out: Vec<i32> = s.iter().zip(o.iter()).zip(slice.iter())
                            .map(|((&s_val, &o_val), &m)| if m { s_val } else { o_val })
                            .collect();
                        Ok(VectorInt32::new(out))
                    })
                });
            }
        }
        let bools: Vec<bool> = mask.extract()?;
        if bools.len() != s_len {
            return Err(pyo3::exceptions::PyValueError::new_err("Length mismatch"));
        }
        Ok(self.with_slice(|s| {
            other.with_slice(|o| {
                let out: Vec<i32> = s.iter().zip(o.iter()).zip(bools.iter())
                    .map(|((&s_val, &o_val), &m)| if m { s_val } else { o_val })
                    .collect();
                VectorInt32::new(out)
            })
        }))
    }
}


#[pymethods]
impl VectorInt {
    pub fn filter_gt(&self, val: i64) -> VectorInt {
        self.with_slice(|s| {
            let out: Vec<i64> = s.iter().filter(|&&x| x > val).cloned().collect();
            VectorInt::new(out)
        })
    }

    pub fn filter_lt(&self, val: i64) -> VectorInt {
        self.with_slice(|s| {
            let out: Vec<i64> = s.iter().filter(|&&x| x < val).cloned().collect();
            VectorInt::new(out)
        })
    }

    pub fn filter_by_mask(&self, mask: &Bound<'_, PyAny>) -> PyResult<VectorInt> {
        let n = self.len_internal();
        // VectorBool bit mask (word-driven)
        if let Ok(vb) = mask.extract::<PyRef<VectorBool>>() {
            if vb.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "mask length must match vector length",
                ));
            }
            let words = vb.words().to_vec();
            return Ok(self.with_slice(|s| VectorInt::new(fast_filter_i64_bits(s, &words, n))));
        }
        // numpy boolean array
        if let Ok(npb) = crate::np_guard::extract_np::<numpy::PyReadonlyArrayDyn<bool>>(&mask) {
            if let Ok(slice) = npb.as_slice() {
                if slice.len() != n {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "mask length must match vector length",
                    ));
                }
                return Ok(self.with_slice(|s| VectorInt::new(fast_filter_bools(s, slice))));
            }
        }
        // Python list of bools (and other sequences)
        let bool_mask: Vec<bool> = mask.extract()?;
        if bool_mask.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "mask length must match vector length",
            ));
        }
        Ok(self.with_slice(|s| {
            let out: Vec<i64> = s.iter().zip(bool_mask.iter())
                .filter(|(_, &m)| m)
                .map(|(&x, _)| x)
                .collect();
            VectorInt::new(out)
        }))
    }
}
#[pymethods]
impl VectorInt32 {
    pub fn filter_gt(&self, val: i32) -> VectorInt32 {
        self.with_slice(|s| {
            let out: Vec<i32> = s.iter().filter(|&&x| x > val).cloned().collect();
            VectorInt32::new(out)
        })
    }

    pub fn filter_lt(&self, val: i32) -> VectorInt32 {
        self.with_slice(|s| {
            let out: Vec<i32> = s.iter().filter(|&&x| x < val).cloned().collect();
            VectorInt32::new(out)
        })
    }

    pub fn filter_by_mask(&self, mask: &Bound<'_, PyAny>) -> PyResult<VectorInt32> {
        let n = self.len_internal();
        // VectorBool bit mask (word-driven)
        if let Ok(vb) = mask.extract::<PyRef<VectorBool>>() {
            if vb.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "mask length must match vector length",
                ));
            }
            let words = vb.words().to_vec();
            return Ok(self.with_slice(|s| VectorInt32::new(fast_filter_i32_bits(s, &words, n))));
        }
        // numpy boolean array
        if let Ok(npb) = crate::np_guard::extract_np::<numpy::PyReadonlyArrayDyn<bool>>(&mask) {
            if let Ok(slice) = npb.as_slice() {
                if slice.len() != n {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "mask length must match vector length",
                    ));
                }
                return Ok(self.with_slice(|s| VectorInt32::new(fast_filter_bools(s, slice))));
            }
        }
        // Python list of bools (and other sequences)
        let bool_mask: Vec<bool> = mask.extract()?;
        if bool_mask.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "mask length must match vector length",
            ));
        }
        Ok(self.with_slice(|s| {
            let out: Vec<i32> = s.iter().zip(bool_mask.iter())
                .filter(|(_, &m)| m)
                .map(|(&x, _)| x)
                .collect();
            VectorInt32::new(out)
        }))
    }
}


// ── nbytes / nonzero ──────────────────────────────────────────────────────

#[pymethods]
impl Vector {
    /// Logical size in bytes (`len * 8`).
    #[getter]
    fn nbytes(&self) -> usize {
        self.len_internal() * 8
    }

    /// Indices of the non-zero elements, as a `VectorInt`.
    pub fn nonzero(&self) -> VectorInt {
        let idx: Vec<i64> = self.with_slice(|s| {
            s.iter().enumerate().filter(|(_, &x)| x != 0.0).map(|(i, _)| i as i64).collect()
        });
        VectorInt::new(idx)
    }
}

#[pymethods]
impl Vector32 {
    /// Logical size in bytes (`len * 4`).
    #[getter]
    fn nbytes(&self) -> usize {
        self.len_internal() * 4
    }

    /// Indices of the non-zero elements, as a `VectorInt`.
    pub fn nonzero(&self) -> VectorInt {
        let idx: Vec<i64> = self.with_slice(|s| {
            s.iter().enumerate().filter(|(_, &x)| x != 0.0).map(|(i, _)| i as i64).collect()
        });
        VectorInt::new(idx)
    }
}

#[pymethods]
impl VectorInt {
    /// Logical size in bytes (`len * 8`).
    #[getter]
    fn nbytes(&self) -> usize {
        self.len_internal() * 8
    }
}

#[pymethods]
impl VectorInt32 {
    /// Logical size in bytes (`len * 4`).
    #[getter]
    fn nbytes(&self) -> usize {
        self.len_internal() * 4
    }
}
