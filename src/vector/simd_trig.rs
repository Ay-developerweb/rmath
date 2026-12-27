//! AVX2/FMA vectorized sin/cos for x86_64 (Windows/Linux/macOS).
//! Drop-in replacement for the scalar fast_sin/fast_cos + apply_kernel loop.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

const TWO_OVER_PI: f64 = std::f64::consts::FRAC_2_PI;
const PI_2_HI: f64 = std::f64::consts::FRAC_PI_2;
const PI_2_LO: f64 = 6.123233995736765886130329661375003507e-17;

/// Largest angle the two-term range reduction handles accurately; anything
/// bigger goes to libm.
pub(crate) const TRIG_LIMIT: f64 = 1e6;

const S1: f64 = -1.66666666666666657415e-01;
const S2: f64 = 8.33333333333316503144e-03;
const S3: f64 = -1.9841269841201840457e-04;
const S4: f64 = 2.7557319210152756119e-06;
const S5: f64 = -2.505210679826917884e-08;
const S6: f64 = 1.6058936490371589114e-10;

const C1: f64 = -4.99999999999999944489e-01;
const C2: f64 = 4.16666666666666080532e-02;
const C3: f64 = -1.38888888888873050772e-03;
const C4: f64 = 2.48015873013802494918e-05;
const C5: f64 = -2.75573192149997879798e-07;
const C6: f64 = 2.08767569878680989791e-09;
const C7: f64 = -1.14707455977297247139e-11;

// Runtime AVX2+FMA detection.  On non-x86_64 targets (Apple Silicon, aarch64 Linux,
// armv7, ...) the AVX2 kernels below are not compiled at all and every public
// *_batch entry point takes its scalar fallback branch.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2_fma() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn has_avx2_fma() -> bool {
    false
}

// Never-called stand-ins so the (dead) AVX2 branch still type-checks off x86_64.
#[cfg(not(target_arch = "x86_64"))]
mod non_x86_stubs {
    pub unsafe fn sin_avx2_batch(_src: &[f64], _dst: &mut [f64]) { unreachable!() }
    pub unsafe fn cos_avx2_batch(_src: &[f64], _dst: &mut [f64]) { unreachable!() }
    pub unsafe fn exp_avx2_batch(_src: &[f64], _dst: &mut [f64]) { unreachable!() }
    pub unsafe fn mse_loss_avx2(_pred: &[f64], _target: &[f64]) -> f64 { unreachable!() }
    pub unsafe fn sigmoid_avx2_batch(_src: &[f64], _dst: &mut [f64]) { unreachable!() }
    pub unsafe fn softmax_avx2_f64(_src: &[f64], _dst: &mut [f64]) { unreachable!() }
    pub unsafe fn log_avx2_batch(_src: &[f64], _dst: &mut [f64]) { unreachable!() }
    pub unsafe fn tanh_avx2_batch(_src: &[f64], _dst: &mut [f64]) { unreachable!() }
}
#[cfg(not(target_arch = "x86_64"))]
use non_x86_stubs::*;

const SIMD_THRESHOLD: usize = 32;
const PAR_SIMD_THRESHOLD: usize = 65_536;

// Scalar fallback
#[inline(always)]
fn poly_sin_scalar(r: f64) -> f64 {
    let r2 = r * r;
    let p = r2.mul_add(r2.mul_add(r2.mul_add(r2.mul_add(r2.mul_add(S6, S5), S4), S3), S2), S1);
    r + r * (r2 * p)
}

#[inline(always)]
fn poly_cos_scalar(r: f64) -> f64 {
    let r2 = r * r;
    let p = r2.mul_add(
        r2.mul_add(r2.mul_add(r2.mul_add(r2.mul_add(r2.mul_add(C7, C6), C5), C4), C3), C2),
        C1,
    );
    1.0 + r2 * p
}

#[inline(always)]
pub(crate) fn fast_sin_scalar(x: f64) -> f64 {
    // Also catches NaN and infinity.
    if !(x.abs() <= TRIG_LIMIT) {
        return x.sin();
    }
    let q_f = (x * TWO_OVER_PI).round();
    let q = q_f as i64;
    let r1 = q_f.mul_add(-PI_2_HI, x);
    let r = q_f.mul_add(-PI_2_LO, r1);
    let ps = poly_sin_scalar(r);
    let pc = poly_cos_scalar(r);
    let quad = ((q % 4) + 4) % 4;
    let selected = if (quad & 1) == 0 { ps } else { pc };
    if (quad & 2) != 0 { -selected } else { selected }
}

#[inline(always)]
pub(crate) fn fast_cos_scalar(x: f64) -> f64 {
    // Also catches NaN and infinity.
    if !(x.abs() <= TRIG_LIMIT) {
        return x.cos();
    }
    let q_f = (x * TWO_OVER_PI).round();
    let q = q_f as i64;
    let r1 = q_f.mul_add(-PI_2_HI, x);
    let r = q_f.mul_add(-PI_2_LO, r1);
    let ps = poly_sin_scalar(r);
    let pc = poly_cos_scalar(r);
    let quad = ((q % 4) + 4) % 4;
    match quad {
        0 => pc,
        1 => -ps,
        2 => -pc,
        3 => ps,
        _ => unreachable!(),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn has_large_angle(x: __m256d) -> bool {
    let abs = _mm256_andnot_pd(_mm256_set1_pd(-0.0), x);
    _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(abs, _mm256_set1_pd(TRIG_LIMIT))) != 0
}

// AVX2 core: 4 doubles per call, fully branchless
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn poly_sin_avx(r: __m256d) -> __m256d {
    let r2 = _mm256_mul_pd(r, r);
    let mut p = _mm256_fmadd_pd(r2, _mm256_set1_pd(S6), _mm256_set1_pd(S5));
    p = _mm256_fmadd_pd(r2, p, _mm256_set1_pd(S4));
    p = _mm256_fmadd_pd(r2, p, _mm256_set1_pd(S3));
    p = _mm256_fmadd_pd(r2, p, _mm256_set1_pd(S2));
    p = _mm256_fmadd_pd(r2, p, _mm256_set1_pd(S1));
    let r2p = _mm256_mul_pd(r2, p);
    _mm256_fmadd_pd(r, r2p, r)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn poly_cos_avx(r: __m256d) -> __m256d {
    let r2 = _mm256_mul_pd(r, r);
    let mut p = _mm256_fmadd_pd(r2, _mm256_set1_pd(C7), _mm256_set1_pd(C6));
    p = _mm256_fmadd_pd(r2, p, _mm256_set1_pd(C5));
    p = _mm256_fmadd_pd(r2, p, _mm256_set1_pd(C4));
    p = _mm256_fmadd_pd(r2, p, _mm256_set1_pd(C3));
    p = _mm256_fmadd_pd(r2, p, _mm256_set1_pd(C2));
    p = _mm256_fmadd_pd(r2, p, _mm256_set1_pd(C1));
    _mm256_fmadd_pd(r2, p, _mm256_set1_pd(1.0))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn range_reduce_avx(x: __m256d) -> (__m256d, __m128i) {
    let q_f = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_pd(
        x,
        _mm256_set1_pd(TWO_OVER_PI),
    ));
    let r1 = _mm256_fnmadd_pd(q_f, _mm256_set1_pd(PI_2_HI), x);
    let r = _mm256_fnmadd_pd(q_f, _mm256_set1_pd(PI_2_LO), r1);
    let q_i32 = _mm256_cvtpd_epi32(q_f);
    (r, q_i32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn quadrant_masks(q_i32: __m128i) -> (__m256d, __m256d) {
    let quad = _mm_and_si128(q_i32, _mm_set1_epi32(3));
    let zero = _mm_setzero_si128();
    let bit0 = _mm_and_si128(quad, _mm_set1_epi32(1));
    let swap_mask_32 = _mm_cmpgt_epi32(bit0, zero);
    let bit1 = _mm_and_si128(quad, _mm_set1_epi32(2));
    let sign_mask_32 = _mm_cmpgt_epi32(bit1, zero);
    let swap_mask_64 = _mm256_cvtepi32_epi64(swap_mask_32);
    let sign_mask_64 = _mm256_cvtepi32_epi64(sign_mask_32);
    (
        _mm256_castsi256_pd(swap_mask_64),
        _mm256_castsi256_pd(sign_mask_64),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fast_sin_avx4(x: __m256d) -> __m256d {
    let (r, q_i32) = range_reduce_avx(x);
    let ps = poly_sin_avx(r);
    let pc = poly_cos_avx(r);
    let (swap_mask, sign_mask) = quadrant_masks(q_i32);
    let selected = _mm256_blendv_pd(ps, pc, swap_mask);
    let negated = _mm256_sub_pd(_mm256_setzero_pd(), selected);
    _mm256_blendv_pd(selected, negated, sign_mask)
}

/// Cos sign mask: negate on quad=1 or quad=2 (XOR of bit0 and bit1)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn cos_quadrant_masks(q_i32: __m128i) -> (__m256d, __m256d) {
    let quad = _mm_and_si128(q_i32, _mm_set1_epi32(3));
    let zero = _mm_setzero_si128();
    let bit0 = _mm_and_si128(quad, _mm_set1_epi32(1));
    let swap_mask_32 = _mm_cmpgt_epi32(bit0, zero);
    let bit1 = _mm_and_si128(quad, _mm_set1_epi32(2));
    let bit1nz_32 = _mm_cmpgt_epi32(bit1, zero);
    // Negate iff quad in {1,2}: boolean xor of the two bit tests
    let sign_mask_32 = _mm_xor_si128(swap_mask_32, bit1nz_32);
    let swap_mask_64 = _mm256_cvtepi32_epi64(swap_mask_32);
    let sign_mask_64 = _mm256_cvtepi32_epi64(sign_mask_32);
    (
        _mm256_castsi256_pd(swap_mask_64),
        _mm256_castsi256_pd(sign_mask_64),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fast_cos_avx4(x: __m256d) -> __m256d {
    let (r, q_i32) = range_reduce_avx(x);
    let ps = poly_sin_avx(r);
    let pc = poly_cos_avx(r);
    let (swap_mask, sign_mask) = cos_quadrant_masks(q_i32);
    let selected = _mm256_blendv_pd(pc, ps, swap_mask);
    let negated = _mm256_sub_pd(_mm256_setzero_pd(), selected);
    _mm256_blendv_pd(selected, negated, sign_mask)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sin_avx2_batch(src: &[f64], dst: &mut [f64]) {
    let n = src.len();
    let mut i = 0;
    while i + 4 <= n {
        let x = _mm256_loadu_pd(src.as_ptr().add(i));
        if has_large_angle(x) {
            for j in i..i + 4 {
                *dst.get_unchecked_mut(j) = fast_sin_scalar(*src.get_unchecked(j));
            }
        } else {
            _mm256_storeu_pd(dst.as_mut_ptr().add(i), fast_sin_avx4(x));
        }
        i += 4;
    }
    while i < n {
        *dst.get_unchecked_mut(i) = fast_sin_scalar(*src.get_unchecked(i));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn cos_avx2_batch(src: &[f64], dst: &mut [f64]) {
    let n = src.len();
    let mut i = 0;
    while i + 4 <= n {
        let x = _mm256_loadu_pd(src.as_ptr().add(i));
        if has_large_angle(x) {
            for j in i..i + 4 {
                *dst.get_unchecked_mut(j) = fast_cos_scalar(*src.get_unchecked(j));
            }
        } else {
            _mm256_storeu_pd(dst.as_mut_ptr().add(i), fast_cos_avx4(x));
        }
        i += 4;
    }
    while i < n {
        *dst.get_unchecked_mut(i) = fast_cos_scalar(*src.get_unchecked(i));
        i += 1;
    }
}

/// Public entry point for sin batch
pub fn sin_batch(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());
    let n = src.len();
    if n < SIMD_THRESHOLD {
        for i in 0..n {
            dst[i] = fast_sin_scalar(src[i]);
        }
        return;
    }
    if has_avx2_fma() {
        if n >= PAR_SIMD_THRESHOLD && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            let chunk_size = (n / (rayon::current_num_threads() * 4)).max(4096);
            dst.par_chunks_mut(chunk_size)
                .zip(src.par_chunks(chunk_size))
                .for_each(|(d_chunk, s_chunk)| unsafe { sin_avx2_batch(s_chunk, d_chunk) });
        } else {
            unsafe { sin_avx2_batch(src, dst) };
        }
    } else {
        for i in 0..n {
            dst[i] = fast_sin_scalar(src[i]);
        }
    }
}

/// Public entry point for cos batch
pub fn cos_batch(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());
    let n = src.len();
    if n < SIMD_THRESHOLD {
        for i in 0..n {
            dst[i] = fast_cos_scalar(src[i]);
        }
        return;
    }
    if has_avx2_fma() {
        if n >= PAR_SIMD_THRESHOLD && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            let chunk_size = (n / (rayon::current_num_threads() * 4)).max(4096);
            dst.par_chunks_mut(chunk_size)
                .zip(src.par_chunks(chunk_size))
                .for_each(|(d_chunk, s_chunk)| unsafe { cos_avx2_batch(s_chunk, d_chunk) });
        } else {
            unsafe { cos_avx2_batch(src, dst) };
        }
    } else {
        for i in 0..n {
            dst[i] = fast_cos_scalar(src[i]);
        }
    }
}

// ============================================================
// AVX2 exp
// ============================================================

const LOG2E: f64 = std::f64::consts::LOG2_E;
const LN2_HI: f64 = 0.69314718036912381649017333984375;
const LN2_LO: f64 = 1.90821492927058770002e-10;

const EXP_C2: f64 = 0.5;
const EXP_C3: f64 = 1.66666666666666657415e-01;
const EXP_C4: f64 = 4.16666666666666643537e-02;
const EXP_C5: f64 = 8.33333333333333321768e-03;
const EXP_C6: f64 = 1.38888888888888894697e-03;
const EXP_C7: f64 = 1.98412698412698412534e-04;
const EXP_C8: f64 = 2.48015873015873015705e-05;
const EXP_C9: f64 = 2.75573192239858906526e-06;
const EXP_C10: f64 = 2.75573192239858906526e-07;

#[inline(always)]
pub(crate) fn fast_exp_scalar(x: f64) -> f64 {
    if x.is_nan() { return f64::NAN; }
    if x > 709.782712893384 { return f64::INFINITY; }
    if x < -745.1332191019417 { return 0.0; }
    let k_f = (x * LOG2E).round();
    let k = k_f as i64;
    let r = k_f.mul_add(-LN2_LO, k_f.mul_add(-LN2_HI, x));
    let p = r.mul_add(r.mul_add(r.mul_add(r.mul_add(r.mul_add(r.mul_add(r.mul_add(r.mul_add(EXP_C10, EXP_C9), EXP_C8), EXP_C7), EXP_C6), EXP_C5), EXP_C4), EXP_C3), EXP_C2);
    let poly = 1.0 + r * (1.0 + r * p);
    let biased = k + 1023;
    if biased == 2047 {
        // 2^1024 overflows f64: compute poly * 2^1023 * 2 instead
        let scale = f64::from_bits(2046u64 << 52);
        return scale * poly * 2.0;
    }
    let scale = if biased >= 1 {
        f64::from_bits((biased as u64) << 52)
    } else if biased >= -51 {
        // Subnormal scale: value = 2^(biased-1023), mantissa = 2^(biased+51)
        f64::from_bits(1u64 << ((biased + 51) as u32))
    } else {
        0.0
    };
    scale * poly
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exp_avx4(x: __m256d) -> __m256d {
    // Range reduction: k = round(x * LOG2E), r = x - k*LN2
    let k_f = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
        _mm256_mul_pd(x, _mm256_set1_pd(LOG2E)),
    );
    let r1 = _mm256_fnmadd_pd(k_f, _mm256_set1_pd(LN2_HI), x);
    let r = _mm256_fnmadd_pd(k_f, _mm256_set1_pd(LN2_LO), r1);

    // 10th order polynomial: 1 + r + r²*p where p = C2 + C3*r + C4*r² + ...
    let r2 = _mm256_mul_pd(r, r);
    let mut p = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP_C10), _mm256_set1_pd(EXP_C9));
    p = _mm256_fmadd_pd(r, p, _mm256_set1_pd(EXP_C8));
    p = _mm256_fmadd_pd(r, p, _mm256_set1_pd(EXP_C7));
    p = _mm256_fmadd_pd(r, p, _mm256_set1_pd(EXP_C6));
    p = _mm256_fmadd_pd(r, p, _mm256_set1_pd(EXP_C5));
    p = _mm256_fmadd_pd(r, p, _mm256_set1_pd(EXP_C4));
    p = _mm256_fmadd_pd(r, p, _mm256_set1_pd(EXP_C3));
    p = _mm256_fmadd_pd(r, p, _mm256_set1_pd(EXP_C2));
    // poly = 1 + r + r²*p
    let r2p = _mm256_mul_pd(r2, p);
    let poly = _mm256_add_pd(_mm256_add_pd(_mm256_set1_pd(1.0), r), r2p);

    // Scale by 2^k via bit manipulation (normal or subnormal encoding)
    let k_i32 = _mm256_cvtpd_epi32(k_f);
    let biased32 = _mm_add_epi32(k_i32, _mm_set1_epi32(1023));
    let biased = _mm256_cvtepi32_epi64(biased32);
    let normal_bits = _mm256_slli_epi64::<52>(biased);
    let shift = _mm256_add_epi64(biased, _mm256_set1_epi64x(51));
    let sub_bits = _mm256_sllv_epi64(_mm256_set1_epi64x(1), shift);
    let use_normal = _mm256_cmpgt_epi64(biased, _mm256_setzero_si256());
    // k = 1024: 2^1024 overflows f64, use 2^1023 and double afterwards
    let is_max_k = _mm256_cmpeq_epi64(biased, _mm256_set1_epi64x(2047));
    let maxk_bits = _mm256_slli_epi64::<52>(_mm256_sub_epi64(biased, _mm256_set1_epi64x(1)));
    let normal_bits = _mm256_blendv_pd(
        _mm256_castsi256_pd(normal_bits),
        _mm256_castsi256_pd(maxk_bits),
        _mm256_castsi256_pd(is_max_k),
    );
    let two_k = _mm256_blendv_pd(
        _mm256_castsi256_pd(sub_bits),
        normal_bits,
        _mm256_castsi256_pd(use_normal),
    );
    let y = _mm256_mul_pd(poly, two_k);
    _mm256_blendv_pd(y, _mm256_add_pd(y, y), _mm256_castsi256_pd(is_max_k))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_avx2_batch(src: &[f64], dst: &mut [f64]) {
    let n = src.len();
    let hi = _mm256_set1_pd(709.782712893384);
    let lo = _mm256_set1_pd(-745.1332191019417);
    let zero = _mm256_setzero_pd();
    let inf = _mm256_set1_pd(f64::INFINITY);
    let nan_pat = _mm256_set1_pd(f64::NAN);
    let mut i = 0;
    while i + 4 <= n {
        let x = _mm256_loadu_pd(src.as_ptr().add(i));
        // Keep the reduction in safe range; special cases fixed up below
        let clamped = _mm256_max_pd(_mm256_min_pd(hi, x), lo);
        let y = exp_avx4(clamped);
        let ov = _mm256_cmp_pd(x, hi, _CMP_GT_OQ);
        let uf = _mm256_cmp_pd(x, lo, _CMP_LT_OQ);
        let nb = _mm256_cmp_pd(x, x, _CMP_UNORD_Q);
        let y = _mm256_blendv_pd(y, inf, ov);
        let y = _mm256_blendv_pd(y, zero, uf);
        let y = _mm256_blendv_pd(y, nan_pat, nb);
        _mm256_storeu_pd(dst.as_mut_ptr().add(i), y);
        i += 4;
    }
    while i < n {
        *dst.get_unchecked_mut(i) = fast_exp_scalar(*src.get_unchecked(i));
        i += 1;
    }
}

pub fn exp_batch(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());
    let n = src.len();
    if n < SIMD_THRESHOLD {
        for i in 0..n {
            dst[i] = fast_exp_scalar(src[i]);
        }
        return;
    }
    if has_avx2_fma() {
        if n >= PAR_SIMD_THRESHOLD && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            let chunk_size = (n / (rayon::current_num_threads() * 4)).max(4096);
            dst.par_chunks_mut(chunk_size)
                .zip(src.par_chunks(chunk_size))
                .for_each(|(d_chunk, s_chunk)| unsafe { exp_avx2_batch(s_chunk, d_chunk) });
        } else {
            unsafe { exp_avx2_batch(src, dst) };
        }
    } else {
        for i in 0..n {
            dst[i] = fast_exp_scalar(src[i]);
        }
    }
}

// ============================================================
// SIMD mse_loss: fused single-pass
// ============================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mse_loss_avx2(pred: &[f64], target: &[f64]) -> f64 {
    let n = pred.len();
    let mut sum = _mm256_setzero_pd();
    let mut i = 0;
    while i + 4 <= n {
        let p = _mm256_loadu_pd(pred.as_ptr().add(i));
        let t = _mm256_loadu_pd(target.as_ptr().add(i));
        let diff = _mm256_sub_pd(p, t);
        let sq = _mm256_mul_pd(diff, diff);
        sum = _mm256_add_pd(sum, sq);
        i += 4;
    }
    // Horizontal sum
    let hi = _mm256_extractf128_pd(sum, 1);
    let lo = _mm256_castpd256_pd128(sum);
    let h = _mm_add_pd(hi, lo);
    let h2 = _mm_add_pd(h, _mm_unpackhi_pd(h, h));
    let mut result = _mm_cvtsd_f64(h2);
    // Tail
    while i < n {
        let diff = pred[i] - target[i];
        result += diff * diff;
        i += 1;
    }
    result / n as f64
}

pub fn mse_loss_batch(pred: &[f64], target: &[f64]) -> f64 {
    assert_eq!(pred.len(), target.len());
    let n = pred.len();
    if n < SIMD_THRESHOLD {
        let mut sum = 0.0;
        for i in 0..n {
            let diff = pred[i] - target[i];
            sum += diff * diff;
        }
        return sum / n as f64;
    }
    if has_avx2_fma() {
        unsafe { mse_loss_avx2(pred, target) }
    } else {
        let mut sum = 0.0;
        for i in 0..n {
            let diff = pred[i] - target[i];
            sum += diff * diff;
        }
        sum / n as f64
    }
}

// ============================================================
// SIMD sigmoid: 1/(1+exp(-x)), uses exp_avx4
// ============================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sigmoid_avx4(x: __m256d) -> __m256d {
    let neg_x = _mm256_sub_pd(_mm256_setzero_pd(), x);
    let clamped = _mm256_max_pd(_mm256_min_pd(neg_x, _mm256_set1_pd(709.78)), _mm256_set1_pd(-708.39));
    let e = exp_avx4(clamped);
    let one = _mm256_set1_pd(1.0);
    let denom = _mm256_add_pd(one, e);
    _mm256_div_pd(one, denom)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sigmoid_avx2_batch(src: &[f64], dst: &mut [f64]) {
    let n = src.len();
    let mut i = 0;
    while i + 4 <= n {
        let x = _mm256_loadu_pd(src.as_ptr().add(i));
        let y = sigmoid_avx4(x);
        _mm256_storeu_pd(dst.as_mut_ptr().add(i), y);
        i += 4;
    }
    while i < n {
        *dst.get_unchecked_mut(i) = 1.0 / (1.0 + fast_exp_scalar(-*src.get_unchecked(i)));
        i += 1;
    }
}

pub fn sigmoid_batch(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());
    let n = src.len();
    if n < SIMD_THRESHOLD {
        for i in 0..n {
            dst[i] = 1.0 / (1.0 + fast_exp_scalar(-src[i]));
        }
        return;
    }
    if has_avx2_fma() {
        unsafe { sigmoid_avx2_batch(src, dst) };
    } else {
        for i in 0..n {
            dst[i] = 1.0 / (1.0 + fast_exp_scalar(-src[i]));
        }
    }
}

// ============================================================
// SIMD softmax: fused max→exp→sum→normalize
// ============================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_avx2_f64(src: &[f64], dst: &mut [f64]) {
    let n = src.len();
    // Pass 1: find max
    let mut max_vec = _mm256_set1_pd(f64::NEG_INFINITY);
    let mut i = 0;
    while i + 4 <= n {
        let v = _mm256_loadu_pd(src.as_ptr().add(i));
        max_vec = _mm256_max_pd(max_vec, v);
        i += 4;
    }
    let mut max_val = {
        let hi = _mm256_extractf128_pd(max_vec, 1);
        let lo = _mm256_castpd256_pd128(max_vec);
        let h = _mm_add_pd(hi, lo);
        let h2 = _mm_add_pd(h, _mm_unpackhi_pd(h, h));
        _mm_cvtsd_f64(h2)
    };
    while i < n {
        if src[i] > max_val { max_val = src[i]; }
        i += 1;
    }
    let max_broadcast = _mm256_set1_pd(max_val);

    // Pass 2: exp(x - max) and accumulate sum
    let mut sum_vec = _mm256_setzero_pd();
    i = 0;
    while i + 4 <= n {
        let v = _mm256_loadu_pd(src.as_ptr().add(i));
        let shifted = _mm256_sub_pd(v, max_broadcast);
        let clamped = _mm256_max_pd(_mm256_min_pd(shifted, _mm256_set1_pd(709.78)), _mm256_set1_pd(-708.39));
        let e = exp_avx4(clamped);
        _mm256_storeu_pd(dst.as_mut_ptr().add(i), e);
        sum_vec = _mm256_add_pd(sum_vec, e);
        i += 4;
    }
    let mut sum = {
        let hi = _mm256_extractf128_pd(sum_vec, 1);
        let lo = _mm256_castpd256_pd128(sum_vec);
        let h = _mm_add_pd(hi, lo);
        let h2 = _mm_add_pd(h, _mm_unpackhi_pd(h, h));
        _mm_cvtsd_f64(h2)
    };
    while i < n {
        let e = fast_exp_scalar(src[i] - max_val);
        dst[i] = e;
        sum += e;
        i += 1;
    }

    // Pass 3: normalize
    let inv_sum = _mm256_set1_pd(1.0 / sum);
    i = 0;
    while i + 4 <= n {
        let v = _mm256_loadu_pd(dst.as_ptr().add(i));
        _mm256_storeu_pd(dst.as_mut_ptr().add(i), _mm256_mul_pd(v, inv_sum));
        i += 4;
    }
    while i < n {
        *dst.get_unchecked_mut(i) *= 1.0 / sum;
        i += 1;
    }
}

pub fn softmax_batch(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());
    let n = src.len();
    if n < SIMD_THRESHOLD {
        let max_val = src.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0;
        for i in 0..n {
            let e = fast_exp_scalar(src[i] - max_val);
            dst[i] = e;
            sum += e;
        }
        let inv = 1.0 / sum;
        for i in 0..n { dst[i] *= inv; }
        return;
    }
    if has_avx2_fma() {
        unsafe { softmax_avx2_f64(src, dst) };
    } else {
        let max_val = src.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0;
        for i in 0..n {
            let e = fast_exp_scalar(src[i] - max_val);
            dst[i] = e;
            sum += e;
        }
        let inv = 1.0 / sum;
        for i in 0..n { dst[i] *= inv; }
    }
}

// ============================================================
// SIMD log: minimax polynomial approximation of ln(x)
// ============================================================

const LN2: f64 = std::f64::consts::LN_2;

/// Cody-Waite style log: range reduce to [1,2), use u = f/(2+f) minimax.
/// ln(1+f) = 2u + 2u³/3 + 2u⁵/5 + 2u⁷/7 + 2u⁹/9, where u = f/(2+f).
/// This converges ~3x faster than raw Maclaurin because u < 1/3.
#[inline(always)]
pub(crate) fn fast_log_scalar(x: f64) -> f64 {
    if x.is_nan() { return f64::NAN; }
    if x == 0.0 { return f64::NEG_INFINITY; }
    if x < 0.0 { return f64::NAN; }
    if x == f64::INFINITY { return f64::INFINITY; }

    let mut x = x;
    let mut bits = x.to_bits();
    let mut sub = false;
    if ((bits >> 52) & 0x7FF) == 0 {
        // Subnormal: scale by 2^64 (exact), correct below
        x *= 18446744073709551616.0;
        sub = true;
        bits = x.to_bits();
    }
    let exp_raw = ((bits >> 52) & 0x7FF) as i64;
    let mantissa = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    let exp = exp_raw - 1023;

    let f = mantissa - 1.0;
    let u = f / (2.0 + f);
    let u2 = u * u;
    // Horner: 2u * (1 + u²/3 + u⁴/5 + ... + u^32/33), truncation ~3e-19 at u=1/3
    let p = 1.0 + u2 * (1.0/3.0 + u2 * (0.2 + u2 * (1.0/7.0 + u2 * (1.0/9.0
        + u2 * (1.0/11.0 + u2 * (1.0/13.0 + u2 * (1.0/15.0 + u2 * (1.0/17.0
        + u2 * (1.0/19.0 + u2 * (1.0/21.0 + u2 * (1.0/23.0 + u2 * (1.0/25.0
        + u2 * (1.0/27.0 + u2 * (1.0/29.0 + u2 * (1.0/31.0
        + u2 * (1.0/33.0))))))))))))))));
    let log_mantissa = 2.0 * u * p;

    let mut y = (exp as f64) * LN2 + log_mantissa;
    if sub {
        y -= 64.0 * LN2;
    }
    y
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn log_avx4(x: __m256d) -> __m256d {
    let bits = _mm256_castpd_si256(x);

    // Special-case masks from the input
    let mag_mask = _mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFFu64 as i64);
    let sign_bit = _mm256_set1_epi64x(i64::MIN);
    let mag = _mm256_and_si256(bits, mag_mask);
    let sgn = _mm256_and_si256(bits, sign_bit);
    let inf_bits = _mm256_set1_epi64x(0x7FF0_0000_0000_0000u64 as i64);
    let is_zero = _mm256_cmpeq_epi64(mag, _mm256_setzero_si256());
    let is_inf = _mm256_cmpeq_epi64(mag, inf_bits);
    let is_nan = _mm256_cmpgt_epi64(mag, inf_bits);
    let is_neg = _mm256_andnot_si256(is_zero, sgn);
    let exp_raw_bits = _mm256_srli_epi64::<52>(mag);
    let is_sub = _mm256_andnot_si256(is_zero, _mm256_cmpeq_epi64(exp_raw_bits, _mm256_setzero_si256()));
    let bad = _mm256_or_si256(_mm256_or_si256(is_zero, is_neg), _mm256_or_si256(is_nan, is_inf));

    // Normalize subnormals by 2^64 (exact); park bad lanes at 1.0 for the poly
    let x64 = _mm256_mul_pd(x, _mm256_set1_pd(18446744073709551616.0));
    let xa = _mm256_blendv_pd(x, x64, _mm256_castsi256_pd(is_sub));
    let xs = _mm256_blendv_pd(xa, _mm256_set1_pd(1.0), _mm256_castsi256_pd(bad));
    let bits = _mm256_castpd_si256(xs);

    // Extract exponent — must preserve [a,b,c,d] element order to match mantissa
    let exp_raw = _mm256_srli_epi64::<52>(bits);
    let lo = _mm256_castsi256_si128(exp_raw);
    let hi = _mm256_extracti128_si256::<1>(exp_raw);
    // Shuffle 0xD8: [elem0, elem2, elem1, elem3] — puts exp_a/exp_b in low 2 i32
    let lo_shuf = _mm_shuffle_epi32::<0xD8>(lo);
    let hi_shuf = _mm_shuffle_epi32::<0xD8>(hi);
    // _mm_cvtepi32_pd converts low 2 i32 → 2x f64
    let exp_lo_f64 = _mm_cvtepi32_pd(lo_shuf);
    let exp_hi_f64 = _mm_cvtepi32_pd(hi_shuf);
    let exp_lo_256 = _mm256_castpd128_pd256(exp_lo_f64);
    let exp_f64 = _mm256_insertf128_pd::<1>(exp_lo_256, exp_hi_f64);
    let exp_f64 = _mm256_sub_pd(exp_f64, _mm256_set1_pd(1023.0));

    // Extract mantissa: mask to [0, 0x000FFFFFFFFFFFFF], OR with 0x3FF0000000000000
    let mantissa_mask = _mm256_set1_epi64x(0x000F_FFFF_FFFF_FFFFu64 as i64);
    let one_bits = _mm256_set1_epi64x(0x3FF0_0000_0000_0000u64 as i64);
    let mantissa_bits = _mm256_or_si256(_mm256_and_si256(bits, mantissa_mask), one_bits);
    let mantissa = _mm256_castsi256_pd(mantissa_bits);

    // f = mantissa - 1, u = f / (2 + f)
    let f = _mm256_sub_pd(mantissa, _mm256_set1_pd(1.0));
    let u = _mm256_div_pd(f, _mm256_add_pd(f, _mm256_set1_pd(2.0)));

    // Horner polynomial in u²: 2u * (1 + u²/3 + u⁴/5 + ... + u³²/33)
    let u2 = _mm256_mul_pd(u, u);

    // Horner in u² descending from 1/33: 1 + u²/3 + u⁴/5 + ... + u³²/33)
    let mut p = _mm256_fmadd_pd(u2, _mm256_set1_pd(1.0 / 33.0), _mm256_set1_pd(1.0 / 31.0));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(1.0 / 29.0));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(1.0 / 27.0));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(1.0 / 25.0));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(1.0 / 23.0));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(1.0 / 21.0));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(1.0 / 19.0));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(1.0 / 17.0));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(1.0 / 15.0));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(1.0 / 13.0));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(1.0 / 11.0));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(1.0 / 9.0));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(1.0 / 7.0));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(0.2));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(1.0 / 3.0));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(1.0));

    let log_mantissa = _mm256_mul_pd(_mm256_mul_pd(u, _mm256_set1_pd(2.0)), p);

    let mut y = _mm256_fmadd_pd(exp_f64, _mm256_set1_pd(LN2), log_mantissa);
    // Subnormal correction: ln(x) = ln(x * 2^64) - 64*ln2
    let corr = _mm256_and_pd(_mm256_set1_pd(-64.0 * LN2), _mm256_castsi256_pd(is_sub));
    y = _mm256_add_pd(y, corr);
    // Fixups (order matters: -inf last so it lands on NaN)
    let y = _mm256_blendv_pd(y, _mm256_set1_pd(f64::NEG_INFINITY), _mm256_castsi256_pd(is_zero));
    let y = _mm256_blendv_pd(y, _mm256_set1_pd(f64::INFINITY), _mm256_castsi256_pd(is_inf));
    let y = _mm256_blendv_pd(y, _mm256_set1_pd(f64::NAN), _mm256_castsi256_pd(is_neg));
    let y = _mm256_blendv_pd(y, _mm256_set1_pd(f64::NAN), _mm256_castsi256_pd(is_nan));
    y
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn log_avx2_batch(src: &[f64], dst: &mut [f64]) {
    let n = src.len();
    let mut i = 0;
    while i + 4 <= n {
        let x = _mm256_loadu_pd(src.as_ptr().add(i));
        let y = log_avx4(x);
        _mm256_storeu_pd(dst.as_mut_ptr().add(i), y);
        i += 4;
    }
    while i < n {
        *dst.get_unchecked_mut(i) = fast_log_scalar(*src.get_unchecked(i));
        i += 1;
    }
}

pub fn log_batch(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());
    let n = src.len();
    if n < SIMD_THRESHOLD {
        for i in 0..n {
            dst[i] = fast_log_scalar(src[i]);
        }
        return;
    }
    if has_avx2_fma() {
        if n >= PAR_SIMD_THRESHOLD && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            let chunk_size = (n / (rayon::current_num_threads() * 4)).max(4096);
            dst.par_chunks_mut(chunk_size)
                .zip(src.par_chunks(chunk_size))
                .for_each(|(d_chunk, s_chunk)| unsafe { log_avx2_batch(s_chunk, d_chunk) });
        } else {
            unsafe { log_avx2_batch(src, dst) };
        }
    } else {
        for i in 0..n {
            dst[i] = fast_log_scalar(src[i]);
        }
    }
}

// ============================================================
// SIMD tanh: small-|x| Taylor + exp-rational for the rest
// ============================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fast_tanh_avx4(x: __m256d) -> __m256d {
    // |x| <= 1/8: Taylor x - x^3/3 + 2x^5/15 - 17x^7/315 + 62x^9/2835
    //             - 1382x^11/155925 (truncation 4.3e-14 relative at 1/8)
    let abs_mask = _mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFFu64 as i64);
    let ax = _mm256_and_pd(x, _mm256_castsi256_pd(abs_mask));
    let small = _mm256_cmp_pd(ax, _mm256_set1_pd(0.125), _CMP_LE_OQ);

    let t = _mm256_mul_pd(x, x);
    let mut q = _mm256_set1_pd(1382.0 / 155925.0);
    q = _mm256_fnmadd_pd(t, q, _mm256_set1_pd(62.0 / 2835.0));
    q = _mm256_fnmadd_pd(t, q, _mm256_set1_pd(17.0 / 315.0));
    q = _mm256_fnmadd_pd(t, q, _mm256_set1_pd(2.0 / 15.0));
    q = _mm256_fnmadd_pd(t, q, _mm256_set1_pd(1.0 / 3.0));
    let small_y = _mm256_mul_pd(x, _mm256_fnmadd_pd(t, q, _mm256_set1_pd(1.0)));

    // |x| > 1/8: tanh(x) = 1 - 2/(e^{2x}+1).
    // exp must be clamped like exp_avx2_batch (raw exp_avx4 has no overflow
    // guard: k=1025 -> biased 2048 -> sign bit -> -0.0); clamping to the
    // finite exp range is enough: 1 - 2/(exp(709.78)+1) rounds to 1.0 and
    // 1 - 2/(exp(-745.13)+1) rounds to -1.0 exactly in f64.
    let twox = _mm256_add_pd(x, x);
    let hi = _mm256_set1_pd(709.782712893384);
    let lo = _mm256_set1_pd(-745.1332191019417);
    let clamped = _mm256_max_pd(_mm256_min_pd(hi, twox), lo);
    let e = exp_avx4(clamped);
    let big_y = _mm256_fnmadd_pd(
        _mm256_div_pd(_mm256_set1_pd(2.0), _mm256_add_pd(e, _mm256_set1_pd(1.0))),
        _mm256_set1_pd(1.0),
        _mm256_set1_pd(1.0),
    );

    let y = _mm256_blendv_pd(big_y, small_y, small);
    // NaN input: clamp above would land on the -1.0 branch; force NaN
    let nan_mask = _mm256_cmp_pd(x, x, _CMP_UNORD_Q);
    _mm256_blendv_pd(y, _mm256_set1_pd(f64::NAN), nan_mask)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tanh_avx2_batch(src: &[f64], dst: &mut [f64]) {
    let n = src.len();
    let mut i = 0;
    while i + 4 <= n {
        let x = _mm256_loadu_pd(src.as_ptr().add(i));
        let y = fast_tanh_avx4(x);
        _mm256_storeu_pd(dst.as_mut_ptr().add(i), y);
        i += 4;
    }
    while i < n {
        *dst.get_unchecked_mut(i) = src.get_unchecked(i).tanh();
        i += 1;
    }
}

/// Public entry point for tanh batch
pub fn tanh_batch(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());
    let n = src.len();
    if n < SIMD_THRESHOLD {
        for i in 0..n {
            dst[i] = src[i].tanh();
        }
        return;
    }
    if has_avx2_fma() {
        if n >= PAR_SIMD_THRESHOLD && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            let chunk_size = (n / (rayon::current_num_threads() * 4)).max(4096);
            dst.par_chunks_mut(chunk_size)
                .zip(src.par_chunks(chunk_size))
                .for_each(|(d_chunk, s_chunk)| unsafe { tanh_avx2_batch(s_chunk, d_chunk) });
        } else {
            unsafe { tanh_avx2_batch(src, dst) };
        }
    } else {
        for i in 0..n {
            dst[i] = src[i].tanh();
        }
    }
}
