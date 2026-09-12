//! AVX2/FMA vectorized sin/cos for x86_64 (Windows/Linux/macOS).
//! Drop-in replacement for the scalar fast_sin/fast_cos + apply_kernel loop.

use std::arch::x86_64::*;

const TWO_OVER_PI: f64 = std::f64::consts::FRAC_2_PI;
const PI_2_HI: f64 = std::f64::consts::FRAC_PI_2;
const PI_2_LO: f64 = 6.123233995736765886130329661375003507e-17;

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

const SIMD_THRESHOLD: usize = 32768;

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
    if !x.is_finite() {
        return x.sin();
    }
    let q_f = (x * TWO_OVER_PI).round();
    let q = q_f as i64;
    let r = (x - q_f * PI_2_HI) - q_f * PI_2_LO;
    let ps = poly_sin_scalar(r);
    let pc = poly_cos_scalar(r);
    let quad = ((q % 4) + 4) % 4;
    let selected = if (quad & 1) == 0 { ps } else { pc };
    if (quad & 2) != 0 { -selected } else { selected }
}

#[inline(always)]
pub(crate) fn fast_cos_scalar(x: f64) -> f64 {
    if !x.is_finite() {
        return x.cos();
    }
    let q_f = (x * TWO_OVER_PI).round();
    let q = q_f as i64;
    let r = (x - q_f * PI_2_HI) - q_f * PI_2_LO;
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

// AVX2 core: 4 doubles per call, fully branchless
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
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn cos_quadrant_masks(q_i32: __m128i) -> (__m256d, __m256d) {
    let quad = _mm_and_si128(q_i32, _mm_set1_epi32(3));
    let zero = _mm_setzero_si128();
    let bit0 = _mm_and_si128(quad, _mm_set1_epi32(1));
    let swap_mask_32 = _mm_cmpgt_epi32(bit0, zero);
    let bit1 = _mm_and_si128(quad, _mm_set1_epi32(2));
    let xor_32 = _mm_xor_si128(bit0, bit1);
    let sign_mask_32 = _mm_cmpgt_epi32(xor_32, zero);
    let swap_mask_64 = _mm256_cvtepi32_epi64(swap_mask_32);
    let sign_mask_64 = _mm256_cvtepi32_epi64(sign_mask_32);
    (
        _mm256_castsi256_pd(swap_mask_64),
        _mm256_castsi256_pd(sign_mask_64),
    )
}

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

#[target_feature(enable = "avx2,fma")]
unsafe fn sin_avx2_batch(src: &[f64], dst: &mut [f64]) {
    let n = src.len();
    let mut i = 0;
    while i + 4 <= n {
        let x = _mm256_loadu_pd(src.as_ptr().add(i));
        let y = fast_sin_avx4(x);
        _mm256_storeu_pd(dst.as_mut_ptr().add(i), y);
        i += 4;
    }
    while i < n {
        *dst.get_unchecked_mut(i) = fast_sin_scalar(*src.get_unchecked(i));
        i += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn cos_avx2_batch(src: &[f64], dst: &mut [f64]) {
    let n = src.len();
    let mut i = 0;
    while i + 4 <= n {
        let x = _mm256_loadu_pd(src.as_ptr().add(i));
        let y = fast_cos_avx4(x);
        _mm256_storeu_pd(dst.as_mut_ptr().add(i), y);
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
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe { sin_avx2_batch(src, dst) };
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
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe { cos_avx2_batch(src, dst) };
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
    if x < -708.3964185322641 { return 0.0; }
    let k_f = (x * LOG2E).round();
    let k = k_f as i64;
    let r = (x - k_f * LN2_HI) - k_f * LN2_LO;
    let p = r.mul_add(r.mul_add(r.mul_add(r.mul_add(r.mul_add(r.mul_add(r.mul_add(r.mul_add(EXP_C10, EXP_C9), EXP_C8), EXP_C7), EXP_C6), EXP_C5), EXP_C4), EXP_C3), EXP_C2);
    let poly = 1.0 + r * (1.0 + r * p);
    let scale = f64::from_bits(((k + 1023) as u64) << 52);
    scale * poly
}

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

    // Scale by 2^k via bit manipulation
    let k_i32 = _mm256_cvtpd_epi32(k_f);
    let biased = _mm_add_epi32(k_i32, _mm_set1_epi32(1023));
    let biased_i64 = _mm256_cvtepi32_epi64(biased);
    let exp_bits = _mm256_slli_epi64(biased_i64, 52);
    let two_k = _mm256_castsi256_pd(exp_bits);

    _mm256_mul_pd(poly, two_k)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn exp_avx2_batch(src: &[f64], dst: &mut [f64]) {
    let n = src.len();
    let mut i = 0;
    while i + 4 <= n {
        let x = _mm256_loadu_pd(src.as_ptr().add(i));
        // Clamp for overflow/underflow
        let clamped = _mm256_max_pd(_mm256_min_pd(x, _mm256_set1_pd(709.78)), _mm256_set1_pd(-708.39));
        let y = exp_avx4(clamped);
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
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe { exp_avx2_batch(src, dst) };
    } else {
        for i in 0..n {
            dst[i] = fast_exp_scalar(src[i]);
        }
    }
}

// ============================================================
// SIMD mse_loss: fused single-pass
// ============================================================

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
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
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

#[target_feature(enable = "avx2,fma")]
unsafe fn sigmoid_avx4(x: __m256d) -> __m256d {
    let neg_x = _mm256_sub_pd(_mm256_setzero_pd(), x);
    let clamped = _mm256_max_pd(_mm256_min_pd(neg_x, _mm256_set1_pd(709.78)), _mm256_set1_pd(-708.39));
    let e = exp_avx4(clamped);
    let one = _mm256_set1_pd(1.0);
    let denom = _mm256_add_pd(one, e);
    _mm256_div_pd(one, denom)
}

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
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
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
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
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
    if x <= 0.0 { return f64::NAN; }
    if x.is_infinite() { return f64::INFINITY; }
    if x.is_nan() { return f64::NAN; }

    let bits = x.to_bits();
    let exp_raw = ((bits >> 52) & 0x7FF) as i64;
    let mantissa = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    let exp = exp_raw - 1023;

    let f = mantissa - 1.0;
    let u = f / (2.0 + f);
    let u2 = u * u;
    // Horner: 2u * (1 + u²/3 + u⁴/5 + ... + u^18/19)
    let p = 1.0 + u2 * (1.0/3.0 + u2 * (0.2 + u2 * (1.0/7.0 + u2 * (1.0/9.0
        + u2 * (1.0/11.0 + u2 * (1.0/13.0 + u2 * (1.0/15.0 + u2 * (1.0/17.0
        + u2 * (1.0/19.0)))))))));
    let log_mantissa = 2.0 * u * p;

    (exp as f64) * LN2 + log_mantissa
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn log_avx4(x: __m256d) -> __m256d {
    let bits = _mm256_castpd_si256(x);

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

    // Horner polynomial in u²: 2u * (1 + u²/3 + u⁴/5 + ... + u^18/19)
    let u2 = _mm256_mul_pd(u, u);

    let c19 = _mm256_set1_pd(1.0 / 19.0);
    let mut p = _mm256_fmadd_pd(u2, c19, _mm256_set1_pd(1.0 / 17.0));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(1.0 / 15.0));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(1.0 / 13.0));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(1.0 / 11.0));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(1.0 / 9.0));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(1.0 / 7.0));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(0.2));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(1.0 / 3.0));
    p = _mm256_fmadd_pd(u2, p, _mm256_set1_pd(1.0));

    let log_mantissa = _mm256_mul_pd(_mm256_mul_pd(u, _mm256_set1_pd(2.0)), p);

    _mm256_fmadd_pd(exp_f64, _mm256_set1_pd(LN2), log_mantissa)
}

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
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe { log_avx2_batch(src, dst) };
    } else {
        for i in 0..n {
            dst[i] = fast_log_scalar(src[i]);
        }
    }
}
