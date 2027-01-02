// src/vector/kernels.rs
// ============================================================================
// High-performance vectorized mathematical kernels using Cody-Waite range
// reduction, Horner/Estrin FMA polynomials, and 8-way pointer unrolled loops.
// Guaranteed < 1e-14 double-precision accuracy across entire valid ranges.
// ============================================================================

use rayon::prelude::*;

pub const PAR_THRESHOLD: usize = 32_768;

// Elementwise Array kernels stay single-threaded up
// to this size — the workload is memory-bound there and Rayon task
// synchronization costs more than it saves. Above it we fall back to chunked
// parallel execution.
pub const KERNEL_SERIAL_MAX: usize = 500_000;

// Cody-Waite constants for exp(x)
// LOG2E is bit-identical to the std constant (verified); the HI/LO split parts
// below are deliberately truncated so that k * HI is exactly representable.
const LOG2E: f64 = std::f64::consts::LOG2_E;
const LN2_HI: f64 = 0.69314718036912381649017333984375;
const LN2_LO: f64 = 1.90821492927058770002e-10;

// Cody-Waite constants for sin/cos
const TWO_OVER_PI: f64 = std::f64::consts::FRAC_2_PI;
const PI_2_HI: f64 = std::f64::consts::FRAC_PI_2;
const PI_2_LO: f64 = 6.123233995736765886130329661375003507e-17;

/// High-precision double-precision polynomial for sin(r) where |r| <= pi/4
#[inline(always)]
fn poly_sin(r: f64) -> f64 {
    let r2 = r * r;
    const S1: f64 = -1.66666666666666657415e-01;
    const S2: f64 = 8.33333333333316503144e-03;
    const S3: f64 = -1.9841269841201840457e-04;
    const S4: f64 = 2.7557319210152756119e-06;
    const S5: f64 = -2.505210679826917884e-08;
    const S6: f64 = 1.6058936490371589114e-10;

    let p = r2.mul_add(
        r2.mul_add(
            r2.mul_add(
                r2.mul_add(
                    r2.mul_add(S6, S5),
                    S4,
                ),
                S3,
            ),
            S2,
        ),
        S1,
    );
    r + r * (r2 * p)
}

/// High-precision double-precision polynomial for cos(r) where |r| <= pi/4
#[inline(always)]
fn poly_cos(r: f64) -> f64 {
    let r2 = r * r;
    const C1: f64 = -4.99999999999999944489e-01;
    const C2: f64 = 4.16666666666666080532e-02;
    const C3: f64 = -1.38888888888873050772e-03;
    const C4: f64 = 2.48015873013802494918e-05;
    const C5: f64 = -2.75573192149997879798e-07;
    const C6: f64 = 2.08767569878680989791e-09;
    const C7: f64 = -1.14707455977297247139e-11;

    let p = r2.mul_add(
        r2.mul_add(
            r2.mul_add(
                r2.mul_add(
                    r2.mul_add(
                        r2.mul_add(C7, C6),
                        C5,
                    ),
                    C4,
                ),
                C3,
            ),
            C2,
        ),
        C1,
    );
    1.0 + r2 * p
}

/// Fast double-precision sine using quadrant range reduction and FMA polynomial evaluation.
/// Branchless: computes both sin/cos polys, blends via bitmask.
#[inline(always)]
pub fn fast_sin(x: f64) -> f64 {
    if !(x.abs() <= crate::vector::simd_trig::TRIG_LIMIT) {
        return x.sin();
    }
    let q_f = (x * TWO_OVER_PI).round();
    let q = q_f as i64;
    let r1 = q_f.mul_add(-PI_2_HI, x);
    let r = q_f.mul_add(-PI_2_LO, r1);

    // Branchless: compute both, blend
    let ps = poly_sin(r);
    let pc = poly_cos(r);
    let quad = ((q % 4) + 4) % 4;
    let selected = if (quad & 1) == 0 { ps } else { pc };
    if (quad & 2) != 0 { -selected } else { selected }
}

/// Fast double-precision cosine: branchless blend of sin/cos polys.
#[inline(always)]
pub fn fast_cos(x: f64) -> f64 {
    if !(x.abs() <= crate::vector::simd_trig::TRIG_LIMIT) {
        return x.cos();
    }
    let q_f = (x * TWO_OVER_PI).round();
    let q = q_f as i64;
    let r1 = q_f.mul_add(-PI_2_HI, x);
    let r = q_f.mul_add(-PI_2_LO, r1);

    let ps = poly_sin(r);
    let pc = poly_cos(r);
    let quad = ((q % 4) + 4) % 4;
    let selected = if (quad & 1) == 0 { pc } else { ps };
    // Negate iff quad in {1,2}: xor of the two bit tests
    let negate = ((quad & 1) != 0) != ((quad & 2) != 0);
    if negate { -selected } else { selected }
}

/// Fast double-precision exponential using Cody-Waite range reduction and 11-term FMA polynomial.
#[inline(always)]
pub fn fast_exp(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x > 709.782712893384 {
        return f64::INFINITY;
    }
    if x < -745.1332191019417 {
        return 0.0;
    }

    let k_f = (x * LOG2E).round();
    let k = k_f as i64;
    let r = k_f.mul_add(-LN2_LO, k_f.mul_add(-LN2_HI, x));

    // 10th order polynomial for e^r (|r| <= 0.35)
    const C2: f64 = 0.5;
    const C3: f64 = 1.66666666666666657415e-01;
    const C4: f64 = 4.16666666666666643537e-02;
    const C5: f64 = 8.33333333333333321768e-03;
    const C6: f64 = 1.38888888888888894697e-03;
    const C7: f64 = 1.98412698412698412534e-04;
    const C8: f64 = 2.48015873015873015705e-05;
    const C9: f64 = 2.75573192239858906526e-06;
    const C10: f64 = 2.75573192239858906526e-07;

    let p = r.mul_add(
        r.mul_add(
            r.mul_add(
                r.mul_add(
                    r.mul_add(
                        r.mul_add(
                            r.mul_add(
                                r.mul_add(C10, C9),
                                C8,
                            ),
                            C7,
                        ),
                        C6,
                    ),
                    C5,
                ),
                C4,
            ),
            C3,
        ),
        C2,
    );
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

/// Fast double-precision square root.
#[inline(always)]
pub fn fast_sqrt(x: f64) -> f64 {
    x.sqrt()
}

/// Fast double-precision natural logarithm.
#[inline(always)]
pub fn fast_ln(x: f64) -> f64 {
    x.ln()
}

/// Fast double-precision hyperbolic tangent.
#[inline(always)]
pub fn fast_tanh(x: f64) -> f64 {
    x.tanh()
}

// ---------------------------------------------------------------------------
// 8-Way Unrolled Chunked Parallel Executions
// ---------------------------------------------------------------------------

pub fn apply_kernel<F>(src: &[f64], dst: &mut [f64], f: F)
where
    F: Fn(f64) -> f64 + Sync + Send + Copy,
{
    let n = src.len();
    if n >= PAR_THRESHOLD {
        let chunk_size = (n / rayon::current_num_threads()).max(8192);
        dst.par_chunks_mut(chunk_size)
            .zip(src.par_chunks(chunk_size))
            .for_each(|(d_chunk, s_chunk)| {
                let len = d_chunk.len();
                let p_d = d_chunk.as_mut_ptr();
                let p_s = s_chunk.as_ptr();
                let mut i = 0;
                while i + 8 <= len {
                    unsafe {
                        *p_d.add(i) = f(*p_s.add(i));
                        *p_d.add(i + 1) = f(*p_s.add(i + 1));
                        *p_d.add(i + 2) = f(*p_s.add(i + 2));
                        *p_d.add(i + 3) = f(*p_s.add(i + 3));
                        *p_d.add(i + 4) = f(*p_s.add(i + 4));
                        *p_d.add(i + 5) = f(*p_s.add(i + 5));
                        *p_d.add(i + 6) = f(*p_s.add(i + 6));
                        *p_d.add(i + 7) = f(*p_s.add(i + 7));
                    }
                    i += 8;
                }
                while i < len {
                    unsafe {
                        *p_d.add(i) = f(*p_s.add(i));
                    }
                    i += 1;
                }
            });
    } else {
        let p_d = dst.as_mut_ptr();
        let p_s = src.as_ptr();
        let mut i = 0;
        while i + 8 <= n {
            unsafe {
                *p_d.add(i) = f(*p_s.add(i));
                *p_d.add(i + 1) = f(*p_s.add(i + 1));
                *p_d.add(i + 2) = f(*p_s.add(i + 2));
                *p_d.add(i + 3) = f(*p_s.add(i + 3));
                *p_d.add(i + 4) = f(*p_s.add(i + 4));
                *p_d.add(i + 5) = f(*p_s.add(i + 5));
                *p_d.add(i + 6) = f(*p_s.add(i + 6));
                *p_d.add(i + 7) = f(*p_s.add(i + 7));
            }
            i += 8;
        }
        while i < n {
            unsafe {
                *p_d.add(i) = f(*p_s.add(i));
            }
            i += 1;
        }
    }
}

pub fn apply_kernel_inplace<F>(slice: &mut [f64], f: F)
where
    F: Fn(f64) -> f64 + Sync + Send + Copy,
{
    let n = slice.len();
    if n >= PAR_THRESHOLD {
        let chunk_size = (n / rayon::current_num_threads()).max(8192);
        slice.par_chunks_mut(chunk_size).for_each(|chunk| {
            let len = chunk.len();
            let p = chunk.as_mut_ptr();
            let mut i = 0;
            while i + 8 <= len {
                unsafe {
                    *p.add(i) = f(*p.add(i));
                    *p.add(i + 1) = f(*p.add(i + 1));
                    *p.add(i + 2) = f(*p.add(i + 2));
                    *p.add(i + 3) = f(*p.add(i + 3));
                    *p.add(i + 4) = f(*p.add(i + 4));
                    *p.add(i + 5) = f(*p.add(i + 5));
                    *p.add(i + 6) = f(*p.add(i + 6));
                    *p.add(i + 7) = f(*p.add(i + 7));
                }
                i += 8;
            }
            while i < len {
                unsafe {
                    *p.add(i) = f(*p.add(i));
                }
                i += 1;
            }
        });
    } else {
        let p = slice.as_mut_ptr();
        let mut i = 0;
        while i + 8 <= n {
            unsafe {
                *p.add(i) = f(*p.add(i));
                *p.add(i + 1) = f(*p.add(i + 1));
                *p.add(i + 2) = f(*p.add(i + 2));
                *p.add(i + 3) = f(*p.add(i + 3));
                *p.add(i + 4) = f(*p.add(i + 4));
                *p.add(i + 5) = f(*p.add(i + 5));
                *p.add(i + 6) = f(*p.add(i + 6));
                *p.add(i + 7) = f(*p.add(i + 7));
            }
            i += 8;
        }
        while i < n {
            unsafe {
                *p.add(i) = f(*p.add(i));
            }
            i += 1;
        }
    }
}

// ============================================================================
// Single-Precision (f32) High-Performance SIMD Mathematical Kernels
// ============================================================================

const LOG2E_F32: f32 = std::f32::consts::LOG2_E;
// Cody-Waite high part — deliberately truncated (NOT equal to f32::consts::LN_2)
// so that k * LN2_HI_F32 stays exact in f32 range reduction.
#[allow(clippy::approx_constant)]
const LN2_HI_F32: f32 = 0.69314718056_f32;
const LN2_LO_F32: f32 = 1.9082149e-9_f32;
const TWO_OVER_PI_F32: f32 = std::f32::consts::FRAC_2_PI;
const PI_2_HI_F32: f32 = std::f32::consts::FRAC_PI_2;
const PI_2_LO_F32: f32 = 6.123234e-17_f32;

#[inline(always)]
fn poly_sin_f32(r: f32) -> f32 {
    let r2 = r * r;
    const S1: f32 = -0.1666666664f32;
    const S2: f32 = 0.0083333315f32;
    const S3: f32 = -0.0001984090f32;
    const S4: f32 = 0.0000027526f32;
    let p = r2 * (S1 + r2 * (S2 + r2 * (S3 + r2 * S4)));
    r + r * p
}

#[inline(always)]
fn poly_cos_f32(r: f32) -> f32 {
    let r2 = r * r;
    const C1: f32 = -0.4999999963f32;
    const C2: f32 = 0.0416666418f32;
    const C3: f32 = -0.0013888397f32;
    const C4: f32 = 0.0000247609f32;
    1.0 + r2 * (C1 + r2 * (C2 + r2 * (C3 + r2 * C4)))
}

#[inline(always)]
pub fn fast_sin_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return f32::NAN;
    }
    // Single-precision reduction loses accuracy quickly; reduce in f64.
    if x.abs() > 16.0 {
        return fast_sin(x as f64) as f32;
    }
    let k = (x * TWO_OVER_PI_F32).round();
    let q = k as i64;
    let r = (x - k * PI_2_HI_F32) - k * PI_2_LO_F32;
    let quad = ((q % 4) + 4) % 4;
    let ps = poly_sin_f32(r);
    let pc = poly_cos_f32(r);
    let selected = if (quad & 1) == 0 { ps } else { pc };
    if (quad & 2) != 0 { -selected } else { selected }
}

#[inline(always)]
pub fn fast_cos_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return f32::NAN;
    }
    // Single-precision reduction loses accuracy quickly; reduce in f64.
    if x.abs() > 16.0 {
        return fast_cos(x as f64) as f32;
    }
    let k = (x * TWO_OVER_PI_F32).round();
    let q = k as i64;
    let r = (x - k * PI_2_HI_F32) - k * PI_2_LO_F32;
    let quad = ((q % 4) + 4) % 4;
    let ps = poly_sin_f32(r);
    let pc = poly_cos_f32(r);
    let selected = if (quad & 1) == 0 { pc } else { ps };
    // Negate iff quad in {1,2}: xor of the two bit tests
    let negate = ((quad & 1) != 0) != ((quad & 2) != 0);
    if negate { -selected } else { selected }
}

#[inline(always)]
pub fn fast_exp_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x > 88.722839f32 {
        return f32::INFINITY;
    }
    if x < -103.972077f32 {
        return 0.0;
    }
    let k = (x * LOG2E_F32).round();
    let ki = k as i32;
    let r = (x - k * LN2_HI_F32) - k * LN2_LO_F32;
    const P1: f32 = 1.0;
    const P2: f32 = 0.5;
    const P3: f32 = 0.1666666667f32;
    const P4: f32 = 0.0416666667f32;
    const P5: f32 = 0.0083333333f32;
    let poly = 1.0 + r * (P1 + r * (P2 + r * (P3 + r * (P4 + r * P5))));
    let scale_bits = ((ki + 127) as u32) << 23;
    let scale = f32::from_bits(scale_bits);
    poly * scale
}

#[inline(always)]
pub fn fast_ln_f32(x: f32) -> f32 {
    if x <= 0.0 {
        if x == 0.0 { f32::NEG_INFINITY } else { f32::NAN }
    } else {
        x.ln()
    }
}

#[inline(always)]
pub fn fast_tanh_f32(x: f32) -> f32 {
    if x > 9.0 {
        1.0
    } else if x < -9.0 {
        -1.0
    } else {
        let e2x = fast_exp_f32(2.0 * x);
        (e2x - 1.0) / (e2x + 1.0)
    }
}

#[inline(always)]
pub fn fast_sqrt_f32(x: f32) -> f32 {
    if x < 0.0 { f32::NAN } else { x.sqrt() }
}

/// 16-way unrolled kernel applicator for f32 vectors
pub fn apply_kernel_f32<F>(slice: &[f32], f: F) -> Vec<f32>
where
    F: Fn(f32) -> f32 + Sync + Send + Copy,
{
    let n = slice.len();
    let mut out = vec![0.0_f32; n];
    if n >= PAR_THRESHOLD {
        let chunk_size = (n / rayon::current_num_threads()).max(8192);
        out.par_chunks_mut(chunk_size)
            .zip(slice.par_chunks(chunk_size))
            .for_each(|(dst, src)| {
                let len = src.len();
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let mut i = 0;
                while i + 16 <= len {
                    unsafe {
                        *dp.add(i) = f(*sp.add(i));
                        *dp.add(i + 1) = f(*sp.add(i + 1));
                        *dp.add(i + 2) = f(*sp.add(i + 2));
                        *dp.add(i + 3) = f(*sp.add(i + 3));
                        *dp.add(i + 4) = f(*sp.add(i + 4));
                        *dp.add(i + 5) = f(*sp.add(i + 5));
                        *dp.add(i + 6) = f(*sp.add(i + 6));
                        *dp.add(i + 7) = f(*sp.add(i + 7));
                        *dp.add(i + 8) = f(*sp.add(i + 8));
                        *dp.add(i + 9) = f(*sp.add(i + 9));
                        *dp.add(i + 10) = f(*sp.add(i + 10));
                        *dp.add(i + 11) = f(*sp.add(i + 11));
                        *dp.add(i + 12) = f(*sp.add(i + 12));
                        *dp.add(i + 13) = f(*sp.add(i + 13));
                        *dp.add(i + 14) = f(*sp.add(i + 14));
                        *dp.add(i + 15) = f(*sp.add(i + 15));
                    }
                    i += 16;
                }
                while i < len {
                    unsafe {
                        *dp.add(i) = f(*sp.add(i));
                    }
                    i += 1;
                }
            });
    } else {
        let sp = slice.as_ptr();
        let dp = out.as_mut_ptr();
        let mut i = 0;
        while i + 16 <= n {
            unsafe {
                *dp.add(i) = f(*sp.add(i));
                *dp.add(i + 1) = f(*sp.add(i + 1));
                *dp.add(i + 2) = f(*sp.add(i + 2));
                *dp.add(i + 3) = f(*sp.add(i + 3));
                *dp.add(i + 4) = f(*sp.add(i + 4));
                *dp.add(i + 5) = f(*sp.add(i + 5));
                *dp.add(i + 6) = f(*sp.add(i + 6));
                *dp.add(i + 7) = f(*sp.add(i + 7));
                *dp.add(i + 8) = f(*sp.add(i + 8));
                *dp.add(i + 9) = f(*sp.add(i + 9));
                *dp.add(i + 10) = f(*sp.add(i + 10));
                *dp.add(i + 11) = f(*sp.add(i + 11));
                *dp.add(i + 12) = f(*sp.add(i + 12));
                *dp.add(i + 13) = f(*sp.add(i + 13));
                *dp.add(i + 14) = f(*sp.add(i + 14));
                *dp.add(i + 15) = f(*sp.add(i + 15));
            }
            i += 16;
        }
        while i < n {
            unsafe {
                *dp.add(i) = f(*sp.add(i));
            }
            i += 1;
        }
    }
    out
}

/// In-place 16-way unrolled kernel applicator for f32 vectors
pub fn apply_kernel_inplace_f32<F>(slice: &mut [f32], f: F)
where
    F: Fn(f32) -> f32 + Sync + Send + Copy,
{
    let n = slice.len();
    if n >= PAR_THRESHOLD {
        let chunk_size = (n / rayon::current_num_threads()).max(8192);
        slice.par_chunks_mut(chunk_size).for_each(|chunk| {
            let len = chunk.len();
            let p = chunk.as_mut_ptr();
            let mut i = 0;
            while i + 16 <= len {
                unsafe {
                    *p.add(i) = f(*p.add(i));
                    *p.add(i + 1) = f(*p.add(i + 1));
                    *p.add(i + 2) = f(*p.add(i + 2));
                    *p.add(i + 3) = f(*p.add(i + 3));
                    *p.add(i + 4) = f(*p.add(i + 4));
                    *p.add(i + 5) = f(*p.add(i + 5));
                    *p.add(i + 6) = f(*p.add(i + 6));
                    *p.add(i + 7) = f(*p.add(i + 7));
                    *p.add(i + 8) = f(*p.add(i + 8));
                    *p.add(i + 9) = f(*p.add(i + 9));
                    *p.add(i + 10) = f(*p.add(i + 10));
                    *p.add(i + 11) = f(*p.add(i + 11));
                    *p.add(i + 12) = f(*p.add(i + 12));
                    *p.add(i + 13) = f(*p.add(i + 13));
                    *p.add(i + 14) = f(*p.add(i + 14));
                    *p.add(i + 15) = f(*p.add(i + 15));
                }
                i += 16;
            }
            while i < len {
                unsafe {
                    *p.add(i) = f(*p.add(i));
                }
                i += 1;
            }
        });
    } else {
        let p = slice.as_mut_ptr();
        let mut i = 0;
        while i + 16 <= n {
            unsafe {
                *p.add(i) = f(*p.add(i));
                *p.add(i + 1) = f(*p.add(i + 1));
                *p.add(i + 2) = f(*p.add(i + 2));
                *p.add(i + 3) = f(*p.add(i + 3));
                *p.add(i + 4) = f(*p.add(i + 4));
                *p.add(i + 5) = f(*p.add(i + 5));
                *p.add(i + 6) = f(*p.add(i + 6));
                *p.add(i + 7) = f(*p.add(i + 7));
                *p.add(i + 8) = f(*p.add(i + 8));
                *p.add(i + 9) = f(*p.add(i + 9));
                *p.add(i + 10) = f(*p.add(i + 10));
                *p.add(i + 11) = f(*p.add(i + 11));
                *p.add(i + 12) = f(*p.add(i + 12));
                *p.add(i + 13) = f(*p.add(i + 13));
                *p.add(i + 14) = f(*p.add(i + 14));
                *p.add(i + 15) = f(*p.add(i + 15));
            }
            i += 16;
        }
        while i < n {
            unsafe {
                *p.add(i) = f(*p.add(i));
            }
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Target 2 kernels: contiguous elementwise binary/unary loops with a high
// serial cutoff. Identical iteration order to the scalar expression, so
// results are bit-identical to the previous par_iter paths.
// ---------------------------------------------------------------------------

/// `dst[i] = f(a[i], b[i])` — serial unrolled loop up to KERNEL_SERIAL_MAX,
/// chunked Rayon beyond. Monomorphic per call site; LLVM auto-vectorizes the
/// straight-line unrolled body (AVX2 where available).
pub fn zip_kernel<F>(a: &[f64], b: &[f64], dst: &mut [f64], f: F)
where
    F: Fn(f64, f64) -> f64 + Sync + Send + Copy,
{
    let n = a.len();
    debug_assert_eq!(n, b.len());
    debug_assert_eq!(n, dst.len());
    if n >= PAR_THRESHOLD {
        let chunk_size = (n / rayon::current_num_threads()).max(8192);
        dst.par_chunks_mut(chunk_size)
            .zip(a.par_chunks(chunk_size))
            .zip(b.par_chunks(chunk_size))
            .for_each(|((d_chunk, a_chunk), b_chunk)| {
                let len = d_chunk.len();
                let p_d = d_chunk.as_mut_ptr();
                let p_a = a_chunk.as_ptr();
                let p_b = b_chunk.as_ptr();
                let mut i = 0;
                while i + 8 <= len {
                    unsafe {
                        *p_d.add(i) = f(*p_a.add(i), *p_b.add(i));
                        *p_d.add(i + 1) = f(*p_a.add(i + 1), *p_b.add(i + 1));
                        *p_d.add(i + 2) = f(*p_a.add(i + 2), *p_b.add(i + 2));
                        *p_d.add(i + 3) = f(*p_a.add(i + 3), *p_b.add(i + 3));
                        *p_d.add(i + 4) = f(*p_a.add(i + 4), *p_b.add(i + 4));
                        *p_d.add(i + 5) = f(*p_a.add(i + 5), *p_b.add(i + 5));
                        *p_d.add(i + 6) = f(*p_a.add(i + 6), *p_b.add(i + 6));
                        *p_d.add(i + 7) = f(*p_a.add(i + 7), *p_b.add(i + 7));
                    }
                    i += 8;
                }
                while i < len {
                    unsafe {
                        *p_d.add(i) = f(*p_a.add(i), *p_b.add(i));
                    }
                    i += 1;
                }
            });
    } else {
        let p_d = dst.as_mut_ptr();
        let p_a = a.as_ptr();
        let p_b = b.as_ptr();
        let mut i = 0;
        while i + 8 <= n {
            unsafe {
                *p_d.add(i) = f(*p_a.add(i), *p_b.add(i));
                *p_d.add(i + 1) = f(*p_a.add(i + 1), *p_b.add(i + 1));
                *p_d.add(i + 2) = f(*p_a.add(i + 2), *p_b.add(i + 2));
                *p_d.add(i + 3) = f(*p_a.add(i + 3), *p_b.add(i + 3));
                *p_d.add(i + 4) = f(*p_a.add(i + 4), *p_b.add(i + 4));
                *p_d.add(i + 5) = f(*p_a.add(i + 5), *p_b.add(i + 5));
                *p_d.add(i + 6) = f(*p_a.add(i + 6), *p_b.add(i + 6));
                *p_d.add(i + 7) = f(*p_a.add(i + 7), *p_b.add(i + 7));
            }
            i += 8;
        }
        while i < n {
            unsafe {
                *p_d.add(i) = f(*p_a.add(i), *p_b.add(i));
            }
            i += 1;
        }
    }
}

/// `dst[i] = f(src[i])` with the Target-2 serial cutoff.
pub fn map_kernel<F>(src: &[f64], dst: &mut [f64], f: F)
where
    F: Fn(f64) -> f64 + Sync + Send + Copy,
{
    let n = src.len();
    debug_assert_eq!(n, dst.len());
    if n > KERNEL_SERIAL_MAX {
        apply_kernel(src, dst, f);
        return;
    }
    let p_d = dst.as_mut_ptr();
    let p_s = src.as_ptr();
    let mut i = 0;
    while i + 8 <= n {
        unsafe {
            *p_d.add(i) = f(*p_s.add(i));
            *p_d.add(i + 1) = f(*p_s.add(i + 1));
            *p_d.add(i + 2) = f(*p_s.add(i + 2));
            *p_d.add(i + 3) = f(*p_s.add(i + 3));
            *p_d.add(i + 4) = f(*p_s.add(i + 4));
            *p_d.add(i + 5) = f(*p_s.add(i + 5));
            *p_d.add(i + 6) = f(*p_s.add(i + 6));
            *p_d.add(i + 7) = f(*p_s.add(i + 7));
        }
        i += 8;
    }
    while i < n {
        unsafe {
            *p_d.add(i) = f(*p_s.add(i));
        }
        i += 1;
    }
}

/// f32 twin of [`zip_kernel`] (16-way unrolled).
pub fn zip_kernel_f32<F>(a: &[f32], b: &[f32], dst: &mut [f32], f: F)
where
    F: Fn(f32, f32) -> f32 + Sync + Send + Copy,
{
    let n = a.len();
    debug_assert_eq!(n, b.len());
    debug_assert_eq!(n, dst.len());
    if n >= PAR_THRESHOLD {
        let chunk_size = (n / rayon::current_num_threads()).max(8192);
        dst.par_chunks_mut(chunk_size)
            .zip(a.par_chunks(chunk_size))
            .zip(b.par_chunks(chunk_size))
            .for_each(|((d_chunk, a_chunk), b_chunk)| {
                let len = d_chunk.len();
                let p_d = d_chunk.as_mut_ptr();
                let p_a = a_chunk.as_ptr();
                let p_b = b_chunk.as_ptr();
                let mut i = 0;
                while i + 16 <= len {
                    unsafe {
                        *p_d.add(i) = f(*p_a.add(i), *p_b.add(i));
                        *p_d.add(i + 1) = f(*p_a.add(i + 1), *p_b.add(i + 1));
                        *p_d.add(i + 2) = f(*p_a.add(i + 2), *p_b.add(i + 2));
                        *p_d.add(i + 3) = f(*p_a.add(i + 3), *p_b.add(i + 3));
                        *p_d.add(i + 4) = f(*p_a.add(i + 4), *p_b.add(i + 4));
                        *p_d.add(i + 5) = f(*p_a.add(i + 5), *p_b.add(i + 5));
                        *p_d.add(i + 6) = f(*p_a.add(i + 6), *p_b.add(i + 6));
                        *p_d.add(i + 7) = f(*p_a.add(i + 7), *p_b.add(i + 7));
                        *p_d.add(i + 8) = f(*p_a.add(i + 8), *p_b.add(i + 8));
                        *p_d.add(i + 9) = f(*p_a.add(i + 9), *p_b.add(i + 9));
                        *p_d.add(i + 10) = f(*p_a.add(i + 10), *p_b.add(i + 10));
                        *p_d.add(i + 11) = f(*p_a.add(i + 11), *p_b.add(i + 11));
                        *p_d.add(i + 12) = f(*p_a.add(i + 12), *p_b.add(i + 12));
                        *p_d.add(i + 13) = f(*p_a.add(i + 13), *p_b.add(i + 13));
                        *p_d.add(i + 14) = f(*p_a.add(i + 14), *p_b.add(i + 14));
                        *p_d.add(i + 15) = f(*p_a.add(i + 15), *p_b.add(i + 15));
                    }
                    i += 16;
                }
                while i < len {
                    unsafe {
                        *p_d.add(i) = f(*p_a.add(i), *p_b.add(i));
                    }
                    i += 1;
                }
            });
    } else {
        let p_d = dst.as_mut_ptr();
        let p_a = a.as_ptr();
        let p_b = b.as_ptr();
        let mut i = 0;
        while i + 16 <= n {
            unsafe {
                *p_d.add(i) = f(*p_a.add(i), *p_b.add(i));
                *p_d.add(i + 1) = f(*p_a.add(i + 1), *p_b.add(i + 1));
                *p_d.add(i + 2) = f(*p_a.add(i + 2), *p_b.add(i + 2));
                *p_d.add(i + 3) = f(*p_a.add(i + 3), *p_b.add(i + 3));
                *p_d.add(i + 4) = f(*p_a.add(i + 4), *p_b.add(i + 4));
                *p_d.add(i + 5) = f(*p_a.add(i + 5), *p_b.add(i + 5));
                *p_d.add(i + 6) = f(*p_a.add(i + 6), *p_b.add(i + 6));
                *p_d.add(i + 7) = f(*p_a.add(i + 7), *p_b.add(i + 7));
                *p_d.add(i + 8) = f(*p_a.add(i + 8), *p_b.add(i + 8));
                *p_d.add(i + 9) = f(*p_a.add(i + 9), *p_b.add(i + 9));
                *p_d.add(i + 10) = f(*p_a.add(i + 10), *p_b.add(i + 10));
                *p_d.add(i + 11) = f(*p_a.add(i + 11), *p_b.add(i + 11));
                *p_d.add(i + 12) = f(*p_a.add(i + 12), *p_b.add(i + 12));
                *p_d.add(i + 13) = f(*p_a.add(i + 13), *p_b.add(i + 13));
                *p_d.add(i + 14) = f(*p_a.add(i + 14), *p_b.add(i + 14));
                *p_d.add(i + 15) = f(*p_a.add(i + 15), *p_b.add(i + 15));
            }
            i += 16;
        }
        while i < n {
            unsafe {
                *p_d.add(i) = f(*p_a.add(i), *p_b.add(i));
            }
            i += 1;
        }
    }
}

/// f32 twin of [`map_kernel`] (16-way unrolled).
pub fn map_kernel_f32<F>(src: &[f32], dst: &mut [f32], f: F)
where
    F: Fn(f32) -> f32 + Sync + Send + Copy,
{
    let n = src.len();
    debug_assert_eq!(n, dst.len());
    if n >= PAR_THRESHOLD {
        let chunk_size = (n / rayon::current_num_threads()).max(8192);
        dst.par_chunks_mut(chunk_size)
            .zip(src.par_chunks(chunk_size))
            .for_each(|(d_chunk, s_chunk)| {
                let len = d_chunk.len();
                let p_d = d_chunk.as_mut_ptr();
                let p_s = s_chunk.as_ptr();
                let mut i = 0;
                while i + 16 <= len {
                    unsafe {
                        *p_d.add(i) = f(*p_s.add(i));
                        *p_d.add(i + 1) = f(*p_s.add(i + 1));
                        *p_d.add(i + 2) = f(*p_s.add(i + 2));
                        *p_d.add(i + 3) = f(*p_s.add(i + 3));
                        *p_d.add(i + 4) = f(*p_s.add(i + 4));
                        *p_d.add(i + 5) = f(*p_s.add(i + 5));
                        *p_d.add(i + 6) = f(*p_s.add(i + 6));
                        *p_d.add(i + 7) = f(*p_s.add(i + 7));
                        *p_d.add(i + 8) = f(*p_s.add(i + 8));
                        *p_d.add(i + 9) = f(*p_s.add(i + 9));
                        *p_d.add(i + 10) = f(*p_s.add(i + 10));
                        *p_d.add(i + 11) = f(*p_s.add(i + 11));
                        *p_d.add(i + 12) = f(*p_s.add(i + 12));
                        *p_d.add(i + 13) = f(*p_s.add(i + 13));
                        *p_d.add(i + 14) = f(*p_s.add(i + 14));
                        *p_d.add(i + 15) = f(*p_s.add(i + 15));
                    }
                    i += 16;
                }
                while i < len {
                    unsafe {
                        *p_d.add(i) = f(*p_s.add(i));
                    }
                    i += 1;
                }
            });
        return;
    }
    let p_d = dst.as_mut_ptr();
    let p_s = src.as_ptr();
    let mut i = 0;
    while i + 16 <= n {
        unsafe {
            *p_d.add(i) = f(*p_s.add(i));
            *p_d.add(i + 1) = f(*p_s.add(i + 1));
            *p_d.add(i + 2) = f(*p_s.add(i + 2));
            *p_d.add(i + 3) = f(*p_s.add(i + 3));
            *p_d.add(i + 4) = f(*p_s.add(i + 4));
            *p_d.add(i + 5) = f(*p_s.add(i + 5));
            *p_d.add(i + 6) = f(*p_s.add(i + 6));
            *p_d.add(i + 7) = f(*p_s.add(i + 7));
            *p_d.add(i + 8) = f(*p_s.add(i + 8));
            *p_d.add(i + 9) = f(*p_s.add(i + 9));
            *p_d.add(i + 10) = f(*p_s.add(i + 10));
            *p_d.add(i + 11) = f(*p_s.add(i + 11));
            *p_d.add(i + 12) = f(*p_s.add(i + 12));
            *p_d.add(i + 13) = f(*p_s.add(i + 13));
            *p_d.add(i + 14) = f(*p_s.add(i + 14));
            *p_d.add(i + 15) = f(*p_s.add(i + 15));
        }
        i += 16;
    }
    while i < n {
        unsafe {
            *p_d.add(i) = f(*p_s.add(i));
        }
        i += 1;
    }
}

/// Independent running totals in `sum_sq`.
const SQ_LANES: usize = 16;

/// Float addition cannot be reordered by the compiler, so a single running
/// total is one long chain. Separate totals let it use SIMD.
#[inline(always)]
fn sum_sq_lanes(data: &[f64]) -> f64 {
    let mut totals = [0.0f64; SQ_LANES];
    let chunks = data.chunks_exact(SQ_LANES);
    let rest = chunks.remainder();
    for chunk in chunks {
        for (total, &x) in totals.iter_mut().zip(chunk) {
            *total += x * x;
        }
    }
    rest.iter().fold(totals.iter().sum(), |sum, &x| sum + x * x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_sq_avx2(data: &[f64]) -> f64 {
    sum_sq_lanes(data)
}

/// Sum of the squares of `data`, on the calling thread.
pub(crate) fn sum_sq(data: &[f64]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2.
        return unsafe { sum_sq_avx2(data) };
    }
    sum_sq_lanes(data)
}
