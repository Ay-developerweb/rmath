// src/array/gemm.rs
// In-house dense GEMM (Goto/BLIS 5-loop) for C = A x B.
//
// Replaces the previous faer delegation. faer remains as fallback for
// non-standard output strides (csc != 1).
//
//  * Inputs are (ptr, row_stride, col_stride) in elements; strides are
//    absorbed by the packing routines, so transposed / strided /
//    negative-stride views need no materialized copy.
//  * 5-loop nest: jc(NC) > pc(KC) > [pack B, shared] > ic(MC, per-thread)
//    > jr(NR) > ir(MR) > micro-kernel.
//  * f64 micro-kernel 6x8 / f32 micro-kernel 6x16, AVX2+FMA, scalar fallback.
//  * Threads: RMATH_THREADS overrides, else RAYON_NUM_THREADS, else all
//    logical CPUs (measured best on the target i5-8365U: 8 threads beat
//    4 physical for both this kernel and the faer path).
//  * Deterministic: K is never split across threads, pc passes run in
//    strict order, output tiles are disjoint => bit-identical for any
//    thread count.
//  * Overwrite semantics (C never pre-zeroed): the first K pass stores,
//    later passes accumulate (equivalent to Accum::Replace).

use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::alloc::{alloc, dealloc, Layout};
use std::sync::OnceLock;

use faer::{Accum, MatMut, MatRef, Par};

#[inline(always)]
fn div_ceil(a: usize, b: usize) -> usize { (a + b - 1) / b }
#[inline(always)]
fn round_up(a: usize, b: usize) -> usize { div_ceil(a, b) * b }

struct AlignedBuf<T> { ptr: *mut T, layout: Layout }
impl<T> AlignedBuf<T> {
    fn new(len: usize) -> Self {
        let size = (len.max(1) * std::mem::size_of::<T>() + 63) & !63;
        let layout = Layout::from_size_align(size, 64).unwrap();
        let ptr = unsafe { alloc(layout) } as *mut T;
        assert!(!ptr.is_null(), "allocation failed");
        Self { ptr, layout }
    }
}
impl<T> Drop for AlignedBuf<T> { fn drop(&mut self) { unsafe { dealloc(self.ptr as *mut u8, self.layout) } } }

#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> { #[inline(always)] fn get(self) -> *mut T { self.0 } }

/// Worker-thread count for GEMM: RMATH_THREADS, else RAYON_NUM_THREADS,
/// else all logical CPUs. Cached for the process lifetime.
pub(crate) fn default_threads() -> usize {
    // The private pool below has no workers after a fork.
    if crate::FORKED.load(std::sync::atomic::Ordering::SeqCst) {
        return 1;
    }
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("RMATH_THREADS").ok().and_then(|s| s.parse().ok()).filter(|&t| t > 0)
            .or_else(|| {
                std::env::var("RAYON_NUM_THREADS").ok().and_then(|s| s.parse().ok()).filter(|&t| t > 0)
            })
            .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
    })
}
fn global_pool() -> &'static ThreadPool {
    static POOL: OnceLock<ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| ThreadPoolBuilder::new().num_threads(default_threads()).build().unwrap())
}

// ----------------------------------------------------------------------------------------------
// Micro-kernels.  C_tile (+)= A_panel(MR x kc, packed k-major) * B_panel(kc x NR, packed k-major)
// ----------------------------------------------------------------------------------------------
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn k_f64_6x8<const ACC: bool>(kc: usize, mut a: *const f64, mut b: *const f64, c: *mut f64, rsc: usize) {
    use core::arch::x86_64::*;
    let z = _mm256_setzero_pd();
    let (mut c00, mut c01, mut c10, mut c11, mut c20, mut c21) = (z, z, z, z, z, z);
    let (mut c30, mut c31, mut c40, mut c41, mut c50, mut c51) = (z, z, z, z, z, z);
    if ACC { for i in 0..6 { _mm_prefetch(c.add(i * rsc) as *const i8, _MM_HINT_T0); } }
    macro_rules! step { ($o:expr) => {{
        let b0 = _mm256_loadu_pd(b.add($o * 8));
        let b1 = _mm256_loadu_pd(b.add($o * 8 + 4));
        let a0 = _mm256_broadcast_sd(&*a.add($o * 6));
        c00 = _mm256_fmadd_pd(a0, b0, c00); c01 = _mm256_fmadd_pd(a0, b1, c01);
        let a1 = _mm256_broadcast_sd(&*a.add($o * 6 + 1));
        c10 = _mm256_fmadd_pd(a1, b0, c10); c11 = _mm256_fmadd_pd(a1, b1, c11);
        let a2 = _mm256_broadcast_sd(&*a.add($o * 6 + 2));
        c20 = _mm256_fmadd_pd(a2, b0, c20); c21 = _mm256_fmadd_pd(a2, b1, c21);
        let a3 = _mm256_broadcast_sd(&*a.add($o * 6 + 3));
        c30 = _mm256_fmadd_pd(a3, b0, c30); c31 = _mm256_fmadd_pd(a3, b1, c31);
        let a4 = _mm256_broadcast_sd(&*a.add($o * 6 + 4));
        c40 = _mm256_fmadd_pd(a4, b0, c40); c41 = _mm256_fmadd_pd(a4, b1, c41);
        let a5 = _mm256_broadcast_sd(&*a.add($o * 6 + 5));
        c50 = _mm256_fmadd_pd(a5, b0, c50); c51 = _mm256_fmadd_pd(a5, b1, c51);
    }}}
    for _ in 0..kc / 4 {
        step!(0); step!(1); step!(2); step!(3);
        a = a.add(24); b = b.add(32);
    }
    for _ in 0..kc % 4 { step!(0); a = a.add(6); b = b.add(8); }
    macro_rules! st { ($i:expr, $x0:expr, $x1:expr) => {{
        let p = c.add($i * rsc);
        if ACC {
            _mm256_storeu_pd(p, _mm256_add_pd(_mm256_loadu_pd(p), $x0));
            _mm256_storeu_pd(p.add(4), _mm256_add_pd(_mm256_loadu_pd(p.add(4)), $x1));
        } else { _mm256_storeu_pd(p, $x0); _mm256_storeu_pd(p.add(4), $x1); }
    }}}
    st!(0, c00, c01); st!(1, c10, c11); st!(2, c20, c21);
    st!(3, c30, c31); st!(4, c40, c41); st!(5, c50, c51);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn k_f32_6x16<const ACC: bool>(kc: usize, mut a: *const f32, mut b: *const f32, c: *mut f32, rsc: usize) {
    use core::arch::x86_64::*;
    let z = _mm256_setzero_ps();
    let (mut c00, mut c01, mut c10, mut c11, mut c20, mut c21) = (z, z, z, z, z, z);
    let (mut c30, mut c31, mut c40, mut c41, mut c50, mut c51) = (z, z, z, z, z, z);
    if ACC { for i in 0..6 { _mm_prefetch(c.add(i * rsc) as *const i8, _MM_HINT_T0); } }
    macro_rules! step { ($o:expr) => {{
        let b0 = _mm256_loadu_ps(b.add($o * 16));
        let b1 = _mm256_loadu_ps(b.add($o * 16 + 8));
        let a0 = _mm256_broadcast_ss(&*a.add($o * 6));
        c00 = _mm256_fmadd_ps(a0, b0, c00); c01 = _mm256_fmadd_ps(a0, b1, c01);
        let a1 = _mm256_broadcast_ss(&*a.add($o * 6 + 1));
        c10 = _mm256_fmadd_ps(a1, b0, c10); c11 = _mm256_fmadd_ps(a1, b1, c11);
        let a2 = _mm256_broadcast_ss(&*a.add($o * 6 + 2));
        c20 = _mm256_fmadd_ps(a2, b0, c20); c21 = _mm256_fmadd_ps(a2, b1, c21);
        let a3 = _mm256_broadcast_ss(&*a.add($o * 6 + 3));
        c30 = _mm256_fmadd_ps(a3, b0, c30); c31 = _mm256_fmadd_ps(a3, b1, c31);
        let a4 = _mm256_broadcast_ss(&*a.add($o * 6 + 4));
        c40 = _mm256_fmadd_ps(a4, b0, c40); c41 = _mm256_fmadd_ps(a4, b1, c41);
        let a5 = _mm256_broadcast_ss(&*a.add($o * 6 + 5));
        c50 = _mm256_fmadd_ps(a5, b0, c50); c51 = _mm256_fmadd_ps(a5, b1, c51);
    }}}
    for _ in 0..kc / 4 {
        step!(0); step!(1); step!(2); step!(3);
        a = a.add(24); b = b.add(64);
    }
    for _ in 0..kc % 4 { step!(0); a = a.add(6); b = b.add(16); }
    macro_rules! st { ($i:expr, $x0:expr, $x1:expr) => {{
        let p = c.add($i * rsc);
        if ACC {
            _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), $x0));
            _mm256_storeu_ps(p.add(8), _mm256_add_ps(_mm256_loadu_ps(p.add(8)), $x1));
        } else { _mm256_storeu_ps(p, $x0); _mm256_storeu_ps(p.add(8), $x1); }
    }}}
    st!(0, c00, c01); st!(1, c10, c11); st!(2, c20, c21);
    st!(3, c30, c31); st!(4, c40, c41); st!(5, c50, c51);
}

// ----------------------------------------------------------------------------------------------
// Generic driver, instantiated for f64 and f32
// ----------------------------------------------------------------------------------------------
macro_rules! gemm_impl {
    ($name:ident, $T:ty, $MR:expr, $NR:expr, $KC:expr, $MC:expr, $NC:expr, $avx:ident) => {
        pub mod $name {
            use super::*;
            pub const MR: usize = $MR;
            pub const NR: usize = $NR;
            pub const KC: usize = $KC;
            pub const MC: usize = $MC;
            pub const NC: usize = $NC;

            type Kern = unsafe fn(usize, *const $T, *const $T, *mut $T, usize);

            unsafe fn kern_scalar<const ACC: bool>(kc: usize, a: *const $T, b: *const $T, c: *mut $T, rsc: usize) {
                let mut acc = [0 as $T; MR * NR];
                for p in 0..kc {
                    for i in 0..MR {
                        let av = *a.add(p * MR + i);
                        for j in 0..NR { acc[i * NR + j] += av * *b.add(p * NR + j); }
                    }
                }
                for i in 0..MR { for j in 0..NR {
                    let d = c.add(i * rsc + j);
                    if ACC { *d += acc[i * NR + j]; } else { *d = acc[i * NR + j]; }
                }}
            }

            /// (store-kernel, accumulate-kernel)
            fn kernels() -> (Kern, Kern) {
                #[cfg(target_arch = "x86_64")]
                {
                    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                        return ($avx::<false> as Kern, $avx::<true> as Kern);
                    }
                }
                (kern_scalar::<false> as Kern, kern_scalar::<true> as Kern)
            }

            /// Pack an mr x kc slab of A (mr <= MR) into k-major MR-wide panel, zero padded.
            #[inline]
            unsafe fn pack_a(kc: usize, mr: usize, a: *const $T, rsa: isize, csa: isize, dst: *mut $T) {
                if mr == MR && rsa == 1 {
                    for p in 0..kc {
                        std::ptr::copy_nonoverlapping(a.offset(p as isize * csa), dst.add(p * MR), MR);
                    }
                } else if csa == 1 {
                    for i in 0..MR {
                        if i < mr {
                            let row = a.offset(i as isize * rsa);
                            for p in 0..kc { *dst.add(p * MR + i) = *row.add(p); }
                        } else {
                            for p in 0..kc { *dst.add(p * MR + i) = 0 as $T; }
                        }
                    }
                } else {
                    for p in 0..kc { for i in 0..MR {
                        *dst.add(p * MR + i) = if i < mr { *a.offset(i as isize * rsa + p as isize * csa) } else { 0 as $T };
                    }}
                }
            }

            /// Pack a kc x nr slab of B (nr <= NR) into k-major NR-wide panel, zero padded.
            /// `alpha` is folded into the packed values so store/accumulate
            /// kernels need no scaling.
            #[inline]
            unsafe fn pack_b(kc: usize, nr: usize, b: *const $T, rsb: isize, csb: isize, dst: *mut $T, alpha: $T) {
                if csb == 1 && nr == NR {
                    if alpha == 1 as $T {
                        for p in 0..kc {
                            std::ptr::copy_nonoverlapping(b.offset(p as isize * rsb), dst.add(p * NR), NR);
                        }
                    } else {
                        for p in 0..kc {
                            let row = b.offset(p as isize * rsb);
                            for j in 0..NR { *dst.add(p * NR + j) = *row.add(j) * alpha; }
                        }
                    }
                } else if rsb == 1 {
                    for j in 0..NR {
                        if j < nr {
                            let col = b.offset(j as isize * csb);
                            for p in 0..kc { *dst.add(p * NR + j) = *col.add(p) * alpha; }
                        } else {
                            for p in 0..kc { *dst.add(p * NR + j) = 0 as $T; }
                        }
                    }
                } else {
                    for p in 0..kc { for j in 0..NR {
                        *dst.add(p * NR + j) = if j < nr { *b.offset(p as isize * rsb + j as isize * csb) * alpha } else { 0 as $T };
                    }}
                }
            }

            /// C (row-major, leading dim ldc): `accumulate == false` ->
            /// C = alpha * A * B (overwrite); `accumulate == true` ->
            /// C += alpha * A * B.  `threads == 0` -> default.
            /// `pool == None` -> global GEMM pool.
            ///
            /// # Safety
            /// All pointers/strides must describe valid, non-aliasing-with-C memory.
            pub unsafe fn gemm(
                pool: Option<&ThreadPool>, threads: usize,
                m: usize, n: usize, k: usize,
                a: *const $T, rsa: isize, csa: isize,
                b: *const $T, rsb: isize, csb: isize,
                c: *mut $T, ldc: usize,
                alpha: $T, accumulate: bool,
            ) {
                if m == 0 || n == 0 { return; }
                if k == 0 {
                    if accumulate { return; }
                    for i in 0..m { for j in 0..n { *c.add(i * ldc + j) = 0 as $T; } }
                    return;
                }
                let mpanels = div_ceil(m, MR);
                let flops = 2 * m * n * k;
                let want = if threads == 0 { default_threads() } else { threads };
                let t = want.min((flops / 1_000_000).max(1)).min(mpanels).max(1);

                let kblocks = div_ceil(k, KC);
                let kc = div_ceil(k, kblocks);
                let nblocks = div_ceil(n, NC);
                let nc = round_up(div_ceil(n, nblocks), NR);

                let bp = AlignedBuf::<$T>::new(round_up(nc, NR) * kc);
                let ap = AlignedBuf::<$T>::new(t * MC * kc);
                let (bp_p, ap_p) = (SendPtr(bp.ptr), SendPtr(ap.ptr));
                let (a_p, b_p, c_p) = (SendPtr(a as *mut $T), SendPtr(b as *mut $T), SendPtr(c));
                let (kstore, kacc) = kernels();

                let body = || {
                    let mut jc = 0usize;
                    while jc < n {
                        let ncur = nc.min(n - jc);
                        let npan = div_ceil(ncur, NR);
                        let mut pc = 0usize;
                        while pc < k {
                            let kcur = kc.min(k - pc);
                            let first = pc == 0;

                            let pack_panel = |jp: usize| {
                                let nr = NR.min(ncur - jp * NR);
                                let src = (b_p.get() as *const $T)
                                    .offset(pc as isize * rsb + (jc + jp * NR) as isize * csb);
                                pack_b(kcur, nr, src, rsb, csb, bp_p.get().add(jp * NR * kcur), alpha);
                            };
                            if t > 1 {
                                (0..npan).into_par_iter().with_min_len(4).for_each(pack_panel);
                            } else {
                                for jp in 0..npan { pack_panel(jp); }
                            }

                            let task = |ti: usize| {
                                let base = mpanels / t;
                                let rem = mpanels % t;
                                let start = ti * base + ti.min(rem);
                                let cnt = base + (ti < rem) as usize;
                                if cnt == 0 { return; }
                                let r0 = start * MR;
                                let r1 = ((start + cnt) * MR).min(m);
                                let rows = r1 - r0;
                                let nb = div_ceil(rows, MC);
                                let mc = round_up(div_ceil(rows, nb), MR);
                                let apt = ap_p.get().add(ti * MC * kc);
                                let mut ic = r0;
                                while ic < r1 {
                                    let mcur = mc.min(r1 - ic);
                                    let mpan = div_ceil(mcur, MR);
                                    for ip in 0..mpan {
                                        let mr = MR.min(mcur - ip * MR);
                                        let src = (a_p.get() as *const $T)
                                            .offset((ic + ip * MR) as isize * rsa + pc as isize * csa);
                                        pack_a(kcur, mr, src, rsa, csa, apt.add(ip * MR * kcur));
                                    }
                                    for jp in 0..npan {
                                        let nr = NR.min(ncur - jp * NR);
                                        let bptr = bp_p.get().add(jp * NR * kcur) as *const $T;
                                        for ip in 0..mpan {
                                            let mr = MR.min(mcur - ip * MR);
                                            let aptr = apt.add(ip * MR * kcur);
                                            let cptr = c_p.get().add((ic + ip * MR) * ldc + jc + jp * NR);
                                            let overwrite = first && !accumulate;
                                            if mr == MR && nr == NR {
                                                if overwrite { kstore(kcur, aptr, bptr, cptr, ldc) }
                                                else { kacc(kcur, aptr, bptr, cptr, ldc) }
                                            } else {
                                                let mut tmp = [0 as $T; MR * NR];
                                                kstore(kcur, aptr, bptr, tmp.as_mut_ptr(), NR);
                                                for i in 0..mr { for j in 0..nr {
                                                    let d = cptr.add(i * ldc + j);
                                                    if overwrite { *d = tmp[i * NR + j]; } else { *d += tmp[i * NR + j]; }
                                                }}
                                            }
                                        }
                                    }
                                    ic += mcur;
                                }
                            };
                            if t > 1 {
                                (0..t).into_par_iter().with_max_len(1).for_each(task);
                            } else {
                                task(0);
                            }
                            pc += kcur;
                        }
                        jc += ncur;
                    }
                };
                if t > 1 { pool.unwrap_or_else(|| global_pool()).install(body) } else { body() }
            }
        }
    };
}

//        mod   T    MR  NR  KC   MC   NC    kernel
gemm_impl!(f64g, f64, 6,  8, 256,  72, 1536, k_f64_6x8);
gemm_impl!(f32g, f32, 6, 16, 384,  96, 3072, k_f32_6x16);

pub(crate) use f32g::gemm as sgemm;
pub(crate) use f64g::gemm as dgemm;

/// faer fallback: C (arbitrary strides) = A * B, alpha + accumulate.
unsafe fn gemm_f64_faer(
    m: usize, k: usize, n: usize,
    a: *const f64, rsa: isize, csa: isize,
    b: *const f64, rsb: isize, csb: isize,
    out: *mut f64, rsc: isize, csc: isize,
    alpha: f64, accumulate: bool,
) {
    let lhs = MatRef::from_raw_parts(a, m, k, rsa, csa);
    let rhs = MatRef::from_raw_parts(b, k, n, rsb, csb);
    let dst = MatMut::from_raw_parts_mut(out, m, n, rsc, csc);
    let acc = if accumulate { Accum::Add } else { Accum::Replace };
    faer::linalg::matmul::matmul(dst, acc, lhs, rhs, alpha, Par::rayon(0));
}

/// faer fallback: C (arbitrary strides) = A * B, alpha + accumulate.
unsafe fn gemm_f32_faer(
    m: usize, k: usize, n: usize,
    a: *const f32, rsa: isize, csa: isize,
    b: *const f32, rsb: isize, csb: isize,
    out: *mut f32, rsc: isize, csc: isize,
    alpha: f32, accumulate: bool,
) {
    let lhs = MatRef::from_raw_parts(a, m, k, rsa, csa);
    let rhs = MatRef::from_raw_parts(b, k, n, rsb, csb);
    let dst = MatMut::from_raw_parts_mut(out, m, n, rsc, csc);
    let acc = if accumulate { Accum::Add } else { Accum::Replace };
    faer::linalg::matmul::matmul(dst, acc, lhs, rhs, alpha, Par::rayon(0));
}

/// C[m x n] = A[m x k] x B[k x n] in f64, arbitrary input strides.
/// Output is row-major (leading dim `rsc`), overwritten; `csc` must be 1
/// (any other layout falls back to faer).
///
/// # Safety
/// Pointers must be valid for the given dims/strides; `out` writable for m x n;
/// inputs must not alias `out`.
pub(crate) unsafe fn gemm_f64(
    m: usize, k: usize, n: usize,
    a: *const f64, rsa: isize, csa: isize,
    b: *const f64, rsb: isize, csb: isize,
    out: *mut f64, rsc: isize, csc: isize,
) {
    if csc == 1 {
        dgemm(None, 0, m, n, k, a, rsa, csa, b, rsb, csb, out, rsc as usize, 1.0f64, false);
    } else {
        gemm_f64_faer(m, k, n, a, rsa, csa, b, rsb, csb, out, rsc, csc, 1.0f64, false);
    }
}

/// out += alpha * A[m x k] x B[k x n] in f64, row-major output (leading dim
/// `rsc`); `csc` must be 1 (any other layout falls back to faer).
///
/// # Safety
/// Pointers must be valid for the given dims/strides; `out` writable for m x n;
/// inputs must not alias `out`.
pub(crate) unsafe fn gemm_f64_accum(
    m: usize, k: usize, n: usize,
    a: *const f64, rsa: isize, csa: isize,
    b: *const f64, rsb: isize, csb: isize,
    out: *mut f64, rsc: isize, csc: isize,
    alpha: f64,
) {
    if csc == 1 {
        dgemm(None, 0, m, n, k, a, rsa, csa, b, rsb, csb, out, rsc as usize, alpha, true);
    } else {
        gemm_f64_faer(m, k, n, a, rsa, csa, b, rsb, csb, out, rsc, csc, alpha, true);
    }
}

/// C[m x n] = A[m x k] x B[k x n] in f32, arbitrary input strides.
/// Output is row-major (leading dim `rsc`), overwritten; `csc` must be 1
/// (any other layout falls back to faer).
///
/// # Safety
/// Pointers must be valid for the given dims/strides; `out` writable for m x n;
/// inputs must not alias `out`.
pub(crate) unsafe fn gemm_f32(
    m: usize, k: usize, n: usize,
    a: *const f32, rsa: isize, csa: isize,
    b: *const f32, rsb: isize, csb: isize,
    out: *mut f32, rsc: isize, csc: isize,
) {
    if csc == 1 {
        sgemm(None, 0, m, n, k, a, rsa, csa, b, rsb, csb, out, rsc as usize, 1.0f32, false);
    } else {
        gemm_f32_faer(m, k, n, a, rsa, csa, b, rsb, csb, out, rsc, csc, 1.0f32, false);
    }
}

/// Single-threaded `gemm_f64` for callers that already run many independent products in parallel
/// (batched matmul). Row-major output with leading dim `rsc`.
///
/// # Safety
/// Same requirements as [`gemm_f64`] with `csc == 1`.
pub(crate) unsafe fn gemm_f64_st(
    m: usize, k: usize, n: usize,
    a: *const f64, rsa: isize, csa: isize,
    b: *const f64, rsb: isize, csb: isize,
    out: *mut f64, rsc: isize,
) {
    dgemm(None, 1, m, n, k, a, rsa, csa, b, rsb, csb, out, rsc as usize, 1.0f64, false);
}

/// Single-threaded `gemm_f32`, see [`gemm_f64_st`].
///
/// # Safety
/// Same requirements as [`gemm_f32`] with `csc == 1`.
pub(crate) unsafe fn gemm_f32_st(
    m: usize, k: usize, n: usize,
    a: *const f32, rsa: isize, csa: isize,
    b: *const f32, rsb: isize, csb: isize,
    out: *mut f32, rsc: isize,
) {
    sgemm(None, 1, m, n, k, a, rsa, csa, b, rsb, csb, out, rsc as usize, 1.0f32, false);
}
