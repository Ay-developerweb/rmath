// src/array/gemm.rs
// Fast GEMM dispatch via faer (cache-blocked, rayon-parallel).
//
// Replaces matrixmultiply which hard-caps at 4 threads
// (matrixmultiply-0.3.x src/threading.rs: MAX_THREADS = 4),
// leaving cores idle on large multiplications.

use faer::{Accum, MatMut, MatRef, Par};

/// C[m x n] = A[m x k] x B[k x n] in f64, arbitrary strides.
/// Output is overwritten (Accum::Replace).
///
/// # Safety
/// Pointers must be valid for the given dims/strides; `out` writable for m x n.
pub(crate) unsafe fn gemm_f64(
    m: usize, k: usize, n: usize,
    a: *const f64, rsa: isize, csa: isize,
    b: *const f64, rsb: isize, csb: isize,
    out: *mut f64, rsc: isize, csc: isize,
) {
    let lhs = MatRef::from_raw_parts(a, m, k, rsa, csa);
    let rhs = MatRef::from_raw_parts(b, k, n, rsb, csb);
    let dst = MatMut::from_raw_parts_mut(out, m, n, rsc, csc);
    faer::linalg::matmul::matmul(dst, Accum::Replace, lhs, rhs, 1.0f64, Par::rayon(0));
}

/// C[m x n] = A[m x k] x B[k x n] in f32, arbitrary strides.
/// Output is overwritten (Accum::Replace).
///
/// # Safety
/// Pointers must be valid for the given dims/strides; `out` writable for m x n.
pub(crate) unsafe fn gemm_f32(
    m: usize, k: usize, n: usize,
    a: *const f32, rsa: isize, csa: isize,
    b: *const f32, rsb: isize, csb: isize,
    out: *mut f32, rsc: isize, csc: isize,
) {
    let lhs = MatRef::from_raw_parts(a, m, k, rsa, csa);
    let rhs = MatRef::from_raw_parts(b, k, n, rsb, csb);
    let dst = MatMut::from_raw_parts_mut(out, m, n, rsc, csc);
    faer::linalg::matmul::matmul(dst, Accum::Replace, lhs, rhs, 1.0f32, Par::rayon(0));
}
