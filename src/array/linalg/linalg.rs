use pyo3::prelude::*;
use faer::{Accum, Mat, MatMut, MatRef, Par};
use faer::linalg::solvers::{DenseSolveCore, Solve};
use rayon::prelude::*;
use crate::array::core::Array;
use crate::vector::Vector;

/// Registers the Linear Algebra module (rmath.linalg).
///
/// This module provides high-performance matrix decompositions and solvers
/// backed by the `faer` Rust library.
///
/// Features:
/// - Matrix Inversion (LU Decomposition)
/// - SVD (Singular Value Decomposition)
/// - Eigenvalues/vectors (Symmetric Eigh)
/// - Batch Least Squares (Solve)
pub fn register_linalg(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.setattr(
        "__doc__",
        "rmath.linalg — Linear Algebra routines.\n\n\
        High-performance matrix decompositions and solvers backed by `faer`.\n\n\
        Functions:\n\
            - `inv(a)`: Matrix Inversion (LU Decomposition)\n\
            - `det(a)`: Matrix Determinant\n\
            - `solve(a, b)`: Solve linear system Ax = B\n\
            - `qr(a)`: QR Decomposition\n\
            - `svd(a)`: Singular Value Decomposition\n\
            - `eigh(a)`: Eigenvalues/vectors for symmetric matrices\n\
            - `cholesky(a)`: Cholesky Decomposition\n\
            - `pseudo_inv(a)`: Moore-Penrose Pseudo-Inverse",
    )?;
    m.add_function(wrap_pyfunction!(inv, m)?)?;
    m.add_function(wrap_pyfunction!(det, m)?)?;
    m.add_function(wrap_pyfunction!(slogdet, m)?)?;
    m.add_function(wrap_pyfunction!(solve, m)?)?;
    m.add_function(wrap_pyfunction!(rank, m)?)?;
    m.add_function(wrap_pyfunction!(transpose, m)?)?;
    m.add_function(wrap_pyfunction!(qr, m)?)?;
    m.add_function(wrap_pyfunction!(svd, m)?)?;
    m.add_function(wrap_pyfunction!(eigh, m)?)?;
    m.add_function(wrap_pyfunction!(cholesky, m)?)?;
    m.add_function(wrap_pyfunction!(pseudo_inv, m)?)?;
    Ok(())
}

#[pymethods]
impl Array {

    // ── Basic linear algebra ──────────────────────────────────────────────

    /// Compute the inverse of a square matrix.
    ///
    /// Uses LU decomposition with partial pivoting.
    ///
    /// Example:
    ///     >>> a = ra.Array([[1, 2], [3, 4]])
    ///     >>> a.inv()
    ///     Array([[-2.0, 1.0], [1.5, -0.5]])
    #[pyo3(name = "inv")]
    pub fn inv_py(&self, py: Python<'_>) -> PyResult<Self> {
        py.allow_threads(|| self.inv_internal())
    }

    /// Solve the linear system Ax = b for x.
    ///
    /// `b` may be a 2D Array (n, k) or a 1D Vector of length n; the
    /// return type matches (Array for Array input, Vector for Vector).
    ///
    /// Example:
    ///     >>> a = ra.Array([[1, 2], [3, 4]])
    ///     >>> x = a.solve(ra.Array([[5], [6]]))
    ///     >>> x = a.solve(Vector([5.0, 6.0]))
    #[pyo3(name = "solve")]
    pub fn solve_py<'py>(&self, b: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        solve_dispatch(self, b)
    }

    /// Return the transpose of the matrix.
    #[pyo3(name = "transpose")]
    pub fn transpose_py(&self) -> Self {
        self.transpose_internal()
    }

    /// Shortcut for transpose.
    pub fn t(&self) -> Self { self.transpose_internal() }

    /// Compute the determinant of a square matrix.
    pub fn det(&self, py: Python<'_>) -> PyResult<f64> { py.allow_threads(|| self.det_internal()) }

    /// Compute the sign and natural log of the absolute value of the
    /// determinant. Returns (sign, logabsdet) where sign is -1.0,
    /// 0.0, or 1.0. Exact-zero determinant gives (0.0, -inf).
    ///
    /// Example:
    ///     >>> a = ra.Array([[1, 2], [3, 4]])
    ///     >>> a.slogdet()
    ///     (-1.0, 1.3862943611198906)
    #[pyo3(name = "slogdet")]
    pub fn slogdet_py(&self, py: Python<'_>) -> PyResult<(f64, f64)> {
        py.allow_threads(|| self.slogdet_internal())
    }

    /// Estimate the rank of the matrix using SVD.
    pub fn rank(&self, py: Python<'_>) -> usize { py.allow_threads(|| self.rank_internal()) }

    /// Compute the trace (sum of diagonal elements) of a square matrix.
    pub fn trace(&self) -> PyResult<f64> {
        self.assert_square("trace")?;
        let n = self.nrows();
        let ncols = self.ncols();
        Ok(self.with_slice_f64(|d| {
            (0..n).map(|i| d[i * ncols + i]).sum::<f64>()
        }))
    }

    /// Frobenius norm: sqrt(sum of squares of all elements) -- the
    /// same value as `norm` (L2 of the flattened array). Uses the
    /// shared fused kernel: f32 storage sums directly in f32 (no
    /// conversion pass); f64 goes through `with_slice_f64`.
    pub fn norm_frobenius(&self) -> f64 {
        use crate::array::numeric::ops::{sum_sq_f32, sum_sq_f64};
        if self.is_f32() && self.is_contiguous() {
            return (sum_sq_f32(self.data_f32()) as f64).sqrt();
        }
        self.with_slice_f64(|d| sum_sq_f64(d).sqrt())
    }

    /// Compute the QR decomposition of the matrix.
    ///
    /// Factors matrix A into an orthogonal matrix Q and an upper triangular matrix R.
    /// The diagonal of R is nonnegative (deterministic sign convention).
    ///
    /// Args:
    ///     mode: "reduced" (default) returns Q (m, k) and R (k, n) with
    ///         k = min(m, n); "complete" returns Q (m, m) and R (m, n).
    ///
    /// Returns:
    ///     A tuple (Q, R) of Arrays.
    #[pyo3(signature = (mode = "reduced"))]
    pub fn qr(&self, py: Python<'_>, mode: &str) -> PyResult<(Self, Self)> { py.allow_threads(|| self.qr_opts_internal(mode)) }

    /// Perform Singular Value Decomposition (SVD).
    ///
    /// Factors the matrix A into U, S, and V^T such that A = U * diag(S) * V^T.
    /// U and V^T are orthogonal matrices, and S contains the singular values
    /// sorted in nonincreasing order.
    ///
    /// Args:
    ///     full_matrices: If true, return full-size U (m x m) and V_T (n x n);
    ///         otherwise thin factors with k = min(m, n) columns/rows.
    ///     compute_uv: If false, return only the Vector of singular values.
    ///
    /// Returns:
    ///     A tuple (U, S, V_T) where U, V_T are Arrays and S is a Vector,
    ///     or just S when compute_uv is false.
    #[pyo3(signature = (full_matrices = false, compute_uv = true))]
    pub fn svd(&self, py: Python<'_>, full_matrices: bool, compute_uv: bool) -> PyResult<PyObject> {
        if !compute_uv {
            let s = py.allow_threads(|| self.svd_values_internal());
            return Ok(s.into_pyobject(py)?.into_any().unbind());
        }
        let (u, s, vt) = py.allow_threads(|| self.svd_opts_internal(full_matrices));
        Ok((u, s, vt).into_pyobject(py)?.into_any().unbind())
    }

    /// Compute the eigenvalues and eigenvectors of a symmetric matrix.
    ///
    /// Returns:
    ///     A tuple (vals, vecs) where vals is a Vector of eigenvalues
    ///     and vecs is an Array of eigenvectors (as columns).
    pub fn eigh(&self, py: Python<'_>) -> PyResult<(Vector, Self)> { py.allow_threads(|| self.eigh_internal()) }

    /// Compute the Cholesky decomposition of a positive-definite symmetric matrix.
    ///
    /// Returns the lower triangular matrix L such that A = LL^T.
    pub fn cholesky(&self, py: Python<'_>) -> PyResult<Self> { py.allow_threads(|| self.cholesky_internal()) }

    /// Compute the Moore-Penrose pseudo-inverse of the matrix using SVD.
    pub fn pseudo_inv(&self, py: Python<'_>) -> PyResult<Self> { py.allow_threads(|| self.pseudo_inv_internal()) }

    pub fn gram_matrix(&self) -> Self {
        let r = self.nrows();
        let c = self.ncols();
        if self.is_f32() {
            let mut out = vec![0.0f32; c * c];
            let contig = self.to_contiguous();
            let d = contig.data_f32();
            let rs = c as isize;
            let cs = 1;
            
            unsafe {
                crate::array::gemm::gemm_f32(
                    c, r, c,
                    d.as_ptr(), cs, rs,
                    d.as_ptr(), rs, cs,
                    out.as_mut_ptr(), c as isize, 1,
                );
            }
            Self::from_flat_f32(out, vec![c, c])
        } else {
            let mut out = vec![0.0; c * c];
            let contig = self.to_contiguous();
            let d = contig.data();
            let rs = c as isize;
            let cs = 1;
            
            unsafe {
                crate::array::gemm::gemm_f64(
                    c, r, c,
                    d.as_ptr(), cs, rs,
                    d.as_ptr(), rs, cs,
                    out.as_mut_ptr(), c as isize, 1,
                );
            }
            Self::from_flat(out, vec![c, c])
        }
    }

    pub fn covariance(&self, py: Python<'_>) -> PyResult<Self> {
        let r = self.nrows();
        if r < 2 { return Err(pyo3::exceptions::PyValueError::new_err("Need at least 2 rows")); }
        let mut mu = self.mean_axis0()?;
        let centered = self.sub_array(&mu.into_array())?;
        let gram = centered.gram_matrix();
        let scale = 1.0 / (r - 1) as f64;
        let scale_any = scale.into_pyobject(py)?.into_any();
        let result = gram.__mul__(&scale_any)?;
        result.extract::<PyRef<Array>>(py).map(|r| r.clone()).map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err("mul result is not an Array")
        })
    }
}

// ── Functional API ───────────────────────────────────────────────────────────

#[pyfunction]
#[pyo3(name = "inv")]
pub fn inv(py: Python<'_>, a: &Array) -> PyResult<Array> { py.allow_threads(|| a.inv_internal()) }

#[pyfunction]
#[pyo3(name = "det")]
pub fn det(py: Python<'_>, a: &Array) -> PyResult<f64> { py.allow_threads(|| a.det_internal()) }

#[pyfunction]
#[pyo3(name = "slogdet")]
pub fn slogdet(py: Python<'_>, a: &Array) -> PyResult<(f64, f64)> {
    py.allow_threads(|| a.slogdet_internal())
}

#[pyfunction]
#[pyo3(name = "solve")]
pub fn solve<'py>(a: &Array, b: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    solve_dispatch(a, b)
}

fn solve_dispatch<'py>(a: &Array, b: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = b.py();
    if let Ok(b_arr) = b.extract::<PyRef<Array>>() {
        let rhs: &Array = &b_arr;
        let res = py.allow_threads(|| a.solve_internal(rhs))?;
        return Ok(res.into_pyobject(py)?.into_any().into());
    }
    if let Ok(t) = b.extract::<PyRef<crate::array::autograd::Tensor>>() {
        let guard = t.data_ptr.read().unwrap();
        let rhs: &Array = &*guard;
        let res = py.allow_threads(|| a.solve_internal(rhs))?;
        return Ok(res.into_pyobject(py)?.into_any().into());
    }
    if let Ok(v) = b.extract::<PyRef<Vector>>() {
        let this = a.clone();
        let rhs = v.clone();
        let res = py.allow_threads(move || this.solve_vector_internal(&rhs))?;
        return Ok(Vector::new(res).into_pyobject(py)?.into_any().into());
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "Expected Array, Tensor, or Vector",
    ))
}

#[pyfunction]
#[pyo3(name = "rank")]
pub fn rank(py: Python<'_>, a: &Array) -> usize { py.allow_threads(|| a.rank_internal()) }

#[pyfunction]
#[pyo3(name = "transpose")]
pub fn transpose(a: &Array) -> Array { a.transpose_internal() }

#[pyfunction(signature = (a, mode = "reduced"))]
#[pyo3(name = "qr")]
pub fn qr(py: Python<'_>, a: &Array, mode: &str) -> PyResult<(Array, Array)> { py.allow_threads(|| a.qr_opts_internal(mode)) }

#[pyfunction(signature = (a, full_matrices = false, compute_uv = true))]
#[pyo3(name = "svd")]
pub fn svd(
    py: Python<'_>,
    a: &Array,
    full_matrices: bool,
    compute_uv: bool,
) -> PyResult<PyObject> {
    if !compute_uv {
        let s = py.allow_threads(|| a.svd_values_internal());
        return Ok(s.into_pyobject(py)?.into_any().unbind());
    }
    let (u, s, vt) = py.allow_threads(|| a.svd_opts_internal(full_matrices));
    Ok((u, s, vt).into_pyobject(py)?.into_any().unbind())
}

#[pyfunction]
#[pyo3(name = "eigh")]
pub fn eigh(py: Python<'_>, a: &Array) -> PyResult<(Vector, Array)> { py.allow_threads(|| a.eigh_internal()) }

#[pyfunction]
#[pyo3(name = "cholesky")]
pub fn cholesky(py: Python<'_>, a: &Array) -> PyResult<Array> { py.allow_threads(|| a.cholesky_internal()) }

#[pyfunction]
#[pyo3(name = "pseudo_inv")]
pub fn pseudo_inv(py: Python<'_>, a: &Array) -> PyResult<Array> { py.allow_threads(|| a.pseudo_inv_internal()) }

impl Array {
    pub fn inv_internal(&self) -> PyResult<Self> {
        self.assert_square("inv")?;
        let n = self.nrows();
        let lda = n;
        let mut a = self.to_vec_f64();
        if a.iter().any(|v| !v.is_finite()) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Matrix contains NaN or infinite values."));
        }
        let pivots = blocked_lu(&mut a, n, lda).ok_or_else(singular_err)?;
        for i in 0..n {
            let d = a[i * lda + i];
            if !d.is_finite() || d.abs() < 1e-12 {
                return Err(singular_err());
            }
        }
        let mut g: Vec<usize> = (0..n).collect();
        for i in 0..n {
            g.swap(i, pivots[i]);
        }
        let mut x = vec![0.0f64; n * n];
        for i in 0..n {
            x[i * n + g[i]] = 1.0;
        }
        let nblocks = (n + LU_BLOCK - 1) / LU_BLOCK;
        for bi in 0..nblocks {
            let ib = bi * LU_BLOCK;
            let kb = LU_BLOCK.min(n - ib);
            if n * kb * kb >= LU_PAR_MIN {
                // columns are independent (row dependencies stay within a column)
                let xp = ParF64(x.as_mut_ptr());
                let ap = ParF64(a.as_mut_ptr());
                (0..n).into_par_iter().for_each(|c| unsafe {
                    for r in ib..ib + kb {
                        let arow = ap.add(r * lda);
                        let mut s = *xp.add(r * n + c);
                        for kk in ib..r {
                            s -= *arow.add(kk) * *xp.add(kk * n + c);
                        }
                        *xp.add(r * n + c) = s;
                    }
                });
            } else {
                for r in ib..ib + kb {
                    let base = r * lda;
                    for c in 0..n {
                        let mut s = x[r * n + c];
                        for k in ib..r {
                            s -= a[base + k] * x[k * n + c];
                        }
                        x[r * n + c] = s;
                    }
                }
            }
            for bj in (bi + 1)..nblocks {
                let jb = bj * LU_BLOCK;
                let nbj = LU_BLOCK.min(n - jb);
                unsafe {
                    sub_product(
                        x.as_mut_ptr().add(jb * n), nbj, n, n,
                        a.as_ptr().add(jb * lda + ib), kb, lda,
                        x.as_ptr().add(ib * n), n, n,
                    );
                }
            }
        }
        for bi in (0..nblocks).rev() {
            let ib = bi * LU_BLOCK;
            let kb = LU_BLOCK.min(n - ib);
            if n * kb * kb >= LU_PAR_MIN {
                let xp = ParF64(x.as_mut_ptr());
                let ap = ParF64(a.as_mut_ptr());
                (0..n).into_par_iter().for_each(|c| unsafe {
                    for r in (ib..ib + kb).rev() {
                        let arow = ap.add(r * lda);
                        let mut s = *xp.add(r * n + c);
                        for kk in r + 1..ib + kb {
                            s -= *arow.add(kk) * *xp.add(kk * n + c);
                        }
                        *xp.add(r * n + c) = s / *arow.add(r);
                    }
                });
            } else {
                for r in (ib..ib + kb).rev() {
                    let base = r * lda;
                    let piv = a[base + r];
                    for c in 0..n {
                        let mut s = x[r * n + c];
                        for k in r + 1..ib + kb {
                            s -= a[base + k] * x[k * n + c];
                        }
                        x[r * n + c] = s / piv;
                    }
                }
            }
            for bj in 0..bi {
                let jb = bj * LU_BLOCK;
                let nbj = LU_BLOCK.min(n - jb);
                unsafe {
                    sub_product(
                        x.as_mut_ptr().add(jb * n), nbj, n, n,
                        a.as_ptr().add(jb * lda + ib), kb, lda,
                        x.as_ptr().add(ib * n), n, n,
                    );
                }
            }
        }
        Ok(Self::from_flat(x, vec![n, n]))
    }

    pub fn solve_internal(&self, b: &Array) -> PyResult<Self> {
        self.assert_square("solve")?;
        let n = self.nrows();
        if b.nrows() != n {
            return Err(pyo3::exceptions::PyValueError::new_err("b rows != A rows"));
        }
        let k = b.ncols();
        let (mut lu, pivots) = self.lu_factor_checked()?;
        let mut rhs = b.to_vec_f64();
        lu_solve_apply(&mut lu, n, &pivots, &mut rhs, n, k);
        Ok(Self::from_flat(rhs, vec![n, k]))
    }

    pub fn solve_vector_internal(&self, b: &Vector) -> PyResult<Vec<f64>> {
        self.assert_square("solve")?;
        let n = self.nrows();
        if b.len_internal() != n {
            return Err(pyo3::exceptions::PyValueError::new_err("b length != A rows"));
        }
        let (mut lu, pivots) = self.lu_factor_checked()?;
        Ok(b.with_slice(|s| {
            let mut rhs = s.to_vec();
            lu_solve_apply(&mut lu, n, &pivots, &mut rhs, n, 1);
            rhs
        }))
    }

    fn lu_factor_checked(&self) -> PyResult<(Vec<f64>, Vec<usize>)> {
        let n = self.nrows();
        let mut lu = self.to_vec_f64();
        if lu.iter().any(|v| !v.is_finite()) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Matrix contains NaN or infinite values."));
        }
        let pivots = blocked_lu(&mut lu, n, n).ok_or_else(solve_singular_err)?;
        for i in 0..n {
            let d = lu[i * n + i];
            if !d.is_finite() || d.abs() < 1e-12 {
                return Err(solve_singular_err());
            }
        }
        Ok((lu, pivots))
    }

    pub fn det_internal(&self) -> PyResult<f64> {
        self.assert_square("det")?;
        let n = self.nrows();
        let mut a = self.to_vec_f64();
        match blocked_lu(&mut a, n, n) {
            None => Ok(0.0),
            Some(pivots) => {
                let mut d = 1.0f64;
                let mut swaps = 0usize;
                for i in 0..n {
                    if pivots[i] != i {
                        swaps += 1;
                    }
                    d *= a[i * n + i];
                }
                Ok(if swaps % 2 == 1 { -d } else { d })
            }
        }
    }

    pub fn slogdet_internal(&self) -> PyResult<(f64, f64)> {
        self.assert_square("slogdet")?;
        let n = self.nrows();
        let mut a = self.to_vec_f64();
        if a.iter().any(|v| !v.is_finite()) {
            return Ok((f64::NAN, f64::NAN));
        }
        match blocked_lu(&mut a, n, n) {
            None => Ok((0.0, f64::NEG_INFINITY)),
            Some(pivots) => {
                let mut sign = 1.0f64;
                let mut logabs = 0.0f64;
                let mut swaps = 0usize;
                for i in 0..n {
                    if pivots[i] != i {
                        swaps += 1;
                    }
                    let u = a[i * n + i];
                    if u < 0.0 {
                        sign = -sign;
                    }
                    logabs += u.abs().ln();
                }
                if swaps % 2 == 1 {
                    sign = -sign;
                }
                Ok((sign, logabs))
            }
        }
    }

    pub fn rank_internal(&self) -> usize {
        let m = self.to_mat();
        let svd = m.thin_svd().unwrap();
        let s = svd.S().column_vector();
        let tol = 1e-10 * s[0].abs().max(1.0);
        (0..s.nrows()).filter(|&i| s[i].abs() > tol).count()
    }

    pub fn qr_opts_internal(&self, mode: &str) -> PyResult<(Self, Self)> {
        let complete = match mode {
            "reduced" => false,
            "complete" => true,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "qr mode must be 'reduced' or 'complete'",
                ))
            }
        };
        let m = self.nrows();
        let n = self.ncols();
        let k = m.min(n);
        let q_cols = if complete { m } else { k };
        let r_rows = if complete { m } else { k };
        if m == 0 || n == 0 {
            let q = Self::from_flat(vec![0.0; m * q_cols], vec![m, q_cols]);
            let r = Self::from_flat(vec![0.0; r_rows * n], vec![r_rows, n]);
            return Ok((q, r));
        }
        let owned;
        let slice: &[f64] = if self.is_f32() || !self.is_contiguous() {
            owned = self.to_vec_f64();
            &owned
        } else {
            self.data()
        };
        // Blocked in-house path where the measured crossover beats faer:
        // k <= 512 (1.05-1.17x) and k >= 1024 (1.03-1.09x); faer keeps the
        // 512 < k < 1024 band (0.93-0.96x).
        if k <= QR_BLOCKED_MIN || k >= QR_BLOCKED_BIG {
            let (q_vec, r_vec) = blocked_qr_internal(slice, m, n, complete);
            return Ok((
                Self::from_flat(q_vec, vec![m, q_cols]),
                Self::from_flat(r_vec, vec![r_rows, n]),
            ));
        }
        // Zero-copy row-major view; faer copies into its own column-major
        // blocked compact-WY Householder factorization.
        let a = unsafe { MatRef::from_raw_parts(slice.as_ptr(), m, n, n as isize, 1) };
        let qr = a.qr();
        let r_thin = qr.thin_R();
        let flip: Vec<bool> = (0..k).map(|j| r_thin[(j, j)] < 0.0).collect();
        let q_mat = if q_cols == m { qr.compute_Q() } else { qr.compute_thin_Q() };
        let mut q_vec = colmajor_to_rowmajor(q_mat.as_ref());
        let mut r_vec = vec![0.0; r_rows * n];
        for i in 0..k {
            for j in 0..n {
                r_vec[i * n + j] = r_thin[(i, j)];
            }
        }
        for j in 0..k {
            if flip[j] {
                for i in 0..m {
                    q_vec[i * q_cols + j] = -q_vec[i * q_cols + j];
                }
                for c in 0..n {
                    r_vec[j * n + c] = -r_vec[j * n + c];
                }
            }
        }
        Ok((
            Self::from_flat(q_vec, vec![m, q_cols]),
            Self::from_flat(r_vec, vec![r_rows, n]),
        ))
    }

    pub fn svd_internal(&self) -> (Self, Vector, Self) {
        self.svd_opts_internal(false)
    }

    pub fn svd_opts_internal(&self, full_matrices: bool) -> (Self, Vector, Self) {
        let m = self.to_mat();
        let svd = if full_matrices {
            m.svd().unwrap()
        } else {
            m.thin_svd().unwrap()
        };
        let u = Self::from_mat(svd.U().to_owned());
        let s_col = svd.S().column_vector();
        let k = s_col.nrows();
        let s_vec: Vec<f64> = (0..k).map(|i| s_col[i]).collect();
        let vt = Self::from_mat(svd.V().to_owned().transpose().to_owned());
        (u, Vector::new(s_vec), vt)
    }

    pub fn svd_values_internal(&self) -> Vector {
        let m = self.to_mat();
        let svd = m.thin_svd().unwrap();
        let s_col = svd.S().column_vector();
        let s_vec: Vec<f64> = (0..s_col.nrows()).map(|i| s_col[i]).collect();
        Vector::new(s_vec)
    }

    pub fn eigh_internal(&self) -> PyResult<(Vector, Self)> {
        self.assert_square("eigh")?;
        let n = self.nrows();
        if n == 0 {
            return Ok((Vector::new(vec![]), Self::from_flat(vec![], vec![0, 0])));
        }
        let owned;
        let slice: &[f64] = if self.is_f32() || !self.is_contiguous() {
            owned = self.to_vec_f64();
            &owned
        } else {
            self.data()
        };
        // Zero-copy row-major view: faer copies the lower triangle into its
        // column-major workspace before the blocked tridiagonalization.
        let a = unsafe { MatRef::from_raw_parts(slice.as_ptr(), n, n, n as isize, 1) };
        let eig = a.self_adjoint_eigen(faer::Side::Lower).unwrap();
        let sv = eig.S().column_vector();
        let vals: Vec<f64> = (0..n).map(|i| sv[i]).collect();
        let mut u = colmajor_to_rowmajor(eig.U());
        // Deterministic sign convention: largest-|.| entry per eigenvector is positive.
        for j in 0..n {
            let mut bi = 0usize;
            let mut ba = u[j].abs();
            for i in 1..n {
                let v = u[i * n + j].abs();
                if v > ba {
                    ba = v;
                    bi = i;
                }
            }
            if u[bi * n + j] < 0.0 {
                for i in 0..n {
                    u[i * n + j] = -u[i * n + j];
                }
            }
        }
        Ok((Vector::new(vals), Self::from_flat(u, vec![n, n])))
    }

    pub fn cholesky_internal(&self) -> PyResult<Self> {
        self.assert_square("cholesky")?;
        let n = self.nrows();
        if n < CHOLESKY_GEMM_MIN {
            return self.cholesky_faer_internal();
        }
        let mut buf: Vec<f64> = if self.is_f32() || !self.is_contiguous() {
            self.to_vec_f64()
        } else {
            self.data().to_vec()
        };
        // LAPACK uplo=Lower parity: only the lower triangle of the input is
        // referenced; mirror it so the in-place factorization sees a
        // symmetric matrix.
        for r in 0..n {
            let rr = r * n;
            for c in r + 1..n {
                buf[rr + c] = buf[c * n + r];
            }
        }
        if !blocked_potrf(&mut buf, n, n) {
            return Err(not_pd_err());
        }
        // LAPACK parity guard: reject tiny trailing pivots; numerical PD
        // requires every diagonal above sqrt(eps)*max_diag.
        let mut max_diag = 0.0f64;
        for i in 0..n {
            let d = buf[i * n + i];
            if !(d > 0.0) {
                return Err(not_pd_err());
            }
            if d > max_diag { max_diag = d; }
        }
        let cut = f64::EPSILON.sqrt() * max_diag;
        for i in 0..n {
            if buf[i * n + i] < cut {
                return Err(not_pd_err());
            }
        }
        // Zero the upper triangle: the blocked factorization leaves partial
        // Schur updates there; numpy/torch return a strict lower factor.
        for r in 0..n {
            let rr = r * n;
            for c in r + 1..n {
                buf[rr + c] = 0.0;
            }
        }
        let res = Self::from_flat(buf, vec![n, n]);
        if self.is_f32() {
            res.cast_numeric("float32")
        } else {
            Ok(res)
        }
    }

    /// Small-n fast path (n < CHOLESKY_GEMM_MIN): faer's LLT on a
    /// zero-copy row-major view; faer copies the lower triangle into its
    /// own column-major workspace.
    fn cholesky_faer_internal(&self) -> PyResult<Self> {
        let n = self.nrows();
        let owned;
        let slice: &[f64] = if self.is_f32() || !self.is_contiguous() {
            owned = self.to_vec_f64();
            &owned
        } else {
            self.data()
        };
        let a = unsafe { MatRef::from_raw_parts(slice.as_ptr(), n, n, n as isize, 1) };
        match a.llt(faer::Side::Lower) {
            Ok(llt) => {
                let lf = llt.L();
                let mut max_diag = 0.0f64;
                for i in 0..n {
                    let d = lf[(i, i)];
                    if !(d > 0.0) {
                        return Err(not_pd_err());
                    }
                    if d > max_diag { max_diag = d; }
                }
                let cut = f64::EPSILON.sqrt() * max_diag;
                for i in 0..n {
                    if lf[(i, i)] < cut {
                        return Err(not_pd_err());
                    }
                }
                let l = colmajor_to_rowmajor(lf);
                let res = Self::from_flat(l, vec![n, n]);
                if self.is_f32() {
                    res.cast_numeric("float32")
                } else {
                    Ok(res)
                }
            }
            Err(_) => Err(not_pd_err()),
        }
    }

    pub fn pseudo_inv_internal(&self) -> PyResult<Self> {
        let (u, s_vec, vt) = self.svd_internal();
        let tol = 1e-10;
        let k = s_vec.len_internal();
        let mut s_inv_data = vec![0.0; k * k];
        s_vec.with_slice(|s| {
            for i in 0..k {
                s_inv_data[i*k+i] = if s[i].abs() > tol { 1.0 / s[i] } else { 0.0 };
            }
        });
        let s_inv = Self::from_flat(s_inv_data, vec![k, k]);
        let ut = u.transpose_internal();
        let vs = vt.transpose_internal().matmul_array(&s_inv)?;
        Ok(vs.matmul_array(&ut)?)
    }

    fn assert_square(&self, op: &str) -> PyResult<()> {
        if self.nrows() != self.ncols() {
            Err(pyo3::exceptions::PyValueError::new_err(
                format!("{} requires square matrix, got {:?}", op, self.shape)))
        } else { Ok(()) }
    }
}

/// Transpose a matrix into a row-major `Vec<f64>`. Cache-blocked and
/// parallel above 16k elements; falls back to scalar copy otherwise.
fn colmajor_to_rowmajor(m: MatRef<'_, f64>) -> Vec<f64> {
    let (r, c) = (m.nrows(), m.ncols());
    let mut out = vec![0.0; r * c];
    let contiguous_colmajor = m.col_stride() == 1 && m.row_stride() == r as isize;
    if contiguous_colmajor && r * c >= 16_384 {
        out.par_chunks_mut(64 * c.max(1))
            .enumerate()
            .for_each(|(ti, chunk)| {
                let i0 = ti * 64;
                let i1 = (i0 + 64).min(r);
                let mut j0 = 0;
                while j0 < c {
                    let j1 = (j0 + 64).min(c);
                    for j in j0..j1 {
                        for i in i0..i1 {
                            chunk[(i - i0) * c + j] = m[(i, j)];
                        }
                    }
                    j0 += 64;
                }
            });
    } else {
        for i in 0..r {
            for j in 0..c {
                out[i * c + j] = m[(i, j)];
            }
        }
    }
    out
}

const LU_BLOCK: usize = 64;
const LU_PAR_MIN: usize = 16_384;
const POTRF_BLOCK: usize = 128;
/// Below this order faer's LLT beats the blocked GEMM path (measured
/// crossover: faer 4.5x faster at n=128, parity at n=512).
const CHOLESKY_GEMM_MIN: usize = 512;

/// Raw buffer handle for disjoint-column parallel closures.
#[derive(Clone, Copy)]
struct ParF64(*mut f64);
unsafe impl Send for ParF64 {}
unsafe impl Sync for ParF64 {}
impl ParF64 {
    #[inline]
    unsafe fn add(self, offset: usize) -> *mut f64 {
        self.0.add(offset)
    }
}

fn singular_err() -> PyErr {
    pyo3::exceptions::PyValueError::new_err(
        "Matrix is singular or near-singular (det ~ 0). Cannot compute inverse.")
}

fn solve_singular_err() -> PyErr {
    pyo3::exceptions::PyValueError::new_err(
        "Matrix is singular or near-singular. Cannot solve.")
}

fn not_pd_err() -> PyErr {
    pyo3::exceptions::PyValueError::new_err(
        "Matrix is not positive definite. Cholesky requires a symmetric positive definite matrix.")
}

/// dst = dst - lhs @ rhs  (row-major buffers, dst is m x n at dst with row
/// stride dst_rs; lhs is m x k; rhs is k x rhs_n).
///
/// # Safety
/// All pointers must be valid for their dims/strides and the regions must
/// not alias each other.
unsafe fn sub_product(
    dst: *mut f64, m: usize, _n: usize, dst_rs: usize,
    lhs: *const f64, k: usize, lhs_rs: usize,
    rhs: *const f64, rhs_n: usize, rhs_rs: usize,
) {
    crate::array::gemm::gemm_f64_accum(
        m, k, rhs_n,
        lhs, lhs_rs as isize, 1,
        rhs, rhs_rs as isize, 1,
        dst, dst_rs as isize, 1,
        -1.0f64,
    );
}

/// Solve `L U x = P b` in place on `b` (row-major n x k) using the
/// blocked right-looking structure of `inv_internal`: apply the row
/// interchanges, blocked forward substitution against the unit-lower
/// factor, then blocked back substitution against the upper factor.
fn lu_solve_apply(a: &mut [f64], lda: usize, pivots: &[usize], b: &mut [f64], n: usize, k: usize) {
    for i in 0..n {
        let p = pivots[i];
        if p != i {
            for c in 0..k {
                b.swap(i * k + c, p * k + c);
            }
        }
    }
    let nblocks = (n + LU_BLOCK - 1) / LU_BLOCK;
    for bi in 0..nblocks {
        let ib = bi * LU_BLOCK;
        let kb = LU_BLOCK.min(n - ib);
        if n * kb * kb >= LU_PAR_MIN {
            let bp = ParF64(b.as_mut_ptr());
            let ap = ParF64(a.as_mut_ptr());
            (0..k).into_par_iter().for_each(|c| unsafe {
                for r in ib..ib + kb {
                    let arow = ap.add(r * lda);
                    let mut s = *bp.add(r * k + c);
                    for kk in ib..r {
                        s -= *arow.add(kk) * *bp.add(kk * k + c);
                    }
                    *bp.add(r * k + c) = s;
                }
            });
        } else {
            for r in ib..ib + kb {
                let base = r * lda;
                for c in 0..k {
                    let mut s = b[r * k + c];
                    for kk in ib..r {
                        s -= a[base + kk] * b[kk * k + c];
                    }
                    b[r * k + c] = s;
                }
            }
        }
        for bj in (bi + 1)..nblocks {
            let jb = bj * LU_BLOCK;
            let nbj = LU_BLOCK.min(n - jb);
            unsafe {
                sub_product(
                    b.as_mut_ptr().add(jb * k), nbj, k, k,
                    a.as_ptr().add(jb * lda + ib), kb, lda,
                    b.as_ptr().add(ib * k), k, k,
                );
            }
        }
    }
    for bi in (0..nblocks).rev() {
        let ib = bi * LU_BLOCK;
        let kb = LU_BLOCK.min(n - ib);
        if n * kb * kb >= LU_PAR_MIN {
            let bp = ParF64(b.as_mut_ptr());
            let ap = ParF64(a.as_mut_ptr());
            (0..k).into_par_iter().for_each(|c| unsafe {
                for r in (ib..ib + kb).rev() {
                    let arow = ap.add(r * lda);
                    let mut s = *bp.add(r * k + c);
                    for kk in r + 1..ib + kb {
                        s -= *arow.add(kk) * *bp.add(kk * k + c);
                    }
                    *bp.add(r * k + c) = s / *arow.add(r);
                }
            });
        } else {
            for r in (ib..ib + kb).rev() {
                let base = r * lda;
                let piv = a[base + r];
                for c in 0..k {
                    let mut s = b[r * k + c];
                    for kk in r + 1..ib + kb {
                        s -= a[base + kk] * b[kk * k + c];
                    }
                    b[r * k + c] = s / piv;
                }
            }
        }
        for bj in 0..bi {
            let jb = bj * LU_BLOCK;
            let nbj = LU_BLOCK.min(n - jb);
            unsafe {
                sub_product(
                    b.as_mut_ptr().add(jb * k), nbj, k, k,
                    a.as_ptr().add(jb * lda + ib), kb, lda,
                    b.as_ptr().add(ib * k), k, k,
                );
            }
        }
    }
}

/// Right-looking blocked LU with partial pivoting (getrf-style), row-major.
/// Factors `a` in place (L below the diagonal with implicit unit diagonal,
/// U on/above) and returns the row interchanges: row `i` was swapped with
/// row `pivots[i]` at step `i`.
/// Returns `None` on an exact zero pivot (singular matrix).
fn blocked_lu(a: &mut [f64], n: usize, lda: usize) -> Option<Vec<usize>> {
    let mut pivots = vec![0usize; n];
    let mut k = 0usize;
    while k < n {
        let kb = LU_BLOCK.min(n - k);
        let kend = k + kb;
        for i in k..kend {
            let mut p = i;
            let mut mx = a[i * lda + i].abs();
            for r in i + 1..n {
                let v = a[r * lda + i].abs();
                if v > mx {
                    mx = v;
                    p = r;
                }
            }
            if mx == 0.0 {
                return None;
            }
            pivots[i] = p;
            if p != i {
                for j in 0..n {
                    a.swap(i * lda + j, p * lda + j);
                }
            }
            let piv = a[i * lda + i];
            for r in i + 1..n {
                a[r * lda + i] /= piv;
            }
            let m = n - i - 1;
            let w = kend - i - 1;
            if m > 0 && w > 0 {
                let par = if m * w >= 65_536 { Par::rayon(0) } else { Par::Seq };
                unsafe {
                    let l = MatRef::from_raw_parts(a.as_ptr().add((i + 1) * lda + i), m, 1, lda as isize, 1);
                    let u = MatRef::from_raw_parts(a.as_ptr().add(i * lda + i + 1), 1, w, lda as isize, 1);
                    let d = MatMut::from_raw_parts_mut(
                        a.as_mut_ptr().add((i + 1) * lda + i + 1),
                        m, w, lda as isize, 1,
                    );
                    faer::linalg::matmul::matmul(d, Accum::Add, l, u, -1.0f64, par);
                }
            }
        }
        let t = kend;
        if t < n {
            let par = if kb * kb * (n - t) >= 262_144 { Par::rayon(0) } else { Par::Seq };
            unsafe {
                let tri = MatRef::from_raw_parts(a.as_ptr().add(k * lda + k), kb, kb, lda as isize, 1);
                let rhs = MatMut::from_raw_parts_mut(
                    a.as_mut_ptr().add(k * lda + t),
                    kb, n - t, lda as isize, 1,
                );
                faer::linalg::triangular_solve::solve_unit_lower_triangular_in_place(tri, rhs, par);
            }
            unsafe {
                sub_product(
                    a.as_mut_ptr().add(t * lda + t), n - t, n - t, lda,
                    a.as_ptr().add(t * lda + k), kb, lda,
                    a.as_ptr().add(k * lda + t), n - t, lda,
                );
            }
        }
        k = t;
    }
    Some(pivots)
}

/// Unblocked lower Cholesky (dpotf2-style) on a contiguous `kb x kb`
/// scratch panel (leading dimension `kb`). The row and column of the
/// pivot are scaled together so the panel stays symmetric; the upper
/// triangle then holds the row-scaled intermediates (not L). Returns
/// `false` on a non-positive or NaN diagonal (not positive definite).
fn potrf_panel(a: &mut [f64], kb: usize) -> bool {
    for j in 0..kb {
        let dj = j * kb + j;
        let d = a[dj];
        if !(d > 0.0) {
            return false;
        }
        let ajj = d.sqrt();
        a[dj] = ajj;
        let inv = 1.0 / ajj;
        for i in j + 1..kb {
            a[i * kb + j] *= inv;
        }
        for c in j + 1..kb {
            a[j * kb + c] *= inv;
        }
        for i in j + 1..kb {
            let lij = a[i * kb + j];
            if lij != 0.0 {
                for c in j + 1..kb {
                    a[i * kb + c] -= lij * a[j * kb + c];
                }
            }
        }
    }
    true
}

/// Right-looking blocked lower Cholesky (dpotrf-style), row-major: panel
/// factorization on a contiguous scratch block, triangular solve for L10,
/// then the trailing update A11 -= L10 * L10^T routed through the
/// in-house GEMM. Factors `a` in place (L below the diagonal with its
/// explicit diagonal). Returns `false` on a non-positive or NaN diagonal
/// (not positive definite).
fn blocked_potrf(a: &mut [f64], n: usize, lda: usize) -> bool {
    let mut scratch = vec![0.0f64; POTRF_BLOCK * POTRF_BLOCK];
    let mut k = 0usize;
    while k < n {
        let kb = POTRF_BLOCK.min(n - k);
        for i in 0..kb {
            scratch[i * kb..i * kb + kb]
                .copy_from_slice(&a[(k + i) * lda + k..(k + i) * lda + k + kb]);
        }
        if !potrf_panel(&mut scratch[..kb * kb], kb) {
            return false;
        }
        for i in 0..kb {
            a[(k + i) * lda + k..(k + i) * lda + k + kb]
                .copy_from_slice(&scratch[i * kb..i * kb + kb]);
        }
        let kend = k + kb;
        if kend >= n {
            break;
        }
        let m = n - kend;
        // L10 = A10 * L00^{-T}: solve L00 * X = A10^T in place; the rhs
        // view is A10 transposed (row stride 1, column stride lda), so the
        // result lands back in A10's storage.
        let par = if m * kb >= LU_PAR_MIN { Par::rayon(0) } else { Par::Seq };
        unsafe {
            let tri = MatRef::from_raw_parts(a.as_ptr().add(k * lda + k), kb, kb, lda as isize, 1);
            let rhs = MatMut::from_raw_parts_mut(
                a.as_mut_ptr().add(kend * lda + k),
                kb, m, 1, lda as isize,
            );
            faer::linalg::triangular_solve::solve_lower_triangular_in_place(tri, rhs, par);
        }
        // SYRK-form trailing: only the block lower-triangle of A11 needs
        // A11 -= L10 * L10^T (diagonal cells computed in full; POTRF_BLOCK
        // divides the cell size so each next panel sits inside one diagonal
        // cell). Strictly-upper cells stay stale and are zeroed at output.
        let nb = if n <= 1024 { 256usize } else { 512 };
        let ncell = (m + nb - 1) / nb;
        for bj in 0..ncell {
            let j0 = bj * nb;
            let jb = nb.min(m - j0);
            for bi in bj..ncell {
                let i0 = bi * nb;
                let ib = nb.min(m - i0);
                unsafe {
                    crate::array::gemm::gemm_f64_accum(
                        ib, kb, jb,
                        a.as_ptr().add((kend + i0) * lda + k), lda as isize, 1,
                        a.as_ptr().add((kend + j0) * lda + k), 1, lda as isize,
                        a.as_mut_ptr().add((kend + i0) * lda + kend + j0), lda as isize, 1,
                        -1.0f64,
                    );
                }
            }
        }
        k = kend;
    }
    true
}

// ---- blocked QR -------------------------------------------------------
// k-range where the in-house blocked QR beats faer (3-run medians of the
// interleaved crossover sweep): k <= 512 -> 1.05-1.17x, k >= 1024 ->
// 1.03-1.09x; the 512 < k < 1024 band stays on faer (0.93-0.96x).
const QR_NB: usize = 64;
const QR_BLOCKED_MIN: usize = 512;
const QR_BLOCKED_BIG: usize = 1024;

/// QR panel dot: sum(a[i] * b[i]) over `n` elements — AVX2 kernel because
/// LLVM will not vectorize the scalar FP reduction (ordering semantics).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn qr_dot_avx2(a: *const f64, b: *const f64, n: usize) -> f64 {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    let mut acc = _mm256_setzero_pd();
    while i + 4 <= n {
        let x = _mm256_loadu_pd(a.add(i));
        let y = _mm256_loadu_pd(b.add(i));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(x, y));
        i += 4;
    }
    let mut tmp = [0.0f64; 4];
    _mm256_storeu_pd(tmp.as_mut_ptr(), acc);
    let mut s = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    while i < n {
        s += *a.add(i) * *b.add(i);
        i += 1;
    }
    s
}

/// QR panel axpy: y[i] += k * x[i] — AVX2/FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn qr_axpy_fma(y: *mut f64, x: *const f64, k: f64, n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    let kk = _mm256_set1_pd(k);
    while i + 4 <= n {
        let yv = _mm256_loadu_pd(y.add(i));
        let xv = _mm256_loadu_pd(x.add(i));
        _mm256_storeu_pd(y.add(i), _mm256_fmadd_pd(kk, xv, yv));
        i += 4;
    }
    while i < n {
        *y.add(i) += k * *x.add(i);
        i += 1;
    }
}

#[inline]
fn qr_dot(a: *const f64, b: *const f64, n: usize) -> f64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if std::arch::is_x86_feature_detected!("avx2") {
            return qr_dot_avx2(a, b, n);
        }
    }
    unsafe {
        let mut s = 0.0f64;
        let mut i = 0usize;
        while i < n {
            s += *a.add(i) * *b.add(i);
            i += 1;
        }
        s
    }
}

#[inline]
fn qr_axpy(y: *mut f64, x: *const f64, k: f64, n: usize) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            qr_axpy_fma(y, x, k, n);
            return;
        }
    }
    unsafe {
        let mut i = 0usize;
        while i < n {
            *y.add(i) += k * *x.add(i);
            i += 1;
        }
    }
}

/// Blocked Householder QR (row-major `m x n`, `lda = n`) on the in-house
/// GEMM: panel factorization on a column-major scratch with the serial
/// dot/axpy work in AVX2 kernels, trailing update A1 -= (V T^T)(V^T A1)
/// via three `gemm_f64_accum` calls, then Q formed from the saved block
/// reflectors (panels in reverse order). Returns row-major `(q, r)` with
/// `q: m x q_cols`, `r: r_rows x n`, positive R diagonal (same sign
/// convention as the faer path).
fn blocked_qr_internal(
    src: &[f64],
    m: usize,
    n: usize,
    complete: bool,
) -> (Vec<f64>, Vec<f64>) {
    let lda = n;
    let nb = QR_NB;
    let mut a = src.to_vec();
    let k = m.min(n);
    let qc = if complete { m } else { k };
    let rr = if complete { m } else { k };
    let mut betas: Vec<f64> = Vec::with_capacity(k);
    // one block reflector per panel: (j, p, T p x p row-major upper)
    let mut panels: Vec<(usize, usize, Vec<f64>)> = Vec::new();
    let mut vs: Vec<f64> = Vec::new();
    let mut j = 0usize;
    while j < k {
        let p = nb.min(k - j);
        let mut t = vec![0.0f64; p * p];
        // ---- panel factorization on a column-major scratch (mp x p): all
        // serial work runs on contiguous cache-resident data
        let mp = m - j;
        let mut ps = vec![0.0f64; mp * p];
        for r in 0..mp {
            let base = (j + r) * lda + j;
            for cc in 0..p {
                ps[cc * mp + r] = a[base + cc];
            }
        }
        let mut dots = vec![0.0f64; p];
        let mut u = vec![0.0f64; p];
        for ci in 0..p {
            let colb = ci * mp;
            // column ci of the panel spans rows ci..mp (diagonal at row ci;
            // rows < ci are R-region and stay untouched)
            let mut tmax = 0.0f64;
            for r in ci + 1..mp {
                let v = ps[colb + r].abs();
                if v > tmax {
                    tmax = v;
                }
            }
            let head = ps[colb + ci];
            if tmax == 0.0 {
                // zero tail: identity reflector, beta = head
                betas.push(head);
                for r in ci + 1..mp {
                    ps[colb + r] = 0.0;
                }
                continue;
            }
            let mut ss = 0.0f64;
            for r in ci + 1..mp {
                let x = ps[colb + r] / tmax;
                ss += x * x;
            }
            let tnorm = tmax * ss.sqrt();
            let norm = head.hypot(tnorm);
            let sign = if head >= 0.0 { 1.0 } else { -1.0 };
            let beta = -sign * norm;
            let gamma = head - beta;
            let tau = (beta - head) / beta;
            for r in ci + 1..mp {
                ps[colb + r] /= gamma;
            }
            ps[colb + ci] = beta;
            betas.push(beta);
            // apply H_c to panel columns ci+1..p (serial: rayon per-column
            // spawn overhead measured net-negative at these sizes)
            if ci + 1 < p {
                let nc2 = p - ci - 1;
                let n_tail = mp - (ci + 1);
                let vtail = unsafe { ps.as_ptr().add(colb + ci + 1) };
                for cc in 0..nc2 {
                    let oi = (ci + 1 + cc) * mp;
                    let mut s = ps[oi + ci];
                    s += qr_dot(vtail, unsafe { ps.as_ptr().add(oi + ci + 1) }, n_tail);
                    dots[cc] = s;
                }
                for cc in 0..nc2 {
                    let oi = (ci + 1 + cc) * mp;
                    let kd = -tau * dots[cc];
                    ps[oi + ci] += kd;
                    qr_axpy(unsafe { ps.as_mut_ptr().add(oi + ci + 1) }, vtail, kd, n_tail);
                }
            }
            // T update: column ci of T (forward-order block H0..Hp-1 =
            // I - V T V^T): t = -tau * T[0..ci,0..ci] * u, u_i = v_i^T v_c
            if tau != 0.0 && ci > 0 {
                let n_tail = mp - (ci + 1);
                for ii in 0..ci {
                    let oi = ii * mp;
                    let mut s = ps[oi + ci];
                    s += qr_dot(
                        unsafe { ps.as_ptr().add(oi + ci + 1) },
                        unsafe { ps.as_ptr().add(colb + ci + 1) },
                        n_tail,
                    );
                    u[ii] = s;
                }
                for ai in 0..ci {
                    let mut acc = 0.0f64;
                    for bi in ai..ci {
                        acc += t[ai * p + bi] * u[bi];
                    }
                    t[ai * p + ci] = -tau * acc;
                }
            }
            if tau != 0.0 {
                t[ci * p + ci] = tau;
            }
        }
        // writeback panel region (rows j..m) row-form
        for r in 0..mp {
            let dst = (j + r) * lda + j;
            for cc in 0..p {
                a[dst + cc] = ps[cc * mp + r];
            }
        }
        let kend = j + p;
        // unit diagonal for the block GEMMs (betas already saved)
        for ci in 0..p {
            a[(j + ci) * lda + (j + ci)] = 1.0;
        }
        // ---- trailing update: A1 -= (V T^T) * (V^T * A1), A1 rows j..m
        let n1 = n - kend;
        if n1 > 0 {
            vs.clear();
            vs.resize(mp * p, 0.0);
            for r in 0..mp {
                for cc in 0..p {
                    // V is lower-unit: strictly-upper panel entries are R
                    // values and must read as zero
                    vs[r * p + cc] = if cc <= r {
                        a[(j + r) * lda + (j + cc)]
                    } else {
                        0.0
                    };
                }
            }
            // z = V * T^T (small GEMM; avoids scalar tri-multiplies)
            let mut z = vec![0.0f64; mp * p];
            unsafe {
                crate::array::gemm::gemm_f64_accum(
                    mp, p, p,
                    vs.as_ptr(), p as isize, 1,
                    t.as_ptr(), 1, p as isize,
                    z.as_mut_ptr(), p as isize, 1,
                    1.0f64,
                );
            }
            let mut g = vec![0.0f64; p * n1];
            unsafe {
                // G = V^T * A1; V row-major (mp x p, rs = p): V^T elem(i,r)
                // = vs[r*p+i] -> rsa = 1, csa = p
                crate::array::gemm::gemm_f64_accum(
                    p, mp, n1,
                    vs.as_ptr(), 1, p as isize,
                    a.as_ptr().add(j * lda + kend), lda as isize, 1,
                    g.as_mut_ptr(), n1 as isize, 1,
                    1.0f64,
                );
            }
            unsafe {
                crate::array::gemm::gemm_f64_accum(
                    mp, p, n1,
                    z.as_ptr(), p as isize, 1,
                    g.as_ptr(), n1 as isize, 1,
                    a.as_mut_ptr().add(j * lda + kend), lda as isize, 1,
                    -1.0f64,
                );
            }
        }
        panels.push((j, p, t));
        j = kend;
    }
    // ---- Q formation: Q = (H0..H_{k-1}) [I;0], panels in reverse order
    let mut q = vec![0.0f64; m * qc];
    for i in 0..qc {
        q[i * qc + i] = 1.0;
    }
    for &(jp, p, ref t) in panels.iter().rev() {
        let mp = m - jp;
        vs.clear();
        vs.resize(mp * p, 0.0);
        for r in 0..mp {
            for cc in 0..p {
                vs[r * p + cc] = if cc <= r {
                    a[(jp + r) * lda + (jp + cc)]
                } else {
                    0.0
                };
            }
        }
        // zq = V * T (Q applies the forward block I - V T V^T)
        let mut zq = vec![0.0f64; mp * p];
        unsafe {
            crate::array::gemm::gemm_f64_accum(
                mp, p, p,
                vs.as_ptr(), p as isize, 1,
                t.as_ptr(), p as isize, 1,
                zq.as_mut_ptr(), p as isize, 1,
                1.0f64,
            );
        }
        let mut w = vec![0.0f64; p * qc];
        unsafe {
            crate::array::gemm::gemm_f64_accum(
                p, mp, qc,
                vs.as_ptr(), 1, p as isize,
                q.as_ptr().add(jp * qc), qc as isize, 1,
                w.as_mut_ptr(), qc as isize, 1,
                1.0f64,
            );
        }
        unsafe {
            crate::array::gemm::gemm_f64_accum(
                mp, p, qc,
                zq.as_ptr(), p as isize, 1,
                w.as_ptr(), qc as isize, 1,
                q.as_mut_ptr().add(jp * qc), qc as isize, 1,
                -1.0f64,
            );
        }
    }
    // ---- R: upper triangle of a, diagonal from saved betas
    let mut r = vec![0.0f64; rr * n];
    for i in 0..rr {
        for jj in i..n {
            r[i * n + jj] = a[i * lda + jj];
        }
    }
    for jj in 0..k.min(rr) {
        r[jj * n + jj] = betas[jj];
    }
    // ---- sign convention: positive R diagonal (same as the faer path)
    for j in 0..k {
        if betas[j] < 0.0 {
            for i in 0..m {
                q[i * qc + j] = -q[i * qc + j];
            }
            for c2 in 0..n {
                r[j * n + c2] = -r[j * n + c2];
            }
        }
    }
    (q, r)
}