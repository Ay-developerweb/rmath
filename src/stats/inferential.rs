use pyo3::prelude::*;
use rayon::prelude::*;
use statrs::function::beta::beta_reg;
use crate::vector::Vector;
use crate::array::core::Array;

/// Two-sided p-value of a t statistic: I_{df/(df+t^2)}(df/2, 1/2).
/// Computed as a tail directly, so very small p-values keep their precision.
fn t_two_sided_p(t: f64, df: f64) -> f64 {
    // `beta_reg` panics outside its domain, which would abort the interpreter.
    if t.is_nan() || !df.is_finite() || df <= 0.0 {
        return f64::NAN;
    }
    beta_reg(df / 2.0, 0.5, (df / (df + t * t)).clamp(0.0, 1.0))
}

/// Upper tail P(F > f) of the F-distribution with (d1, d2) degrees of freedom.
fn f_upper_tail(f: f64, d1: f64, d2: f64) -> f64 {
    if f.is_nan() || d1 <= 0.0 || d2 <= 0.0 {
        return f64::NAN;
    }
    beta_reg(d2 / 2.0, d1 / 2.0, (d2 / (d2 + d1 * f)).clamp(0.0, 1.0))
}

/// Calculate the Pearson correlation coefficient between two variables.
///
/// Returns a value between -1 and 1. Values close to 1 indicate a strong
/// positive linear relationship; values close to -1 indicate a strong
/// negative linear relationship.
///
/// Examples:
///     >>> from rmath.stats import correlation
///     >>> correlation([1, 2, 3], [2, 4, 6])
///     1.0
#[pyfunction]
pub fn correlation(x: Bound<'_, PyAny>, y: Bound<'_, PyAny>) -> PyResult<f64> {
    let vx = super::extract_to_vector(&x)?;
    let vy = super::extract_to_vector(&y)?;
    correlation_internal(&vx, &vy)
}

fn correlation_internal(vx: &Vector, vy: &Vector) -> PyResult<f64> {
    vx.with_slice(|sx| vy.with_slice(|sy| {
        let n = sx.len();
        if n != sy.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "correlation requires inputs of the same length",
            ));
        }
        if n < 2 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "correlation requires at least two elements",
            ));
        }
        let mx = sx.par_iter().sum::<f64>() / n as f64;
        let my = sy.par_iter().sum::<f64>() / n as f64;
        let (num, den_x, den_y) = sx.par_iter().zip(sy.par_iter())
            .map(|(&xi, &yi)| {
                let dx = xi - mx;
                let dy = yi - my;
                (dx * dy, dx * dx, dy * dy)
            })
            .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
        let den = (den_x * den_y).sqrt();
        // Undefined when either input is constant; 0.0 would read as "unrelated".
        if den == 0.0 { Ok(f64::NAN) } else { Ok(num / den) }
    }))
}

/// Calculate the Pearson correlation matrix for an Array (rows = variables, cols = observations).
///
/// Returns a 2D Array where element (i, j) is the correlation coefficient 
/// between variable i and variable j.
///
/// Examples:
///     >>> import rmath.array as ra
///     >>> from rmath.stats import correlation_matrix
///     >>> a = ra.Array([[1, 2, 3], [1, 2, 2]])
///     >>> correlation_matrix(a)
///     Array([[1.0000, 0.8660], [0.8660, 1.0000]])
#[pyfunction]
pub fn correlation_matrix(py: Python<'_>, arr: &Array) -> PyResult<Array> {
    if arr.ndim() != 2 {
        return Err(pyo3::exceptions::PyValueError::new_err("Array must be 2D"));
    }
    let n_vars = arr.nrows();
    let n_obs = arr.ncols();
    if n_obs < 2 {
        return Err(pyo3::exceptions::PyValueError::new_err("Need at least 2 observations per variable"));
    }

    py.allow_threads(move || {
        if n_vars == 0 {
            return Ok(Array::from_flat(Vec::new(), vec![0, 0]));
        }

        // Work on a contiguous view: the previous implementation read `data()`
        // directly and panicked on transposed/sliced input.
        let contig = arr.to_contiguous();
        if contig.is_f32() {
            Ok(correlation_matrix_f32(contig.data_f32(), n_vars, n_obs))
        } else {
            Ok(correlation_matrix_f64(contig.data(), n_vars, n_obs))
        }
    })
}

/// Correlation matrix from a row-major `n_vars x n_obs` slice.
///
/// The rows are standardized once (centered and scaled to unit L2 norm) and
/// the matrix product `Z * Z^T` is handed to the blocked gemm kernel. This
/// replaces the old per-pair centered dot products, which re-read both rows
/// O(V^2) times and never used the cache-friendly gemm path.
fn correlation_matrix_f64(data: &[f64], n_vars: usize, n_obs: usize) -> Array {
    // Per-row mean and sum of squared deviations, computed in parallel.
    let stats: Vec<(f64, f64)> = (0..n_vars)
        .into_par_iter()
        .map(|i| {
            let row = &data[i * n_obs..(i + 1) * n_obs];
            let mean = row.iter().sum::<f64>() / n_obs as f64;
            let den = row
                .iter()
                .map(|&x| {
                    let d = x - mean;
                    d * d
                })
                .sum::<f64>();
            (mean, den)
        })
        .collect();

    // Standardized copy Z. Correlations with a constant row (den == 0) are
    // undefined and set to NaN below. NaN rows keep NaN (den != 0.0).
    let mut z = vec![0.0f64; n_vars * n_obs];
    z.par_chunks_mut(n_obs).enumerate().for_each(|(i, out)| {
        let (mean, den) = stats[i];
        let row = &data[i * n_obs..(i + 1) * n_obs];
        if den != 0.0 {
            let inv = 1.0 / den.sqrt();
            for (o, &x) in out.iter_mut().zip(row) {
                *o = (x - mean) * inv;
            }
        }
    });

    // G = Z * Z^T. Z is n_vars x n_obs row-major; as the right operand it is
    // n_obs x n_vars with row stride 1 and column stride n_obs.
    let mut res = vec![0.0f64; n_vars * n_vars];
    unsafe {
        crate::array::gemm::gemm_f64(
            n_vars,
            n_obs,
            n_vars,
            z.as_ptr(),
            n_obs as isize,
            1,
            z.as_ptr(),
            1,
            n_obs as isize,
            res.as_mut_ptr(),
            n_vars as isize,
            1,
        );
    }

    // Force an exactly symmetric result and an exactly unit diagonal.
    for i in 0..n_vars {
        res[i * n_vars + i] = 1.0;
        for j in 0..i {
            res[i * n_vars + j] = res[j * n_vars + i];
        }
    }
    for (i, &(_, den)) in stats.iter().enumerate() {
        if den == 0.0 {
            for j in 0..n_vars {
                res[i * n_vars + j] = f64::NAN;
                res[j * n_vars + i] = f64::NAN;
            }
        }
    }

    Array::from_flat(res, vec![n_vars, n_vars])
}

/// f32 version of [`correlation_matrix_f64`]. Statistics are accumulated in
/// f64 for accuracy, then the standardized matrix is multiplied in f32 so the
/// result keeps the input dtype (matching `gram_matrix`/`covariance`).
fn correlation_matrix_f32(data: &[f32], n_vars: usize, n_obs: usize) -> Array {
    let stats: Vec<(f64, f64)> = (0..n_vars)
        .into_par_iter()
        .map(|i| {
            let row = &data[i * n_obs..(i + 1) * n_obs];
            let mean = row.iter().map(|&x| x as f64).sum::<f64>() / n_obs as f64;
            let den = row
                .iter()
                .map(|&x| {
                    let d = x as f64 - mean;
                    d * d
                })
                .sum::<f64>();
            (mean, den)
        })
        .collect();

    let mut z = vec![0.0f32; n_vars * n_obs];
    z.par_chunks_mut(n_obs).enumerate().for_each(|(i, out)| {
        let (mean, den) = stats[i];
        let row = &data[i * n_obs..(i + 1) * n_obs];
        if den != 0.0 {
            let inv = 1.0 / den.sqrt();
            for (o, &x) in out.iter_mut().zip(row) {
                *o = ((x as f64 - mean) * inv) as f32;
            }
        }
    });

    let mut res = vec![0.0f32; n_vars * n_vars];
    unsafe {
        crate::array::gemm::gemm_f32(
            n_vars,
            n_obs,
            n_vars,
            z.as_ptr(),
            n_obs as isize,
            1,
            z.as_ptr(),
            1,
            n_obs as isize,
            res.as_mut_ptr(),
            n_vars as isize,
            1,
        );
    }

    for i in 0..n_vars {
        res[i * n_vars + i] = 1.0;
        for j in 0..i {
            res[i * n_vars + j] = res[j * n_vars + i];
        }
    }

    for (i, &(_, den)) in stats.iter().enumerate() {
        if den == 0.0 {
            for j in 0..n_vars {
                res[i * n_vars + j] = f32::NAN;
                res[j * n_vars + i] = f32::NAN;
            }
        }
    }

    Array::from_flat_f32(res, vec![n_vars, n_vars])
}

/// Calculate the sample covariance between two variables.
///
/// Multi-threaded implementation using the Rayon thread pool.
///
/// Examples:
///     >>> from rmath.stats import covariance
///     >>> covariance([1, 2, 3], [1, 2, 3])
///     1.0
#[pyfunction]
pub fn covariance(x: Bound<'_, PyAny>, y: Bound<'_, PyAny>) -> PyResult<f64> {
    let vx = super::extract_to_vector(&x)?;
    let vy = super::extract_to_vector(&y)?;
    vx.with_slice(|sx| vy.with_slice(|sy| {
        let n = sx.len();
        if n != sy.len() || n < 2 {
            return Err(pyo3::exceptions::PyValueError::new_err("Size mismatch or n < 2"));
        }
        let mx = sx.par_iter().sum::<f64>() / n as f64;
        let my = sy.par_iter().sum::<f64>() / n as f64;
        let sum_prod = sx.par_iter().zip(sy.par_iter())
            .map(|(&xi, &yi)| (xi - mx) * (yi - my))
            .sum::<f64>();
        Ok(sum_prod / (n - 1) as f64)
    }))
}

/// Independent T-Test (Unequal Variances / Welch's T-test)
/// Returns (T-Statistic, P-Value)
/// Perform an independent Student's T-test (Welch's T-test).
///
/// Returns a tuple of (T-Statistic, P-Value). This test assumes
/// unequal variances between the two groups.
///
/// Examples:
///     >>> from rmath.stats import t_test_independent
///     >>> t, p = t_test_independent([1, 2, 3], [4, 5, 6])
#[pyfunction]
pub fn t_test_independent(a: Bound<'_, PyAny>, b: Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    let va = super::extract_to_vector(&a)?;
    let vb = super::extract_to_vector(&b)?;
    
    // One pass per sample for both mean and variance.
    let (m1, ss1, n1) = va.welford();
    let (m2, ss2, n2) = vb.welford();
    if n1 == 0 || n2 == 0 {
        return Ok((f64::NAN, f64::NAN));
    }
    let (n1, n2) = (n1 as f64, n2 as f64);
    let (v1, v2) = (ss1 / (n1 - 1.0), ss2 / (n2 - 1.0));
    
    let t_stat = (m1 - m2) / (v1/n1 + v2/n2).sqrt();
    
    // Degrees of freedom (Welch–Satterthwaite)
    let df_num = (v1/n1 + v2/n2).powi(2);
    let df_den = (v1/n1).powi(2)/(n1-1.0) + (v2/n2).powi(2)/(n2-1.0);
    let df = df_num / df_den;
    
    Ok((t_stat, t_two_sided_p(t_stat, df)))
}

/// Calculate the Spearman rank correlation coefficient.
///
/// This is a non-parametric measure of rank correlation. It measures the 
/// monotonic relationship between two variables.
///
/// Examples:
///     >>> from rmath.stats import spearman_correlation
///     >>> spearman_correlation([1, 2, 3, 4, 5], [5, 6, 7, 8, 7])
///     0.9746...
#[pyfunction]
pub fn spearman_correlation(x: Bound<'_, PyAny>, y: Bound<'_, PyAny>) -> PyResult<f64> {
    let vx = super::extract_to_vector(&x)?;
    let vy = super::extract_to_vector(&y)?;
    let n = vx.len_internal();
    if n != vy.len_internal() || n < 2 {
        return Err(pyo3::exceptions::PyValueError::new_err("Size mismatch or n < 2"));
    }
    // NaN has no rank.
    if vx.with_slice(|s| s.iter().any(|a| a.is_nan())) || vy.with_slice(|s| s.iter().any(|a| a.is_nan())) {
        return Ok(f64::NAN);
    }
    fn get_ranks(v: &Vector) -> Vector {
        let n = v.len_internal();
        let idx = v.argsort();
        let mut ranks = vec![0.0; n];
        v.with_slice(|s| {
            let mut i = 0;
            while i < n {
                let mut j = i + 1;
                while j < n && s[idx[j] as usize] == s[idx[i] as usize] { j += 1; }
                let mean_rank = (i + j - 1) as f64 / 2.0;
                for k in i..j { ranks[idx[k] as usize] = mean_rank; }
                i = j;
            }
        });
        Vector::new(ranks)
    }
    let rx = get_ranks(&vx);
    let ry = get_ranks(&vy);
    correlation_internal(&rx, &ry)
}

/// Perform a One-Way analysis of variance (ANOVA).
///
/// Returns (F-Statistic, df_between, df_within, P-Value). `rmath.stats` wraps
/// this in `AnovaResult`, which unpacks as the first three.
/// Used to determine whether there are any statistically significant 
/// differences between the means of three or more independent groups.
#[pyfunction]
pub fn anova_oneway(groups: Vec<Bound<'_, PyAny>>) -> PyResult<(f64, f64, f64, f64)> {
    let mut n_total = 0.0;
    let mut sum_total = 0.0;
    let mut group_stats = Vec::new();
    for g in groups {
        let v = super::extract_to_vector(&g)?;
        let (m, m2, n) = v.welford();
        if n == 0 { continue; }
        let nf = n as f64;
        n_total += nf;
        sum_total += m * nf;
        group_stats.push((nf, m, m2));
    }
    if group_stats.len() < 2 {
        return Err(pyo3::exceptions::PyValueError::new_err("Need at least 2 groups for ANOVA"));
    }
    let overall_mean = sum_total / n_total;
    let ss_between: f64 = group_stats.iter()
        .map(|(ni, mi, _)| ni * (mi - overall_mean).powi(2))
        .sum();
    let ss_within: f64 = group_stats.iter().map(|(_, _, ssi)| ssi).sum();
    let df_between = (group_stats.len() - 1) as f64;
    let df_within = n_total - group_stats.len() as f64;
    let ms_between = ss_between / df_between;
    let ms_within = ss_within / df_within;
    let f_stat = ms_between / ms_within;
    let p = f_upper_tail(f_stat, df_between, df_within);
    Ok((f_stat, df_between, df_within, p))
}
