use crate::array::core::{Array, ArrayStorage, PAR_THRESHOLD};
use crate::array::core::array_bool::ArrayBool;
use crate::vector::kernels::{
    map_kernel, map_kernel_f32, zip_kernel, zip_kernel_f32,
};
use crate::vector::core::VectorInt;
use crate::vector::core::bool_vector::Cmp;
use crate::vector::predicates::{select_bits_f32_scalar, select_bits_f64_scalar};
use crate::vector::{Vector, Vector32};
use pyo3::prelude::*;
use rayon::prelude::*;

/// Check if rhs is a Tensor; if so, return NotImplemented so Python tries __radd__ etc.
fn check_tensor_not_implemented<'py>(
    py: Python<'py>,
    rhs: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    use crate::array::autograd::Tensor;
    if rhs.extract::<PyRef<Tensor>>().is_ok() {
        return Ok(Some(py.import("builtins")?.getattr("NotImplemented")?.into_any()));
    }
    Ok(None)
}

/// Resolve negative axis to positive. Returns None if axis is None.
pub(crate) fn resolve_axis(axis: Option<isize>, ndim: usize) -> PyResult<Option<usize>> {
    match axis {
        None => Ok(None),
        Some(a) => {
            let resolved = if a < 0 { (a + ndim as isize) as usize } else { a as usize };
            if resolved >= ndim {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    format!("axis {} is out of bounds for array of dimension {}", a, ndim),
                ));
            }
            Ok(Some(resolved))
        }
    }
}

#[inline(always)]
fn fast_slice_sum(slice: &[f64]) -> f64 {
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let chunks = slice.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        s0 += c[0];
        s1 += c[1];
        s2 += c[2];
        s3 += c[3];
    }
    let mut s = (s0 + s1) + (s2 + s3);
    for &x in rem {
        s += x;
    }
    s
}


fn compute_sum_axis0(contig: &Array, r: usize, c: usize) -> Vec<f64> {
    if r == 0 || c == 0 {
        return vec![0.0; c];
    }
    if r == 1 {
        if contig.is_f32() {
            return contig.data_f32()[..c].iter().map(|&x| x as f64).collect();
        } else {
            return contig.data()[..c].to_vec();
        }
    }
    if contig.is_f32() {
        let d = contig.data_f32();
        if r * c >= 16384 && r >= 32 {
            let chunk_rows = (r / rayon::current_num_threads()).max(16);
            let chunk_size = chunk_rows * c;
            d.par_chunks(chunk_size)
                .fold(
                    || vec![0.0f64; c],
                    |mut acc, row_block| {
                        for row in row_block.chunks_exact(c) {
                            for (s, &x) in acc.iter_mut().zip(row) {
                                *s += x as f64;
                            }
                        }
                        acc
                    },
                )
                .reduce(
                    || vec![0.0f64; c],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(&b) {
                            *x += *y;
                        }
                        a
                    },
                )
        } else {
            let mut sums = vec![0.0f64; c];
            for row in d.chunks_exact(c) {
                for (s, &x) in sums.iter_mut().zip(row) {
                    *s += x as f64;
                }
            }
            sums
        }
    } else {
        let d = contig.flat_f64();
        if r * c >= 16384 && r >= 32 {
            let chunk_rows = (r / rayon::current_num_threads()).max(16);
            let chunk_size = chunk_rows * c;
            d.par_chunks(chunk_size)
                .fold(
                    || vec![0.0f64; c],
                    |mut acc, row_block| {
                        for row in row_block.chunks_exact(c) {
                            for (s, &x) in acc.iter_mut().zip(row) {
                                *s += x;
                            }
                        }
                        acc
                    },
                )
                .reduce(
                    || vec![0.0f64; c],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(&b) {
                            *x += *y;
                        }
                        a
                    },
                )
        } else {
            let mut sums = vec![0.0f64; c];
            for row in d.chunks_exact(c) {
                for (s, &x) in sums.iter_mut().zip(row) {
                    *s += x;
                }
            }
            sums
        }
    }
}


/// Compare f64 values using the same total IEEE-754 ordering as the existing
/// sort-based implementation, including its placement of NaNs and signed zero.
#[inline(always)]
fn compare_f64_total(a: &f64, b: &f64) -> std::cmp::Ordering {
    crate::vector::core::f64_to_sortable_u64(*a)
        .cmp(&crate::vector::core::f64_to_sortable_u64(*b))
}

/// Gather values into the single mutable selection buffer. Strided views are
/// read directly from their backing storage, avoiding an intermediate
/// contiguous Array followed by a second Vec copy.
fn selection_values_f64(array: &Array) -> Vec<f64> {
    let n = array.len();
    if n == 0 {
        return Vec::new();
    }
    if array.is_contiguous() {
        return if array.is_f32() {
            array.data_f32().iter().map(|&value| value as f64).collect()
        } else {
            array.data().to_vec()
        };
    }

    let (f64_data, f32_data): (Option<&[f64]>, Option<&[f32]>) = match &array.storage {
        ArrayStorage::Inline(values, len) => (Some(&values[..*len]), None),
        ArrayStorage::Heap(values) => (Some(values.as_slice()), None),
        ArrayStorage::InlineF32(values, len) => (None, Some(&values[..*len])),
        ArrayStorage::HeapF32(values) => (None, Some(values.as_slice())),
    };

    let mut result = Vec::with_capacity(n);
    let mut indices = vec![0usize; array.ndim()];
    let mut source_offset = array.offset as isize;
    for _ in 0..n {
        let source_index = source_offset as usize;
        let value = if let Some(values) = f64_data {
            values[source_index]
        } else {
            f32_data.expect("float32 storage is present")[source_index] as f64
        };
        result.push(value);

        for axis in (0..array.ndim()).rev() {
            indices[axis] += 1;
            source_offset += array.strides[axis];
            if indices[axis] < array.shape[axis] {
                break;
            }
            source_offset -= indices[axis] as isize * array.strides[axis];
            indices[axis] = 0;
        }
    }
    result
}


/// Return a validated 2-D view's storage offset and element strides.
///
/// Only non-empty, non-negative-stride views are eligible for direct GEMM.
/// The final addressed element is checked against the backing storage length.
/// Standard deviation from a (sample) variance: clamps tiny negative rounding error to zero but
/// lets NaN through, so a NaN in the data gives a NaN std instead of 0.
#[inline]
fn std_from_var(v: f64) -> f64 {
    if v.is_nan() { v } else { v.max(0.0).sqrt() }
}

fn matmul_2d_view_bounds(array: &Array) -> Option<(usize, isize, isize)> {
    if array.ndim() != 2 || array.strides.len() != 2 {
        return None;
    }
    let rows = array.shape[0];
    let cols = array.shape[1];
    if rows == 0 || cols == 0 {
        return None;
    }
    let rs = array.strides[0];
    let cs = array.strides[1];
    if rs < 0 || cs < 0 {
        return None;
    }
    let row_extent = (rows - 1).checked_mul(rs as usize)?;
    let col_extent = (cols - 1).checked_mul(cs as usize)?;
    let max_index = array.offset.checked_add(row_extent)?.checked_add(col_extent)?;
    let storage_len = match &array.storage {
        ArrayStorage::Inline(_, len) | ArrayStorage::InlineF32(_, len) => *len,
        ArrayStorage::Heap(values) => values.len(),
        ArrayStorage::HeapF32(values) => values.len(),
    };
    if max_index < storage_len {
        debug_assert!(max_index < storage_len, "2-D GEMM view exceeds backing storage");
        Some((array.offset, rs, cs))
    } else {
        None
    }
}

/// Columns handled per streaming task. The accumulator rows (8-16 KB each) stay in L1/L2 while
/// the loop walks the reduction axis one contiguous row at a time.
const ND_CHUNK: usize = 2048;

/// Reduce one contiguous slice (the reduced axis is the last one). `kind` codes:
/// 0 sum, 1 mean, 2 std, 3 var (sample, ddof=1), 4 max, 5 min, 6 argmax, 7 argmin.
fn nd_slice_reduce<T: Copy + Into<f64>>(s: &[T], kind: u8) -> f64 {
    let n = s.len();
    match kind {
        0 | 1 => {
            let mut total = 0.0f64;
            for &x in s {
                let x: f64 = x.into();
                total += x;
            }
            if kind == 1 { total / n as f64 } else { total }
        }
        2 | 3 => {
            let mut mean = 0.0f64;
            let mut m2 = 0.0f64;
            for (k, &x) in s.iter().enumerate() {
                let x: f64 = x.into();
                let delta = x - mean;
                mean += delta / (k + 1) as f64;
                m2 += delta * (x - mean);
            }
            let v = m2 / (n - 1) as f64;
            let variance = if v.is_nan() { v } else { v.max(0.0) };
            if kind == 2 { variance.sqrt() } else { variance }
        }
        4 | 5 => {
            let is_max = kind == 4;
            let mut best: f64 = s[0].into();
            for &x in &s[1..] {
                let x: f64 = x.into();
                if (if is_max { x > best } else { x < best }) || x.is_nan() {
                    best = x;
                }
            }
            best
        }
        _ => {
            let is_max = kind == 6;
            let mut best: f64 = s[0].into();
            if best.is_nan() {
                return 0.0;
            }
            let mut best_index = 0usize;
            for (k, &x) in s.iter().enumerate().skip(1) {
                let x: f64 = x.into();
                if x.is_nan() {
                    return k as f64;
                }
                if if is_max { x > best } else { x < best } {
                    best = x;
                    best_index = k;
                }
            }
            best_index as f64
        }
    }
}

/// Reduce columns `j0..j0 + out.len()` of outer block `o` of a (outer, axis_len, inner) array by
/// streaming over the axis: every step reads one contiguous row segment, never a strided column.
fn nd_stream_chunk<T: Copy + Into<f64>>(
    data: &[T],
    o: usize,
    axis_len: usize,
    inner: usize,
    j0: usize,
    out: &mut [f64],
    kind: u8,
) {
    let w = out.len();
    let base = o * axis_len * inner + j0;
    match kind {
        0 | 1 => {
            for v in out.iter_mut() {
                *v = 0.0;
            }
            for k in 0..axis_len {
                let r = &data[base + k * inner..base + k * inner + w];
                for (acc, &x) in out.iter_mut().zip(r) {
                    let x: f64 = x.into();
                    *acc += x;
                }
            }
            if kind == 1 {
                let d = axis_len as f64;
                for v in out.iter_mut() {
                    *v /= d;
                }
            }
        }
        2 | 3 => {
            let mut mean = vec![0.0f64; w];
            for v in out.iter_mut() {
                *v = 0.0; // m2
            }
            for k in 0..axis_len {
                let r = &data[base + k * inner..base + k * inner + w];
                let count = (k + 1) as f64;
                for j in 0..w {
                    let x: f64 = r[j].into();
                    let delta = x - mean[j];
                    mean[j] += delta / count;
                    out[j] += delta * (x - mean[j]);
                }
            }
            let d = (axis_len - 1) as f64;
            for v in out.iter_mut() {
                let q = *v / d;
                let variance = if q.is_nan() { q } else { q.max(0.0) };
                *v = if kind == 2 { variance.sqrt() } else { variance };
            }
        }
        4 | 5 => {
            let is_max = kind == 4;
            let r0 = &data[base..base + w];
            for (acc, &x) in out.iter_mut().zip(r0) {
                *acc = x.into();
            }
            for k in 1..axis_len {
                let r = &data[base + k * inner..base + k * inner + w];
                for (acc, &x) in out.iter_mut().zip(r) {
                    let x: f64 = x.into();
                    let v = *acc;
                    if (if is_max { x > v } else { x < v }) || x.is_nan() {
                        *acc = x;
                    }
                }
            }
        }
        _ => {
            let is_max = kind == 6;
            let r0 = &data[base..base + w];
            let mut best: Vec<f64> = r0.iter().map(|&x| -> f64 { x.into() }).collect();
            for v in out.iter_mut() {
                *v = 0.0;
            }
            for k in 1..axis_len {
                let r = &data[base + k * inner..base + k * inner + w];
                let kf = k as f64;
                for j in 0..w {
                    let x: f64 = r[j].into();
                    let b = best[j];
                    if !b.is_nan() && (x.is_nan() || (if is_max { x > b } else { x < b })) {
                        best[j] = x;
                        out[j] = kf;
                    }
                }
            }
        }
    }
}

/// Reduce a contiguous (outer, axis_len, inner) array over the middle axis. Output index is
/// `o * inner + j`. Parallel over outer blocks and, for wide rows, over column chunks.
fn nd_reduce_values<T: Copy + Send + Sync + Into<f64>>(
    data: &[T],
    outer: usize,
    axis_len: usize,
    inner: usize,
    kind: u8,
    parallel: bool,
) -> Vec<f64> {
    let mut out = vec![0.0f64; outer * inner];
    if out.is_empty() {
        return out;
    }
    let per_row = (axis_len * inner).max(1);
    let min_rows = (8_192 / per_row).max(1);
    if inner == 1 {
        let reduce = |o: usize, slot: &mut f64| {
            *slot = nd_slice_reduce(&data[o * axis_len..(o + 1) * axis_len], kind);
        };
        if parallel {
            out.par_iter_mut()
                .enumerate()
                .with_min_len(min_rows)
                .for_each(|(o, slot)| reduce(o, slot));
        } else {
            for (o, slot) in out.iter_mut().enumerate() {
                reduce(o, slot);
            }
        }
    } else if inner <= ND_CHUNK {
        if parallel {
            out.par_chunks_mut(inner)
                .enumerate()
                .with_min_len(min_rows)
                .for_each(|(o, row)| nd_stream_chunk(data, o, axis_len, inner, 0, row, kind));
        } else {
            for (o, row) in out.chunks_mut(inner).enumerate() {
                nd_stream_chunk(data, o, axis_len, inner, 0, row, kind);
            }
        }
    } else if parallel {
        out.par_chunks_mut(inner).enumerate().for_each(|(o, row)| {
            row.par_chunks_mut(ND_CHUNK).enumerate().for_each(|(c, chunk)| {
                nd_stream_chunk(data, o, axis_len, inner, c * ND_CHUNK, chunk, kind)
            });
        });
    } else {
        for (o, row) in out.chunks_mut(inner).enumerate() {
            for (c, chunk) in row.chunks_mut(ND_CHUNK).enumerate() {
                nd_stream_chunk(data, o, axis_len, inner, c * ND_CHUNK, chunk, kind);
            }
        }
    }
    out
}

/// Generic reduction for non-2-D arrays. Data is materialized only when the
/// input view is non-contiguous; each output element scans its axis stride.
pub(crate) fn reduce_nd_axis(array: &Array, axis: usize, keepdims: bool, kind: u8) -> PyResult<Array> {
    let axis_len = array.shape[axis];
    if matches!(kind, 2 | 3) && axis_len < 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            format!("Need at least 2 elements along axis {}", axis),
        ));
    }
    if matches!(kind, 4 | 5 | 6 | 7) && axis_len == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "argmax/argmin: cannot operate on empty reduction axis",
        ));
    }

    let outer: usize = array.shape[..axis].iter().product();
    let inner: usize = array.shape[axis + 1..].iter().product();
    let mut output_shape = array.shape.clone();
    if keepdims {
        output_shape[axis] = 1;
    } else {
        output_shape.remove(axis);
    }

    let contiguous = if array.is_contiguous() { None } else { Some(array.to_contiguous()) };
    let source = contiguous.as_ref().unwrap_or(array);
    let total = outer * axis_len * inner;
    let parallel = total >= PAR_THRESHOLD;
    let values: Vec<f64> = if source.is_f32() {
        nd_reduce_values(source.data_f32(), outer, axis_len, inner, kind, parallel)
    } else {
        nd_reduce_values(source.data(), outer, axis_len, inner, kind, parallel)
    };

    if kind >= 6 {
        Ok(Array::from_flat(values, output_shape))
    } else if source.is_f32() {
        Ok(Array::from_flat_f32(values.into_iter().map(|x| x as f32).collect(), output_shape))
    } else {
        Ok(Array::from_flat(values, output_shape))
    }
}


/// Element offsets of batch `i` into the two (contiguous) operands, honouring broadcasting.
fn batch_offsets(
    i: usize,
    res_batch: &[usize],
    res_batch_strides: &[isize],
    batch_shape1: &[usize],
    batch_shape2: &[usize],
    b_st1: &[isize],
    b_st2: &[isize],
) -> (isize, isize) {
    let mut offset1 = 0isize;
    let mut offset2 = 0isize;
    let mut rem = i;
    for d in 0..res_batch.len() {
        let stride = res_batch_strides[d] as usize;
        let coord = rem / stride;
        rem %= stride;
        if d >= res_batch.len() - batch_shape1.len() {
            let sd = d - (res_batch.len() - batch_shape1.len());
            if batch_shape1[sd] > 1 {
                offset1 += coord as isize * b_st1[sd];
            }
        }
        if d >= res_batch.len() - batch_shape2.len() {
            let sd = d - (res_batch.len() - batch_shape2.len());
            if batch_shape2[sd] > 1 {
                offset2 += coord as isize * b_st2[sd];
            }
        }
    }
    (offset1, offset2)
}

/// Products smaller than this many flops are run one thread per matrix, in parallel across the
/// batch, instead of one multi-threaded GEMM after another (which pays a barrier per product).
const BATCH_PAR_FLOPS: usize = 64_000_000;

type GemmMt<T> = unsafe fn(usize, usize, usize, *const T, isize, isize, *const T, isize, isize, *mut T, isize, isize);
type GemmSt<T> = unsafe fn(usize, usize, usize, *const T, isize, isize, *const T, isize, isize, *mut T, isize);

/// C[i] = A[off1(i)] x B[off2(i)] for every batch element. `a`/`b` are contiguous operands; the
/// output is allocated uninitialised and fully overwritten by GEMM (it never reads C).
fn batched_gemm<T: Copy + Send + Sync>(
    a: &[T],
    b: &[T],
    batch_count: usize,
    (m, k, n): (usize, usize, usize),
    (rsa, csa, rsb, csb): (isize, isize, isize, isize),
    offsets: impl Fn(usize) -> (isize, isize) + Sync,
    gemm_mt: GemmMt<T>,
    gemm_st: GemmSt<T>,
) -> Vec<T> {
    let slice = m * n;
    let total = batch_count * slice;
    let mut out: Vec<T> = Vec::with_capacity(total);
    if total == 0 {
        return out;
    }
    let flops = 2 * m * n * k;
    let threads = crate::array::gemm::default_threads();
    let inner_threads = threads.min((flops / 1_000_000).max(1));
    let batch_parallel = flops <= BATCH_PAR_FLOPS && batch_count.min(threads) >= inner_threads && batch_count >= 2;
    let (a_addr, b_addr) = (a.as_ptr() as usize, b.as_ptr() as usize);
    {
        let spare = &mut out.spare_capacity_mut()[..total];
        if batch_parallel {
            spare.par_chunks_mut(slice).enumerate().for_each(|(i, chunk)| {
                let (o1, o2) = offsets(i);
                // SAFETY: offsets stay inside the operands (they come from the operands' strides),
                // `chunk` is this batch element's own m*n output slot, and GEMM overwrites all of it.
                unsafe {
                    gemm_st(
                        m, k, n,
                        (a_addr as *const T).offset(o1), rsa, csa,
                        (b_addr as *const T).offset(o2), rsb, csb,
                        chunk.as_mut_ptr() as *mut T, n as isize,
                    );
                }
            });
        } else {
            for (i, chunk) in spare.chunks_mut(slice).enumerate() {
                let (o1, o2) = offsets(i);
                // SAFETY: as above.
                unsafe {
                    gemm_mt(
                        m, k, n,
                        a.as_ptr().offset(o1), rsa, csa,
                        b.as_ptr().offset(o2), rsb, csb,
                        chunk.as_mut_ptr() as *mut T, n as isize, 1,
                    );
                }
            }
        }
    }
    // SAFETY: GEMM wrote every one of the `total` elements above (k == 0 zero-fills C).
    unsafe { out.set_len(total) };
    out
}

/// 1-D input reduced over its only axis yields a scalar (NumPy semantics), not a 0-d Array.
fn nd_axis_result<'py>(py: Python<'py>, result: Array) -> PyResult<Bound<'py, PyAny>> {
    if result.shape.is_empty() {
        let v = result.to_vec_f64()[0];
        Ok(v.into_pyobject(py)?.into_any())
    } else {
        Ok(result.into_pyobject(py)?.into_any())
    }
}

fn empty_reduction(name: &str) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(format!("{name}: cannot operate on empty array"))
}

/// NumPy's floored division and remainder: the remainder takes the divisor's sign.
fn floored_divmod(a: f64, b: f64) -> (f64, f64) {
    let mut rem = a % b;
    if b == 0.0 {
        return (a / b, rem);
    }
    let mut div = (a - rem) / b;
    if rem == 0.0 {
        rem = 0.0f64.copysign(b);
    } else if (b < 0.0) != (rem < 0.0) {
        rem += b;
        div -= 1.0;
    }
    let quotient = if div == 0.0 {
        0.0f64.copysign(a / b)
    } else {
        let q = div.floor();
        if div - q > 0.5 { q + 1.0 } else { q }
    };
    (quotient, rem)
}

fn python_mod(a: f64, b: f64) -> f64 {
    floored_divmod(a, b).1
}

fn python_floordiv(a: f64, b: f64) -> f64 {
    floored_divmod(a, b).0
}

impl Array {
    /// Shared by `%` and `//`. A zero scalar divisor raises, like `/`; zeros
    /// inside an array follow IEEE rules.
    fn divmod_op(
        &self,
        rhs: &Bound<'_, PyAny>,
        f: fn(f64, f64) -> f64,
        reflected: bool,
        label: &str,
    ) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Some(ni) = check_tensor_not_implemented(py, rhs)? {
            return Ok(ni.into_any().into());
        }
        let other = if let Ok(other) = rhs.extract::<PyRef<Array>>() {
            other.clone()
        } else if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            Array::from_flat(v.copy_to_vec(), vec![v.len_internal()])
        } else if let Ok(v) = rhs.extract::<PyRef<Vector32>>() {
            let v = v.to_f64();
            Array::from_flat(v.copy_to_vec(), vec![v.len_internal()])
        } else if let Ok(v) = rhs.extract::<PyRef<VectorInt>>() {
            let v = v.to_f64();
            Array::from_flat(v.copy_to_vec(), vec![v.len_internal()])
        } else if let Ok(x) = rhs.extract::<f64>() {
            if !reflected && x == 0.0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err("div by zero"));
            }
            let g = move |a: f64| if reflected { f(x, a) } else { f(a, x) };
            // float32 arrays take a float32 operand, as in NumPy.
            let x32 = x as f32 as f64;
            let g32 = move |a: f32| {
                let a = a as f64;
                (if reflected { f(x32, a) } else { f(a, x32) }) as f32
            };
            let out = self.op_unary(g, g32);
            return Ok(out.into_pyobject(py)?.into_any().into());
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "unsupported operand for {label}"
            )));
        };
        let out = if reflected {
            other.broadcast_op(self, f, label)?
        } else {
            self.broadcast_op(&other, f, label)?
        };
        Ok(out.into_pyobject(py)?.into_any().into())
    }

    // Unchecked whole-array reductions, used internally.
    /// Find the minimum element in the array.
    pub fn min_no_axis(&self) -> f64 {
        let contig = self.to_contiguous();
        if contig.is_f32() {
            let d = contig.data_f32();
            if d.is_empty() {
                return f64::INFINITY;
            }
            if d.len() >= 524_288 {
                let chunk_size = d.len() / rayon::current_num_threads().max(1);
                d.par_chunks(chunk_size)
                    .map(|chunk| fast_min_f32(chunk))
                    .reduce(
                        || f64::INFINITY,
                        |a, b| if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) },
                    )
            } else {
                fast_min_f32(d)
            }
        } else {
            let d = contig.flat_f64();
            if d.is_empty() {
                return f64::INFINITY;
            }
            if d.len() >= 524_288 {
                let chunk_size = d.len() / rayon::current_num_threads().max(1);
                d.par_chunks(chunk_size)
                    .map(|chunk| fast_min_f64(chunk))
                    .reduce(
                        || f64::INFINITY,
                        |a, b| if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) },
                    )
            } else {
                fast_min_f64(&d)
            }
        }
    }

    /// Find the maximum element in the array.
    pub fn max_no_axis(&self) -> f64 {
        let contig = self.to_contiguous();
        if contig.is_f32() {
            let d = contig.data_f32();
            if d.is_empty() {
                return f64::NEG_INFINITY;
            }
            if d.len() >= 524_288 {
                let chunk_size = d.len() / rayon::current_num_threads().max(1);
                d.par_chunks(chunk_size)
                    .map(|chunk| fast_max_f32(chunk))
                    .reduce(
                        || f64::NEG_INFINITY,
                        |a, b| if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) },
                    )
            } else {
                fast_max_f32(d)
            }
        } else {
            let d = contig.flat_f64();
            if d.is_empty() {
                return f64::NEG_INFINITY;
            }
            if d.len() >= 524_288 {
                let chunk_size = d.len() / rayon::current_num_threads().max(1);
                d.par_chunks(chunk_size)
                    .map(|chunk| fast_max_f64(chunk))
                    .reduce(
                        || f64::NEG_INFINITY,
                        |a, b| if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) },
                    )
            } else {
                fast_max_f64(&d)
            }
        }
    }

    pub fn argmin_no_axis(&self) -> usize {
        if self.is_f32() {
            if !self.is_contiguous() {
                let contig = self.to_contiguous();
                let d = contig.data_f32();
                if d.is_empty() { return 0; }
                parallel_argmin_f32(d)
            } else {
                let d = self.data_f32();
                if d.is_empty() { return 0; }
                parallel_argmin_f32(d)
            }
        } else {
            self.with_slice_f64(|d| {
                if d.is_empty() { return 0; }
                parallel_argmin_f64(d)
            })
        }
    }

    pub fn argmax_no_axis(&self) -> usize {
        if self.is_f32() {
            if !self.is_contiguous() {
                let contig = self.to_contiguous();
                let d = contig.data_f32();
                if d.is_empty() { return 0; }
                parallel_argmax_f32(d)
            } else {
                let d = self.data_f32();
                if d.is_empty() { return 0; }
                parallel_argmax_f32(d)
            }
        } else {
            self.with_slice_f64(|d| {
                if d.is_empty() { return 0; }
                parallel_argmax_f64(d)
            })
        }
    }
}

#[pymethods]
impl Array {
    /// The only element as a float. Raises `ValueError` unless the array
    /// holds exactly one.
    pub fn item(&self) -> PyResult<f64> {
        if self.len() != 1 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "item() needs exactly one element, this array has {}", self.len())));
        }
        Ok(self.to_vec_f64()[0])
    }

    /// Start a lazy operation pipeline for loop fusion
    pub fn lazy(&self) -> crate::array::lazy::LazyArray {
        crate::array::lazy::LazyArray::new_from_array(self.clone())
    }

    // â”€â”€ Arithmetic operators â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    /// Element-wise addition.
    ///
    /// Supports broadcasting between Arrays, and scalar-Array addition.
    pub fn __add__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Some(ni) = check_tensor_not_implemented(py, rhs)? {
            return Ok(ni.into_any().into());
        }
        if let Ok(other) = rhs.extract::<PyRef<Array>>() {
            let this = self.clone();
            let other_arr = other.clone();
            return Ok(py.allow_threads(move || this.broadcast_op(&other_arr, |a, b| a + b, "+"))?.into_pyobject(py)?.into_any().into());
        }
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let v_owned = v.clone();
            let result = if self.ndim() == 1 && v.len_internal() == self.len() {
                let v_arr = Array::from_flat(v_owned.copy_to_vec(), vec![v_owned.len_internal()]);
                py.allow_threads(move || this.broadcast_op(&v_arr, |a, b| a + b, "+"))?
            } else {
                py.allow_threads(move || this.broadcast_vector(&v_owned, |a, b| a + b))?
            };
            return Ok(result.into_pyobject(py)?.into_any().into());
        }
        if let Ok(vi) = rhs.extract::<PyRef<VectorInt>>() {
            let this = self.clone();
            let vi_owned = vi.clone();
            let v_f64 = vi_owned.to_f64();
            let n = v_f64.len_internal();
            let v_arr = Array::from_flat(v_f64.copy_to_vec(), vec![n]);
            return Ok(py.allow_threads(move || this.broadcast_op(&v_arr, |a, b| a + b, "+"))?.into_pyobject(py)?.into_any().into());
        }
        if let Ok(v32) = rhs.extract::<PyRef<Vector32>>() {
            let this = self.clone();
            let v_f64 = v32.to_f64();
            let n = v_f64.len_internal();
            let v_arr = Array::from_flat(v_f64.copy_to_vec(), vec![n]);
            return Ok(py.allow_threads(move || this.broadcast_op(&v_arr, |a, b| a + b, "+"))?.into_pyobject(py)?.into_any().into());
        }
        if let Ok(s) = rhs.extract::<f64>() {
            let this = self.clone();
            return Ok(this.op_unary(|x| x + s, |x| x + s as f32).into_pyobject(py)?.into_any().into());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Invalid type for +"))
    }

    pub fn __radd__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        self.__add__(rhs)
    }

    pub fn add_array(&self, other: &Array) -> PyResult<Self> {
        self.broadcast_op(other, |a, b| a + b, "+")
    }

    pub fn sub_array(&self, other: &Array) -> PyResult<Self> {
        self.broadcast_op(other, |a, b| a - b, "-")
    }

    pub fn mul_array_elementwise(&self, other: &Array) -> PyResult<Self> {
        self.broadcast_op(other, |a, b| a * b, "*")
    }

    pub fn div_array_elementwise(&self, other: &Array) -> PyResult<Self> {
        self.broadcast_op(other, |a, b| a / b, "/")
    }

    /// Element-wise subtraction.
    ///
    /// Supports broadcasting between Arrays, and scalar-Array subtraction.
    pub fn __sub__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Some(ni) = check_tensor_not_implemented(py, rhs)? {
            return Ok(ni.into_any().into());
        }
        if let Ok(other) = rhs.extract::<PyRef<Array>>() {
            let this = self.clone();
            let other_arr = other.clone();
            return Ok(py.allow_threads(move || this.broadcast_op(&other_arr, |a, b| a - b, "-"))?.into_pyobject(py)?.into_any().into());
        }
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let v_owned = v.clone();
            let result = if self.ndim() == 1 && v.len_internal() == self.len() {
                let v_arr = Array::from_flat(v_owned.copy_to_vec(), vec![v_owned.len_internal()]);
                py.allow_threads(move || this.broadcast_op(&v_arr, |a, b| a - b, "-"))?
            } else {
                py.allow_threads(move || this.broadcast_vector(&v_owned, |a, b| a - b))?
            };
            return Ok(result.into_pyobject(py)?.into_any().into());
        }
        if let Ok(vi) = rhs.extract::<PyRef<VectorInt>>() {
            let this = self.clone();
            let vi_owned = vi.clone();
            let v_f64 = vi_owned.to_f64();
            let n = v_f64.len_internal();
            let v_arr = Array::from_flat(v_f64.copy_to_vec(), vec![n]);
            return Ok(py.allow_threads(move || this.broadcast_op(&v_arr, |a, b| a - b, "-"))?.into_pyobject(py)?.into_any().into());
        }
        if let Ok(v32) = rhs.extract::<PyRef<Vector32>>() {
            let this = self.clone();
            let v_f64 = v32.to_f64();
            let n = v_f64.len_internal();
            let v_arr = Array::from_flat(v_f64.copy_to_vec(), vec![n]);
            return Ok(py.allow_threads(move || this.broadcast_op(&v_arr, |a, b| a - b, "-"))?.into_pyobject(py)?.into_any().into());
        }
        if let Ok(s) = rhs.extract::<f64>() {
            let this = self.clone();
            return Ok(this.op_unary(|x| x - s, |x| x - s as f32).into_pyobject(py)?.into_any().into());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Invalid type for -"))
    }

    pub fn __rsub__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Some(ni) = check_tensor_not_implemented(py, rhs)? {
            return Ok(ni.into_any().into());
        }
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            let v_arr = Array::from_flat(v.copy_to_vec(), vec![v.len_internal()]);
            return Ok(v_arr.broadcast_op(self, |a, b| a - b, "-")?.into_pyobject(py)?.into_any().into());
        }
        if let Ok(v32) = rhs.extract::<PyRef<Vector32>>() {
            let v_arr = Array::from_flat_f32(v32.copy_to_vec(), vec![v32.len_internal()]).to_f64()?;
            return Ok(v_arr.broadcast_op(self, |a, b| a - b, "-")?.into_pyobject(py)?.into_any().into());
        }
        if let Ok(vi) = rhs.extract::<PyRef<VectorInt>>() {
            let this = self.clone();
            let v_f64 = vi.to_f64();
            let n = v_f64.len_internal();
            let v_arr = Array::from_flat(v_f64.copy_to_vec(), vec![n]);
            return Ok(py.allow_threads(move || this.broadcast_op(&v_arr, |a, b| a - b, "-"))?.into_pyobject(py)?.into_any().into());
        }
        if let Ok(s) = rhs.extract::<f64>() {
            return Ok(self.op_unary(|x| s - x, |x| s as f32 - x).into_pyobject(py)?.into_any().into());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Invalid type for rsub"))
    }

    /// Element-wise multiplication.
    ///
    /// Supports broadcasting between Arrays, and scalar-Array multiplication.
    pub fn __mul__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Some(ni) = check_tensor_not_implemented(py, rhs)? {
            return Ok(ni.into_any().into());
        }
        if let Ok(other) = rhs.extract::<PyRef<Array>>() {
            let this = self.clone();
            let other_arr = other.clone();
            return Ok(py.allow_threads(move || this.broadcast_op(&other_arr, |a, b| a * b, "*"))?.into_pyobject(py)?.into_any().into());
        }
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let v_owned = v.clone();
            let result = if self.ndim() == 1 && v.len_internal() == self.len() {
                let v_arr = Array::from_flat(v_owned.copy_to_vec(), vec![v_owned.len_internal()]);
                py.allow_threads(move || this.broadcast_op(&v_arr, |a, b| a * b, "*"))?
            } else {
                py.allow_threads(move || this.broadcast_vector(&v_owned, |a, b| a * b))?
            };
            return Ok(result.into_pyobject(py)?.into_any().into());
        }
        if let Ok(vi) = rhs.extract::<PyRef<VectorInt>>() {
            let this = self.clone();
            let vi_owned = vi.clone();
            let v_f64 = vi_owned.to_f64();
            let n = v_f64.len_internal();
            let v_arr = Array::from_flat(v_f64.copy_to_vec(), vec![n]);
            return Ok(py.allow_threads(move || this.broadcast_op(&v_arr, |a, b| a * b, "*"))?.into_pyobject(py)?.into_any().into());
        }
        if let Ok(v32) = rhs.extract::<PyRef<Vector32>>() {
            let this = self.clone();
            let v_f64 = v32.to_f64();
            let n = v_f64.len_internal();
            let v_arr = Array::from_flat(v_f64.copy_to_vec(), vec![n]);
            return Ok(py.allow_threads(move || this.broadcast_op(&v_arr, |a, b| a * b, "*"))?.into_pyobject(py)?.into_any().into());
        }
        if let Ok(s) = rhs.extract::<f64>() {
            let this = self.clone();
            return Ok(this.op_unary(|x| x * s, |x| x * s as f32).into_pyobject(py)?.into_any().into());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Invalid type for *"))
    }

    pub fn __rmul__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        self.__mul__(rhs)
    }

    /// Element-wise division.
    ///
    /// Supports broadcasting between Arrays, and scalar-Array division.
    /// Uses IEEE-754 semantics for 0-divisors.
    pub fn __truediv__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Some(ni) = check_tensor_not_implemented(py, rhs)? {
            return Ok(ni.into_any().into());
        }
        if let Ok(other) = rhs.extract::<PyRef<Array>>() {
            return Ok(self.broadcast_op(&other, |a, b| a / b, "/")?.into_pyobject(py)?.into_any().into());
        }
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            let result = if self.ndim() == 1 && v.len_internal() == self.len() {
                let v_arr = Array::from_flat(v.copy_to_vec(), vec![v.len_internal()]);
                py.allow_threads(move || self.broadcast_op(&v_arr, |a, b| a / b, "/"))?
            } else {
                self.broadcast_vector(&v, |a, b| a / b)?
            };
            return Ok(result.into_pyobject(py)?.into_any().into());
        }
        if let Ok(vi) = rhs.extract::<PyRef<VectorInt>>() {
            let v_f64 = vi.to_f64();
            let n = v_f64.len_internal();
            let v_arr = Array::from_flat(v_f64.copy_to_vec(), vec![n]);
            return Ok(py.allow_threads(move || self.broadcast_op(&v_arr, |a, b| a / b, "/"))?.into_pyobject(py)?.into_any().into());
        }
        if let Ok(v32) = rhs.extract::<PyRef<Vector32>>() {
            let v_f64 = v32.to_f64();
            let n = v_f64.len_internal();
            let v_arr = Array::from_flat(v_f64.copy_to_vec(), vec![n]);
            return Ok(py.allow_threads(move || self.broadcast_op(&v_arr, |a, b| a / b, "/"))?.into_pyobject(py)?.into_any().into());
        }
        if let Ok(s) = rhs.extract::<f64>() {
            if s == 0.0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err("div by zero"));
            }
            return Ok(self.op_unary(|x| x / s, |x| x / s as f32).into_pyobject(py)?.into_any().into());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Invalid type for /"))
    }

    pub fn __rtruediv__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Some(ni) = check_tensor_not_implemented(py, rhs)? {
            return Ok(ni.into_any().into());
        }
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            let v_arr = Array::from_flat(v.copy_to_vec(), vec![v.len_internal()]);
            return Ok(v_arr.broadcast_op(self, |a, b| a / b, "/")?.into_pyobject(py)?.into_any().into());
        }
        if let Ok(v32) = rhs.extract::<PyRef<Vector32>>() {
            let v_arr = Array::from_flat_f32(v32.copy_to_vec(), vec![v32.len_internal()]).to_f64()?;
            return Ok(v_arr.broadcast_op(self, |a, b| a / b, "/")?.into_pyobject(py)?.into_any().into());
        }
        if let Ok(vi) = rhs.extract::<PyRef<VectorInt>>() {
            let this = self.clone();
            let v_f64 = vi.to_f64();
            let n = v_f64.len_internal();
            let v_arr = Array::from_flat(v_f64.copy_to_vec(), vec![n]);
            return Ok(py.allow_threads(move || this.broadcast_op(&v_arr, |a, b| a / b, "/"))?.into_pyobject(py)?.into_any().into());
        }
        if let Ok(s) = rhs.extract::<f64>() {
            return Ok(self.op_unary(|x| s / x, |x| s as f32 / x).into_pyobject(py)?.into_any().into());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Invalid type for rtruediv"))
    }

    pub fn __mod__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.divmod_op(rhs, python_mod, false, "%")
    }

    pub fn __rmod__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.divmod_op(rhs, python_mod, true, "%")
    }

    pub fn __floordiv__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.divmod_op(rhs, python_floordiv, false, "//")
    }

    pub fn __rfloordiv__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.divmod_op(rhs, python_floordiv, true, "//")
    }

    // â”€â”€ Comparison operators â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    // Return Array of 0.0/1.0 values for use with boolean indexing and masking.

    pub fn __gt__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Some(ni) = check_tensor_not_implemented(py, rhs)? { return Ok(ni.into_any().into()); }
        Ok(self.cmp_any_bool(rhs, Cmp::Gt)?.into_pyobject(py)?.into_any().into())
    }

    pub fn __lt__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Some(ni) = check_tensor_not_implemented(py, rhs)? { return Ok(ni.into_any().into()); }
        Ok(self.cmp_any_bool(rhs, Cmp::Lt)?.into_pyobject(py)?.into_any().into())
    }

    pub fn __ge__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Some(ni) = check_tensor_not_implemented(py, rhs)? { return Ok(ni.into_any().into()); }
        Ok(self.cmp_any_bool(rhs, Cmp::Ge)?.into_pyobject(py)?.into_any().into())
    }

    pub fn __le__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Some(ni) = check_tensor_not_implemented(py, rhs)? { return Ok(ni.into_any().into()); }
        Ok(self.cmp_any_bool(rhs, Cmp::Le)?.into_pyobject(py)?.into_any().into())
    }

    pub fn __eq__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Some(ni) = check_tensor_not_implemented(py, rhs)? { return Ok(ni.into_any().into()); }
        Ok(self.cmp_any_bool(rhs, Cmp::Eq)?.into_pyobject(py)?.into_any().into())
    }

    pub fn __ne__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Some(ni) = check_tensor_not_implemented(py, rhs)? { return Ok(ni.into_any().into()); }
        Ok(self.cmp_any_bool(rhs, Cmp::Ne)?.into_pyobject(py)?.into_any().into())
    }

    // â”€â”€ Bitwise-like mask ops for boolean chaining â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    // Treat 0.0 as false, nonzero as true; return 0.0/1.0.

    pub fn __and__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Ok(other) = rhs.extract::<PyRef<Array>>() {
            return Ok(self.broadcast_op(&other, |a, b| if a != 0.0 && b != 0.0 { 1.0 } else { 0.0 }, "&")?.into_pyobject(py)?.into_any().into());
        }
        if let Ok(s) = rhs.extract::<f64>() {
            let data: Vec<f64> = self.with_slice_f64(|d| d.iter().map(|&x| if x != 0.0 && s != 0.0 { 1.0 } else { 0.0 }).collect());
            return Ok(Array::from_flat(data, self.shape.clone()).into_pyobject(py)?.into_any().into());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Invalid type for &"))
    }

    pub fn __or__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Ok(other) = rhs.extract::<PyRef<Array>>() {
            return Ok(self.broadcast_op(&other, |a, b| if a != 0.0 || b != 0.0 { 1.0 } else { 0.0 }, "|")?.into_pyobject(py)?.into_any().into());
        }
        if let Ok(s) = rhs.extract::<f64>() {
            let data: Vec<f64> = self.with_slice_f64(|d| d.iter().map(|&x| if x != 0.0 || s != 0.0 { 1.0 } else { 0.0 }).collect());
            return Ok(Array::from_flat(data, self.shape.clone()).into_pyobject(py)?.into_any().into());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Invalid type for |"))
    }

    pub fn __invert__(&self) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            let data: Vec<f64> = self.with_slice_f64(|d| d.iter().map(|&x| if x == 0.0 { 1.0 } else { 0.0 }).collect());
            Ok(Array::from_flat(data, self.shape.clone()).into_pyobject(py)?.into_any().into())
        })
    }

    /// Element-wise power.
    ///
    /// Supports scalar exponents and Array-Array element-wise power.
    pub fn __pow__<'py>(
        &self,
        rhs: &Bound<'py, PyAny>,
        _modulo: &Bound<'py, PyAny>,
    ) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Some(ni) = check_tensor_not_implemented(py, rhs)? {
            return Ok(ni.into_any().into());
        }
        if let Ok(other) = rhs.extract::<PyRef<Array>>() {
            return Ok(self.broadcast_op(&other, |a, b| a.powf(b), "**")?.into_pyobject(py)?.into_any().into());
        }
        if let Ok(s) = rhs.extract::<f64>() {
            let result = if s == 2.0 {
                self.op_unary(|x| x * x, |x| x * x)
            } else if s == 3.0 {
                self.op_unary(|x| x * x * x, |x| x * x * x)
            } else if s == 0.5 {
                self.op_unary(|x| x.sqrt(), |x| x.sqrt())
            } else if s == -1.0 {
                self.op_unary(|x| x.recip(), |x| x.recip())
            } else if s == 1.0 {
                self.clone()
            } else if s == 0.0 {
                Self::from_flat(vec![1.0; self.len()], self.shape.clone())
            } else if s == s.trunc() && s.abs() <= 32.0 {
                let si = s as i32;
                self.map_elements(move |x| x.powi(si))
            } else {
                self.map_elements(|x| x.powf(s))
            };
            return Ok(result.into_pyobject(py)?.into_any().into());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Invalid type for **"))
    }

    pub fn pow<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<Self> {
        let py = rhs.py();
        let result = self.__pow__(rhs, &py.None().into_bound(py))?;
        result.extract::<PyRef<Array>>(py).map(|r| r.clone()).map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err("pow result is not an Array")
        })
    }

    pub fn __neg__<'py>(&self, py: Python<'py>) -> Self {
        let this = self.clone();
        py.allow_threads(move || this.op_unary(|x| -x, |x| -x))
    }
    pub fn __pos__(&self) -> Self {
        self.clone()
    }
    pub fn __abs__<'py>(&self, py: Python<'py>) -> Self {
        let this = self.clone();
        py.allow_threads(move || this.op_unary(|x| x.abs(), |x| x.abs()))
    }

    pub fn add<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<Self> {
        let result = self.__add__(rhs)?;
        result.extract::<PyRef<Array>>(rhs.py()).map(|r| r.clone()).map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err("add result is not an Array")
        })
    }
    pub fn sub<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<Self> {
        let result = self.__sub__(rhs)?;
        result.extract::<PyRef<Array>>(rhs.py()).map(|r| r.clone()).map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err("sub result is not an Array")
        })
    }
    pub fn mul<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<Self> {
        let result = self.__mul__(rhs)?;
        result.extract::<PyRef<Array>>(rhs.py()).map(|r| r.clone()).map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err("mul result is not an Array")
        })
    }
    pub fn div<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<Self> {
        let result = self.__truediv__(rhs)?;
        result.extract::<PyRef<Array>>(rhs.py()).map(|r| r.clone()).map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err("div result is not an Array")
        })
    }

    // In-place operators

    pub fn __iadd__<'py>(slf: &Bound<'py, Self>, rhs: &Bound<'py, PyAny>) -> PyResult<()> {
        Self::inplace_dispatch(slf, rhs, |a, b| a + b, "+")
    }
    pub fn __isub__<'py>(slf: &Bound<'py, Self>, rhs: &Bound<'py, PyAny>) -> PyResult<()> {
        Self::inplace_dispatch(slf, rhs, |a, b| a - b, "-")
    }
    pub fn __imul__<'py>(slf: &Bound<'py, Self>, rhs: &Bound<'py, PyAny>) -> PyResult<()> {
        Self::inplace_dispatch(slf, rhs, |a, b| a * b, "*")
    }
    pub fn __itruediv__<'py>(slf: &Bound<'py, Self>, rhs: &Bound<'py, PyAny>) -> PyResult<()> {
        if let Ok(s) = rhs.extract::<f64>() {
            if s == 0.0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
                    "div by zero",
                ));
            }
        }
        Self::inplace_dispatch(slf, rhs, |a, b| a / b, "/")
    }

    // â”€â”€ Matrix multiply â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    pub fn __matmul__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.matmul(rhs)
    }

    /// Matrix multiplication (dot product).
    ///
    /// Supports 2D matrix multiplication and vector-matrix multiplication.
    /// Operates outside the Python GIL using the `faer` backend.
    ///
    /// Examples:
    ///     >>> import rmath.array as ra
    ///     >>> a = ra.Array([[1, 2], [3, 4]])
    ///     >>> b = ra.Array([[2, 0], [1, 2]])
    ///     >>> a.matmul(b)
    ///     Array([[4.0, 4.0], [10.0, 8.0]])
    pub fn matmul<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = rhs.py();
        if let Ok(other) = rhs.extract::<PyRef<Array>>() {
            let this = self.clone();
            let other_arr = other.clone();
            let res = py.allow_threads(move || this.matmul_array(&other_arr))?;
            return Ok(res.into_pyobject(py)?.into_any().into());
        }
        if let Ok(tensor) = rhs.extract::<PyRef<crate::array::autograd::Tensor>>() {
            let other_arr = tensor.data();
            let this = self.clone();
            let res = py.allow_threads(move || this.matmul_array(&other_arr))?;
            return Ok(res.into_pyobject(py)?.into_any().into());
        }
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            if self.ncols() != v.len_internal() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "matmul dim mismatch",
                ));
            }
            let this = self.clone();
            let v_owned = v.clone();
            let res = py.allow_threads(move || this.matmul_vec(&v_owned));
            return Ok(Vector::new(res).into_pyobject(py)?.into_any().into());
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "Expected Array or Vector",
        ))
    }

    pub fn matmul_trans(&self, v: &Vector) -> PyResult<Vector> {
        if self.nrows() != v.len_internal() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Dim mismatch for Transpose Matmul",
            ));
        }
        let (r, c) = (self.nrows(), self.ncols());
        let contig = self.to_contiguous();
        let d = contig.flat_f64();
        let result: Vec<f64> = v.with_slice(|s| {
            (0..c)
                .into_par_iter()
                .map(|j| (0..r).map(|i| d[i * c + j] * s[i]).sum())
                .collect()
        });
        Ok(Vector::new(result))
    }

    // â”€â”€ Elementwise math â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    pub fn abs(&self) -> Self {
        self.op_unary(|x| x.abs(), |x| x.abs())
    }
    pub fn sqrt(&self) -> Self {
        self.map_elements(|x| x.sqrt())
    }
    pub fn cbrt(&self) -> Self {
        self.map_elements(|x| x.cbrt())
    }
    /// Element-wise exponential.
    ///
    /// Example:
    ///     >>> a = ra.Array([0.0, 1.0])
    ///     >>> a.exp()
    ///     Array([1.0000, 2.7183])
    pub fn exp(&self) -> Self {
        if !self.is_f32() && self.is_contiguous() {
            let n = self.len();
            let mut out = Vec::with_capacity(n);
            unsafe { out.set_len(n); }
            let src = self.data();
            crate::vector::simd_trig::exp_batch(src, &mut out);
            Self::from_flat(out, self.shape.clone())
        } else {
            self.map_elements(crate::vector::kernels::fast_exp)
        }
    }
    pub fn exp2(&self) -> Self {
        self.map_elements(|x| x.exp2())
    }
    pub fn expm1(&self) -> Self {
        self.map_elements(|x| x.exp_m1())
    }

    /// Element-wise natural logarithm.
    pub fn log(&self) -> Self {
        if !self.is_f32() && self.is_contiguous() {
            let n = self.len();
            let mut out = Vec::with_capacity(n);
            unsafe { out.set_len(n); }
            let src = self.data();
            crate::vector::simd_trig::log_batch(&src, &mut out);
            Self::from_flat(out, self.shape.clone())
        } else {
            self.map_elements(|x| x.ln())
        }
    }
    pub fn log2(&self) -> Self {
        self.map_elements(|x| x.log2())
    }
    pub fn log10(&self) -> Self {
        self.map_elements(|x| x.log10())
    }
    pub fn log1p(&self) -> Self {
        self.map_elements(|x| x.ln_1p())
    }
    /// Element-wise Sine.
    ///
    /// Example:
    ///     >>> a = ra.Array([0.0, 3.14159 / 2])
    ///     >>> a.sin()
    ///     Array([0.0000, 1.0000])
    pub fn sin(&self) -> Self {
        if !self.is_f32() && self.is_contiguous() {
            let n = self.len();
            let mut out = Vec::with_capacity(n);
            unsafe { out.set_len(n); }
            let src = self.data();
            crate::vector::simd_trig::sin_batch(src, &mut out);
            Self::from_flat(out, self.shape.clone())
        } else {
            self.map_elements(crate::vector::kernels::fast_sin)
        }
    }
    pub fn cos(&self) -> Self {
        if !self.is_f32() && self.is_contiguous() {
            let n = self.len();
            let mut out = Vec::with_capacity(n);
            unsafe { out.set_len(n); }
            let src = self.data();
            crate::vector::simd_trig::cos_batch(src, &mut out);
            Self::from_flat(out, self.shape.clone())
        } else {
            self.map_elements(crate::vector::kernels::fast_cos)
        }
    }
    pub fn tan(&self) -> Self {
        self.map_elements(|x| x.tan())
    }
    pub fn asin(&self) -> Self {
        self.map_elements(|x| x.asin())
    }
    pub fn acos(&self) -> Self {
        self.map_elements(|x| x.acos())
    }
    pub fn atan(&self) -> Self {
        self.map_elements(|x| x.atan())
    }
    pub fn sinh(&self) -> Self {
        self.map_elements(|x| x.sinh())
    }
    pub fn cosh(&self) -> Self {
        self.map_elements(|x| x.cosh())
    }
    pub fn tanh(&self) -> Self {
        if !self.is_f32() && self.is_contiguous() {
            let n = self.len();
            let mut out = Vec::with_capacity(n);
            unsafe { out.set_len(n); }
            let src = self.data();
            crate::vector::simd_trig::tanh_batch(src, &mut out);
            Self::from_flat(out, self.shape.clone())
        } else {
            self.map_elements(crate::vector::kernels::fast_tanh)
        }
    }
    pub fn ceil(&self) -> Self {
        self.op_unary(f64::ceil, f32::ceil)
    }
    pub fn floor(&self) -> Self {
        self.op_unary(f64::floor, f32::floor)
    }
    pub fn round(&self) -> Self {
        self.op_unary(f64::round, f32::round)
    }
    pub fn trunc(&self) -> Self {
        self.op_unary(f64::trunc, f32::trunc)
    }
    pub fn fract(&self) -> Self {
        self.map_elements(|x| x.fract())
    }
    pub fn signum(&self) -> Self {
        self.map_elements(|x| x.signum())
    }
    pub fn recip(&self) -> Self {
        self.op_unary(|x| x.recip(), |x| x.recip())
    }

    pub fn pow_scalar(&self, p: f64) -> Self {
        self.map_elements(|x| x.powf(p))
    }
    pub fn clamp(&self, lo: f64, hi: f64) -> Self {
        self.map_elements(|x| crate::clip_value(x, lo, hi))
    }
    pub fn hypot_scalar(&self, other: f64) -> Self {
        self.map_elements(|x| x.hypot(other))
    }
    pub fn atan2_scalar(&self, other: f64) -> Self {
        self.map_elements(|x| x.atan2(other))
    }
    pub fn lerp_scalar(&self, other: f64, t: f64) -> Self {
        self.map_elements(|x| x + t * (other - x))
    }
    pub fn fma(&self, mul: f64, add: f64) -> Self {
        self.map_elements(|x| x.mul_add(mul, add))
    }

    // â”€â”€ Reductions â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    /// Calculate the sum of all elements in the array.
    ///
    /// Uses blocked pairwise summation (an 8-way tree over contiguous
    /// 128-element blocks), so rounding error grows like O(log n) additions
    /// instead of O(n). f32 inputs accumulate in f64.
    pub fn sum_all(&self) -> f64 {
        let contig = self.to_contiguous();
        if contig.is_f32() {
            let s = contig.data_f32();
            if s.is_empty() {
                return 0.0;
            }
            if s.len() >= 524_288 {
                let chunk_size = s.len() / rayon::current_num_threads().max(1);
                let chunk_sums: Vec<f64> = s.par_chunks(chunk_size)
                    .map(fast_sum_f32)
                    .collect();
                fast_sum_f64(&chunk_sums)
            } else {
                fast_sum_f32(s)
            }
        } else {
            let s = contig.data();
            if s.is_empty() {
                return 0.0;
            }
            if s.len() >= 524_288 {
                let chunk_size = s.len() / rayon::current_num_threads().max(1);
                let chunk_sums: Vec<f64> = s.par_chunks(chunk_size)
                    .map(fast_sum_f64)
                    .collect();
                fast_sum_f64(&chunk_sums)
            } else {
                fast_sum_f64(s)
            }
        }
    }

    pub fn prod(&self) -> f64 {
        let contig = self.to_contiguous();
        if contig.is_f32() {
            let d = contig.data_f32();
            if d.is_empty() {
                return 1.0;
            }
            fast_prod_f32(d)
        } else {
            let d = contig.flat_f64();
            if d.is_empty() {
                return 1.0;
            }
            fast_prod_f64(&d)
        }
    }

    /// Calculate the arithmetic mean of all elements in the array.
    pub fn mean_no_axis(&self) -> f64 {
        let n = self.len();
        if n == 0 {
            return f64::NAN;
        }
        self.sum_all() / n as f64
    }

    /// Calculate the sample variance of all elements in the array.
    ///
    /// Two-pass: pairwise-summation mean, then a pairwise sum of squared
    /// deviations (ddof=1).
    pub fn var_no_axis(&self) -> f64 {
        self.var_two_pass(1)
    }

    /// Calculate the sample standard deviation of all elements in the array.
    pub fn std_no_axis(&self) -> f64 {
        let first = self.var_no_axis().sqrt();
        if crate::in_safe_range(first) {
            return first;
        }
        self.with_slice_f64(|d| crate::rescale_if_extreme(first, d, crate::sample_std_of))
    }

    /// Two-pass variance with pairwise (tree) summation in both passes.
    ///
    /// Pass 1 computes the mean through `sum_all()` (pairwise, parallel,
    /// deterministic). Pass 2 sums `(x - mean)^2` with the same pairwise
    /// scheme, so the error grows like O(log8(n)) additions instead of the
    /// O(n) dependency chain of a naive scalar sum. Pass 2 runs in
    /// parallel above 524_288 elements (matching `sum_all`), collecting
    /// chunk sums in input order so the result is deterministic. No
    /// temporary buffer is allocated: each chunk's deviations are folded
    /// into one accumulator as they are read.
    fn var_two_pass(&self, ddof: usize) -> f64 {
        let n = self.len();
        let div = n as i64 - ddof as i64;
        if n == 0 || div <= 0 {
            return f64::NAN;
        }
        let mean = self.sum_all() / n as f64;
        let contig = self.to_contiguous();
        let ss = if contig.is_f32() {
            let d = contig.data_f32();
            if d.len() >= 524_288 {
                let chunk_size = d.len() / rayon::current_num_threads().max(1);
                let parts: Vec<f64> = d
                    .par_chunks(chunk_size)
                    .map(|c| fast_sq_dev_f32(c, mean))
                    .collect();
                fast_sum_f64(&parts)
            } else {
                fast_sq_dev_f32(d, mean)
            }
        } else {
            let d = contig.flat_f64();
            if d.len() >= 524_288 {
                let chunk_size = d.len() / rayon::current_num_threads().max(1);
                let parts: Vec<f64> = d
                    .par_chunks(chunk_size)
                    .map(|c| fast_sq_dev_f64(c, mean))
                    .collect();
                fast_sum_f64(&parts)
            } else {
                fast_sq_dev_f64(&d, mean)
            }
        };
        ss / div as f64
    }

    /// `min` over all elements.
    #[pyo3(name = "min_no_axis")]
    fn py_min_no_axis(&self) -> PyResult<f64> {
        if self.len() == 0 {
            return Err(empty_reduction("min"));
        }
        Ok(self.min_no_axis())
    }

    /// `max` over all elements.
    #[pyo3(name = "max_no_axis")]
    fn py_max_no_axis(&self) -> PyResult<f64> {
        if self.len() == 0 {
            return Err(empty_reduction("max"));
        }
        Ok(self.max_no_axis())
    }

    /// `argmin` over all elements.
    #[pyo3(name = "argmin_no_axis")]
    fn py_argmin_no_axis(&self) -> PyResult<usize> {
        if self.len() == 0 {
            return Err(empty_reduction("argmin"));
        }
        Ok(self.argmin_no_axis())
    }

    /// `argmax` over all elements.
    #[pyo3(name = "argmax_no_axis")]
    fn py_argmax_no_axis(&self) -> PyResult<usize> {
        if self.len() == 0 {
            return Err(empty_reduction("argmax"));
        }
        Ok(self.argmax_no_axis())
    }

    /// The `*_axis0` / `*_axis1` methods read the array as rows x columns.
    fn require_at_most_2d(&self, method: &str, instead: &str) -> PyResult<()> {
        if self.ndim() > 2 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{} supports at most 2 dimensions, got {}; use {} instead",
                method,
                self.ndim(),
                instead
            )));
        }
        Ok(())
    }

    /// Sum of each column (axis=0 reduction). Returns a Vector of
    /// length ncols. Used by `sum` and by Tensor dim reductions.
    pub fn sum_axis0(&self) -> PyResult<Vector> {
        self.require_at_most_2d("sum_axis0", "sum(axis=0)")?;
        let (r, c) = (self.nrows(), self.ncols());
        let contig = self.to_contiguous();
        Ok(Vector::new(compute_sum_axis0(&contig, r, c)))
    }

    /// Sum of each row (axis=1 reduction). Returns a Vector of length
    /// nrows. Used by `sum` and by Tensor dim reductions.
    pub fn sum_axis1(&self) -> PyResult<Vector> {
        self.require_at_most_2d("sum_axis1", "sum(axis=1)")?;
        let (r, c) = (self.nrows(), self.ncols());
        let sums: Vec<f64> = self.with_slice_f64(|d| {
            // Gate matches compute_sum_axis0: below 16k elements (or
            // too few rows to split) serial beats rayon dispatch --
            // at 100x100 the dispatch cost ~2.4us isolated, ~14us
            // under driver thread contention.
            if r * c >= 16384 && r >= 32 {
                d.par_chunks(c)
                    .with_min_len(32)
                    .map(|row| fast_slice_sum(row))
                    .collect()
            } else {
                d.chunks_exact(c)
                    .map(|row| fast_slice_sum(row))
                    .collect()
            }
        });
        Ok(Vector::new(sums))
    }

    /// Compute the sum of array elements over a given axis.
    ///
    /// If `axis` is None, sums all elements using blocked pairwise summation
    /// (f32 inputs accumulate in f64).
    /// If `axis` is 0, computes the sum of each column (returns a Vector).
    /// If `axis` is 1, computes the sum of each row (returns a Vector).
    ///
    /// Args:
    ///     axis: None (sum all), 0 (along columns, collapsing rows),
    ///           or 1 (along rows, collapsing columns).
    ///
    /// Examples:
    ///     >>> import rmath.array as ra
    ///     >>> a = ra.Array([[1, 2], [3, 4]])
    ///     >>> a.sum(axis=0)
    ///     Vector([4.0, 6.0])
    #[pyo3(signature = (axis=None, keepdims=false))]
    pub fn sum<'py>(&self, py: Python<'py>, axis: Option<isize>, keepdims: bool) -> PyResult<Bound<'py, PyAny>> {
        let resolved = resolve_axis(axis, self.ndim())?;
        if let Some(axis_index) = resolved {
            if self.ndim() != 2 {
                let result = reduce_nd_axis(self, axis_index, keepdims, 0)?;
                return nd_axis_result(py, result);
            }
        }
        match resolved {
            None => {
                let v = self.sum_all();
                if keepdims {
                    Ok(Array::from_flat(vec![v], vec![1, 1]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            Some(0) => {
                let v = self.sum_axis0()?;
                if keepdims {
                    Ok(Array::from_flat(v.copy_to_vec(), vec![1, self.ncols()]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            Some(1) => {
                let v = self.sum_axis1()?;
                if keepdims {
                    Ok(Array::from_flat(v.copy_to_vec(), vec![self.nrows(), 1]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            _ => Err(pyo3::exceptions::PyValueError::new_err(
                "axis must be 0 or 1",
            )),
        }
    }

    pub fn mean_axis0(&self) -> PyResult<Vector> {
        self.require_at_most_2d("mean_axis0", "mean(axis=0)")?;
        let (r, c) = (self.nrows(), self.ncols());
        if r == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err("Empty array"));
        }
        let inv = 1.0 / r as f64;
        let contig = self.to_contiguous();
        let mut sums = compute_sum_axis0(&contig, r, c);
        for s in sums.iter_mut() {
            *s *= inv;
        }
        Ok(Vector::new(sums))
    }

    pub fn mean_axis1(&self) -> PyResult<Vector> {
        self.require_at_most_2d("mean_axis1", "mean(axis=1)")?;
        let (r, c) = (self.nrows(), self.ncols());
        if c == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err("Empty array"));
        }
        let inv_c = 1.0 / c as f64;
        let sums: Vec<f64> = self.with_slice_f64(|d| {
            // Gate matches compute_sum_axis0 (see sum_axis1).
            if r * c >= 16384 && r >= 32 {
                d.par_chunks(c)
                    .with_min_len(32)
                    .map(|row| fast_slice_sum(row) * inv_c)
                    .collect()
            } else {
                d.chunks_exact(c)
                    .map(|row| fast_slice_sum(row) * inv_c)
                    .collect()
            }
        });
        Ok(Vector::new(sums))
    }

    pub fn std_axis0(&self) -> PyResult<Vector> {
        self.require_at_most_2d("std_axis0", "std(axis=0)")?;
        let (r, c) = (self.nrows(), self.ncols());
        if r < 2 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Need at least 2 rows",
            ));
        }
        let contig = self.to_contiguous();
        // Row-major Welford: scan rows sequentially, updating per-column accumulators.
        // Parallelized over 32-column chunks so each thread accesses contiguous memory.
        // Eliminates the old column-major stride (200*8=1600 byte jumps = cache thrash)
        // and removes the redundant mean_axis0() pre-pass.
        const CHUNK: usize = 32;
        let n_chunks = (c + CHUNK - 1) / CHUNK;
        let stds: Vec<f64> = if contig.is_f32() {
            let d = contig.data_f32();
            let chunks: Vec<Vec<f64>> = (0..n_chunks)
                .into_par_iter()
                .map(|ch| {
                    let col_start = ch * CHUNK;
                    let col_end = (col_start + CHUNK).min(c);
                    let len = col_end - col_start;
                    let mut means = vec![0.0f64; len];
                    let mut m2s = vec![0.0f64; len];
                    for i in 0..r {
                        let row = &d[i * c + col_start..i * c + col_end];
                        let count = (i + 1) as f64;
                        for k in 0..len {
                            let x = row[k] as f64;
                            let delta = x - means[k];
                            means[k] += delta / count;
                            m2s[k] += delta * (x - means[k]);
                        }
                    }
                    m2s.iter().map(|&m2| std_from_var(m2 / (r - 1) as f64)).collect()
                })
                .collect();
            let mut out = Vec::with_capacity(c);
            for ch in chunks { out.extend(ch); }
            out
        } else {
            let d = contig.flat_f64();
            let chunks: Vec<Vec<f64>> = (0..n_chunks)
                .into_par_iter()
                .map(|ch| {
                    let col_start = ch * CHUNK;
                    let col_end = (col_start + CHUNK).min(c);
                    let len = col_end - col_start;
                    let mut means = vec![0.0f64; len];
                    let mut m2s = vec![0.0f64; len];
                    for i in 0..r {
                        let row = &d[i * c + col_start..i * c + col_end];
                        let count = (i + 1) as f64;
                        for k in 0..len {
                            let x = row[k];
                            let delta = x - means[k];
                            means[k] += delta / count;
                            m2s[k] += delta * (x - means[k]);
                        }
                    }
                    m2s.iter().map(|&m2| std_from_var(m2 / (r - 1) as f64)).collect()
                })
                .collect();
            let mut out = Vec::with_capacity(c);
            for ch in chunks { out.extend(ch); }
            out
        };
        Ok(Vector::new(stds))
    }

    pub fn var_axis0(&self) -> PyResult<Vector> {
        self.require_at_most_2d("var_axis0", "var(axis=0)")?;
        let (r, c) = (self.nrows(), self.ncols());
        if r < 2 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Need at least 2 rows",
            ));
        }
        let contig = self.to_contiguous();
        // Same row-major column-chunked Welford as std_axis0 â€” fixes cache-stride issue.
        const CHUNK: usize = 32;
        let n_chunks = (c + CHUNK - 1) / CHUNK;
        let vars: Vec<f64> = if contig.is_f32() {
            let d = contig.data_f32();
            let chunks: Vec<Vec<f64>> = (0..n_chunks)
                .into_par_iter()
                .map(|ch| {
                    let col_start = ch * CHUNK;
                    let col_end = (col_start + CHUNK).min(c);
                    let len = col_end - col_start;
                    let mut means = vec![0.0f64; len];
                    let mut m2s = vec![0.0f64; len];
                    for i in 0..r {
                        let row = &d[i * c + col_start..i * c + col_end];
                        let count = (i + 1) as f64;
                        for k in 0..len {
                            let x = row[k] as f64;
                            let delta = x - means[k];
                            means[k] += delta / count;
                            m2s[k] += delta * (x - means[k]);
                        }
                    }
                    m2s.iter().map(|&m2| m2 / (r - 1) as f64).collect()
                })
                .collect();
            let mut out = Vec::with_capacity(c);
            for ch in chunks { out.extend(ch); }
            out
        } else {
            let d = contig.flat_f64();
            let chunks: Vec<Vec<f64>> = (0..n_chunks)
                .into_par_iter()
                .map(|ch| {
                    let col_start = ch * CHUNK;
                    let col_end = (col_start + CHUNK).min(c);
                    let len = col_end - col_start;
                    let mut means = vec![0.0f64; len];
                    let mut m2s = vec![0.0f64; len];
                    for i in 0..r {
                        let row = &d[i * c + col_start..i * c + col_end];
                        let count = (i + 1) as f64;
                        for k in 0..len {
                            let x = row[k];
                            let delta = x - means[k];
                            means[k] += delta / count;
                            m2s[k] += delta * (x - means[k]);
                        }
                    }
                    m2s.iter().map(|&m2| m2 / (r - 1) as f64).collect()
                })
                .collect();
            let mut out = Vec::with_capacity(c);
            for ch in chunks { out.extend(ch); }
            out
        };
        Ok(Vector::new(vars))
    }

    // â”€â”€ axis1 variants for variance / std_dev â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    pub fn std_axis1(&self) -> PyResult<Vector> {
        self.require_at_most_2d("std_axis1", "std(axis=1)")?;
        let (_r, c) = (self.nrows(), self.ncols());
        if c < 2 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Need at least 2 columns",
            ));
        }
        let contig = self.to_contiguous();
        let stds: Vec<f64> = if contig.is_f32() {
            let d = contig.data_f32();
            d.par_chunks(c)
                .with_min_len(32)
                .map(|row| {
                    let mut mean = 0.0f64;
                    let mut m2 = 0.0f64;
                    for (i, &x) in row.iter().enumerate() {
                        let xf = x as f64;
                        let delta = xf - mean;
                        mean += delta / (i + 1) as f64;
                        m2 += delta * (xf - mean);
                    }
                    std_from_var(m2 / (c - 1) as f64)
                })
                .collect()
        } else {
            let d = contig.flat_f64();
            d.par_chunks(c)
                .with_min_len(32)
                .map(|row| {
                    let mut mean = 0.0f64;
                    let mut m2 = 0.0f64;
                    for (i, &x) in row.iter().enumerate() {
                        let delta = x - mean;
                        mean += delta / (i + 1) as f64;
                        m2 += delta * (x - mean);
                    }
                    std_from_var(m2 / (c - 1) as f64)
                })
                .collect()
        };
        Ok(Vector::new(stds))
    }

    pub fn var_axis1(&self) -> PyResult<Vector> {
        self.require_at_most_2d("var_axis1", "var(axis=1)")?;
        let (_r, c) = (self.nrows(), self.ncols());
        if c < 2 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Need at least 2 columns",
            ));
        }
        let contig = self.to_contiguous();
        let vars: Vec<f64> = if contig.is_f32() {
            let d = contig.data_f32();
            d.par_chunks(c)
                .with_min_len(32)
                .map(|row| {
                    let mut mean = 0.0f64;
                    let mut m2 = 0.0f64;
                    for (i, &x) in row.iter().enumerate() {
                        let xf = x as f64;
                        let delta = xf - mean;
                        mean += delta / (i + 1) as f64;
                        m2 += delta * (xf - mean);
                    }
                    m2 / (c - 1) as f64
                })
                .collect()
        } else {
            let d = contig.flat_f64();
            d.par_chunks(c)
                .with_min_len(32)
                .map(|row| {
                    let mut mean = 0.0f64;
                    let mut m2 = 0.0f64;
                    for (i, &x) in row.iter().enumerate() {
                        let delta = x - mean;
                        mean += delta / (i + 1) as f64;
                        m2 += delta * (x - mean);
                    }
                    m2 / (c - 1) as f64
                })
                .collect()
        };
        Ok(Vector::new(vars))
    }

    // â”€â”€ axis variants for max / min â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    pub fn max_axis0(&self) -> PyResult<Vector> {
        self.require_at_most_2d("max_axis0", "max(axis=0)")?;
        let (r, c) = (self.nrows(), self.ncols());
        // f32 storage cannot be viewed via data(); the else-branch converts it.
        if self.is_contiguous() && !self.is_f32() {
            let d = self.data();
            if r * c < 500_000 {
                let mut acc = d[..c].to_vec();
                let mut j = 0;
                while j + 8 <= c {
                    unsafe {
                        let mut best = [0.0_f64; 8];
                        std::ptr::copy_nonoverlapping(d.as_ptr().add(j), best.as_mut_ptr(), 8);
                        let mut nan = [false; 8];
                        for i in 1..r {
                            let row = d.as_ptr().add(i * c + j);
                            for k in 0..8 {
                                let v = *row.add(k);
                                nan[k] |= v.is_nan();
                                if v > best[k] {
                                    best[k] = v;
                                }
                            }
                        }
                        for k in 0..8 {
                            if nan[k] { best[k] = f64::NAN; }
                        }
                        std::ptr::copy_nonoverlapping(best.as_ptr(), acc.as_mut_ptr().add(j), 8);
                    }
                    j += 8;
                }
                for i in 1..r {
                    let base = i * c;
                    for jj in j..c {
                        let v = d[base + jj];
                        if v.is_nan() {
                            acc[jj] = f64::NAN;
                        } else if v > acc[jj] {
                            acc[jj] = v;
                        }
                    }
                }
                Ok(Vector::new(acc))
            } else {
                use rayon::prelude::*;
                let nthreads = rayon::current_num_threads().max(1);
                let chunk_size = (c / nthreads).max(1);
                let mut out = d[..c].to_vec();
                out.par_chunks_mut(chunk_size)
                    .enumerate()
                    .for_each(|(t, out_chunk)| {
                        let col_start = t * chunk_size;
                        let col_end = (col_start + out_chunk.len()).min(c);
                        out_chunk.copy_from_slice(&d[col_start..col_end]);
                        let mut nan = vec![false; out_chunk.len()];
                        for i in 1..r {
                            let row = &d[i * c + col_start..i * c + col_end];
                            for (k, (o, v)) in out_chunk.iter_mut().zip(row.iter()).enumerate() {
                                nan[k] |= v.is_nan();
                                if *v > *o {
                                    *o = *v;
                                }
                            }
                        }
                        for (k, o) in out_chunk.iter_mut().enumerate() {
                            if nan[k] { *o = f64::NAN; }
                        }
                    });
                Ok(Vector::new(out))
            }
        } else {
            let contig = self.to_contiguous();
            let d = if contig.is_f32() {
                contig.data_f32().iter().map(|&x| x as f64).collect::<Vec<_>>()
            } else {
                contig.data().to_vec()
            };
            let mut acc = d[..c].to_vec();
            for i in 1..r {
                let base = i * c;
                for j in 0..c {
                    let v = d[base + j];
                    if v.is_nan() {
                        acc[j] = f64::NAN;
                    } else if v > acc[j] {
                        acc[j] = v;
                    }
                }
            }
            Ok(Vector::new(acc))
        }
    }

    pub fn max_axis1(&self) -> PyResult<Vector> {
        self.require_at_most_2d("max_axis1", "max(axis=1)")?;
        let (_r, c) = (self.nrows(), self.ncols());
        let contig = self.to_contiguous();
        let out: Vec<f64> = if contig.is_f32() {
            let d = contig.data_f32();
            if d.len() < 32_768 {
                d.chunks(c).map(fast_max_f32).collect()
            } else {
                d.par_chunks(c)
                    .with_min_len(32)
                    .map(|row| fast_max_f32(row))
                    .collect()
            }
        } else {
            let d = contig.flat_f64();
            if d.len() < 32_768 {
                d.chunks(c).map(fast_max_f64).collect()
            } else {
                d.par_chunks(c)
                    .with_min_len(32)
                    .map(|row| fast_max_f64(row))
                    .collect()
            }
        };
        Ok(Vector::new(out))
    }

    pub fn min_axis0(&self) -> PyResult<Vector> {
        self.require_at_most_2d("min_axis0", "min(axis=0)")?;
        let (r, c) = (self.nrows(), self.ncols());
        // f32 storage cannot be viewed via data(); the else-branch converts it.
        if self.is_contiguous() && !self.is_f32() {
            let d = self.data();
            if r * c < 500_000 {
                let mut acc = d[..c].to_vec();
                let mut j = 0;
                while j + 8 <= c {
                    unsafe {
                        let mut best = [0.0_f64; 8];
                        std::ptr::copy_nonoverlapping(d.as_ptr().add(j), best.as_mut_ptr(), 8);
                        let mut nan = [false; 8];
                        for i in 1..r {
                            let row = d.as_ptr().add(i * c + j);
                            for k in 0..8 {
                                let v = *row.add(k);
                                nan[k] |= v.is_nan();
                                if v < best[k] {
                                    best[k] = v;
                                }
                            }
                        }
                        for k in 0..8 {
                            if nan[k] { best[k] = f64::NAN; }
                        }
                        std::ptr::copy_nonoverlapping(best.as_ptr(), acc.as_mut_ptr().add(j), 8);
                    }
                    j += 8;
                }
                for i in 1..r {
                    let base = i * c;
                    for jj in j..c {
                        let v = d[base + jj];
                        if v.is_nan() {
                            acc[jj] = f64::NAN;
                        } else if v < acc[jj] {
                            acc[jj] = v;
                        }
                    }
                }
                Ok(Vector::new(acc))
            } else {
                use rayon::prelude::*;
                let nthreads = rayon::current_num_threads().max(1);
                let chunk_size = (c / nthreads).max(1);
                let mut out = d[..c].to_vec();
                out.par_chunks_mut(chunk_size)
                    .enumerate()
                    .for_each(|(t, out_chunk)| {
                        let col_start = t * chunk_size;
                        let col_end = (col_start + out_chunk.len()).min(c);
                        out_chunk.copy_from_slice(&d[col_start..col_end]);
                        let mut nan = vec![false; out_chunk.len()];
                        for i in 1..r {
                            let row = &d[i * c + col_start..i * c + col_end];
                            for (k, (o, v)) in out_chunk.iter_mut().zip(row.iter()).enumerate() {
                                nan[k] |= v.is_nan();
                                if *v < *o {
                                    *o = *v;
                                }
                            }
                        }
                        for (k, o) in out_chunk.iter_mut().enumerate() {
                            if nan[k] { *o = f64::NAN; }
                        }
                    });
                Ok(Vector::new(out))
            }
        } else {
            let contig = self.to_contiguous();
            let d = if contig.is_f32() {
                contig.data_f32().iter().map(|&x| x as f64).collect::<Vec<_>>()
            } else {
                contig.data().to_vec()
            };
            let mut acc = d[..c].to_vec();
            for i in 1..r {
                let base = i * c;
                for j in 0..c {
                    let v = d[base + j];
                    if v.is_nan() {
                        acc[j] = f64::NAN;
                    } else if v < acc[j] {
                        acc[j] = v;
                    }
                }
            }
            Ok(Vector::new(acc))
        }
    }

    pub fn min_axis1(&self) -> PyResult<Vector> {
        self.require_at_most_2d("min_axis1", "min(axis=1)")?;
        let (_r, c) = (self.nrows(), self.ncols());
        let contig = self.to_contiguous();
        let out: Vec<f64> = if contig.is_f32() {
            let d = contig.data_f32();
            if d.len() < 32_768 {
                d.chunks(c).map(fast_min_f32).collect()
            } else {
                d.par_chunks(c)
                    .with_min_len(32)
                    .map(|row| fast_min_f32(row))
                    .collect()
            }
        } else {
            let d = contig.flat_f64();
            if d.len() < 32_768 {
                d.chunks(c).map(fast_min_f64).collect()
            } else {
                d.par_chunks(c)
                    .with_min_len(32)
                    .map(|row| fast_min_f64(row))
                    .collect()
            }
        };
        Ok(Vector::new(out))
    }

    // â”€â”€ axis variants for argmax / argmin â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    pub fn argmax_axis0(&self) -> PyResult<VectorInt> {
        self.require_at_most_2d("argmax_axis0", "argmax(axis=0)")?;
        let (r, c) = (self.nrows(), self.ncols());
        let contig = self.to_contiguous();
        // Strided column scan, no per-column temp Vec. Rayon gate
        // matches compute_sum_axis0 (serial below 16k elements --
        // the old always-parallel path cost ~12us of dispatch and
        // allocation at 100x100).
        let parallel = r * c >= 16384 && r >= 32;
        let out: Vec<i64> = if contig.is_f32() {
            let d = contig.data_f32();
            if parallel {
                (0..c).into_par_iter()
                    .map(|j| argmax_col_f32(d, c, j, r) as i64)
                    .collect()
            } else {
                (0..c).map(|j| argmax_col_f32(d, c, j, r) as i64).collect()
            }
        } else {
            let d = contig.flat_f64();
            if parallel {
                (0..c).into_par_iter()
                    .map(|j| argmax_col_f64(&d, c, j, r) as i64)
                    .collect()
            } else {
                (0..c).map(|j| argmax_col_f64(&d, c, j, r) as i64).collect()
            }
        };
        Ok(VectorInt::new(out))
    }

    pub fn argmax_axis1(&self) -> PyResult<VectorInt> {
        self.require_at_most_2d("argmax_axis1", "argmax(axis=1)")?;
        let (r, c) = (self.nrows(), self.ncols());
        let contig = self.to_contiguous();
        // Rows are contiguous slices -- no gather needed. Same rayon
        // gate as axis0/sum/mean (was always-parallel before).
        let parallel = r * c >= 16384 && r >= 32;
        let out: Vec<i64> = if contig.is_f32() {
            let d = contig.data_f32();
            if parallel {
                d.par_chunks(c)
                    .with_min_len(32)
                    .map(|row| parallel_argmax_f32(row) as i64)
                    .collect()
            } else {
                d.chunks_exact(c)
                    .map(|row| fast_argmax_f32(row) as i64)
                    .collect()
            }
        } else {
            let d = contig.flat_f64();
            if parallel {
                d.par_chunks(c)
                    .with_min_len(32)
                    .map(|row| parallel_argmax_f64(row) as i64)
                    .collect()
            } else {
                d.chunks_exact(c)
                    .map(|row| fast_argmax_f64(row) as i64)
                    .collect()
            }
        };
        Ok(VectorInt::new(out))
    }

    pub fn argmin_axis0(&self) -> PyResult<VectorInt> {
        self.require_at_most_2d("argmin_axis0", "argmin(axis=0)")?;
        let (r, c) = (self.nrows(), self.ncols());
        let contig = self.to_contiguous();
        // Strided column scan, no per-column temp Vec; rayon gate
        // matches compute_sum_axis0 (same as argmax_axis0).
        let parallel = r * c >= 16384 && r >= 32;
        let out: Vec<i64> = if contig.is_f32() {
            let d = contig.data_f32();
            if parallel {
                (0..c).into_par_iter()
                    .map(|j| argmin_col_f32(d, c, j, r) as i64)
                    .collect()
            } else {
                (0..c).map(|j| argmin_col_f32(d, c, j, r) as i64).collect()
            }
        } else {
            let d = contig.flat_f64();
            if parallel {
                (0..c).into_par_iter()
                    .map(|j| argmin_col_f64(&d, c, j, r) as i64)
                    .collect()
            } else {
                (0..c).map(|j| argmin_col_f64(&d, c, j, r) as i64).collect()
            }
        };
        Ok(VectorInt::new(out))
    }

    pub fn argmin_axis1(&self) -> PyResult<VectorInt> {
        self.require_at_most_2d("argmin_axis1", "argmin(axis=1)")?;
        let (r, c) = (self.nrows(), self.ncols());
        let contig = self.to_contiguous();
        // Rows are contiguous; same rayon gate as axis0 (was
        // always-parallel before, same as argmax_axis1).
        let parallel = r * c >= 16384 && r >= 32;
        let out: Vec<i64> = if contig.is_f32() {
            let d = contig.data_f32();
            if parallel {
                d.par_chunks(c)
                    .with_min_len(32)
                    .map(|row| parallel_argmin_f32(row) as i64)
                    .collect()
            } else {
                d.chunks_exact(c)
                    .map(|row| fast_argmin_f32(row) as i64)
                    .collect()
            }
        } else {
            let d = contig.flat_f64();
            if parallel {
                d.par_chunks(c)
                    .with_min_len(32)
                    .map(|row| parallel_argmin_f64(row) as i64)
                    .collect()
            } else {
                d.chunks_exact(c)
                    .map(|row| fast_argmin_f64(row) as i64)
                    .collect()
            }
        };
        Ok(VectorInt::new(out))
    }

    // â”€â”€ axis= keyword wrappers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    #[pyo3(signature = (axis=None, keepdims=false))]
    pub fn mean<'py>(&self, py: Python<'py>, axis: Option<isize>, keepdims: bool) -> PyResult<Bound<'py, PyAny>> {
        let resolved = resolve_axis(axis, self.ndim())?;
        if let Some(axis_index) = resolved {
            if self.ndim() != 2 {
                let result = reduce_nd_axis(self, axis_index, keepdims, 1)?;
                return nd_axis_result(py, result);
            }
        }
        match resolved {
            None => {
                let v = self.mean_no_axis();
                if keepdims {
                    Ok(Array::from_flat(vec![v], vec![1, 1]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            Some(0) => {
                let v = self.mean_axis0()?;
                if keepdims {
                    Ok(Array::from_flat(v.copy_to_vec(), vec![1, self.ncols()]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            Some(1) => {
                let v = self.mean_axis1()?;
                if keepdims {
                    Ok(Array::from_flat(v.copy_to_vec(), vec![self.nrows(), 1]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            _ => Err(pyo3::exceptions::PyValueError::new_err("axis must be 0 or 1")),
        }
    }

    #[pyo3(signature = (axis=None, keepdims=false))]
    pub fn variance<'py>(&self, py: Python<'py>, axis: Option<isize>, keepdims: bool) -> PyResult<Bound<'py, PyAny>> {
        let resolved = resolve_axis(axis, self.ndim())?;
        if let Some(axis_index) = resolved {
            if self.ndim() != 2 {
                let result = reduce_nd_axis(self, axis_index, keepdims, 3)?;
                return nd_axis_result(py, result);
            }
        }
        match resolved {
            None => {
                let v = self.var_no_axis();
                if keepdims {
                    Ok(Array::from_flat(vec![v], vec![1, 1]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            Some(0) => {
                let v = self.var_axis0()?;
                if keepdims {
                    Ok(Array::from_flat(v.copy_to_vec(), vec![1, self.ncols()]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            Some(1) => {
                let v = self.var_axis1()?;
                if keepdims {
                    Ok(Array::from_flat(v.copy_to_vec(), vec![self.nrows(), 1]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            _ => Err(pyo3::exceptions::PyValueError::new_err("axis must be 0 or 1")),
        }
    }

    #[pyo3(signature = (axis=None, keepdims=false))]
    pub fn std_dev<'py>(&self, py: Python<'py>, axis: Option<isize>, keepdims: bool) -> PyResult<Bound<'py, PyAny>> {
        let resolved = resolve_axis(axis, self.ndim())?;
        if let Some(axis_index) = resolved {
            if self.ndim() != 2 {
                let result = reduce_nd_axis(self, axis_index, keepdims, 2)?;
                return nd_axis_result(py, result);
            }
        }
        match resolved {
            None => {
                let v = self.std_no_axis();
                if keepdims {
                    Ok(Array::from_flat(vec![v], vec![1, 1]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            Some(0) => {
                let v = self.std_axis0()?;
                if keepdims {
                    Ok(Array::from_flat(v.copy_to_vec(), vec![1, self.ncols()]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            Some(1) => {
                let v = self.std_axis1()?;
                if keepdims {
                    Ok(Array::from_flat(v.copy_to_vec(), vec![self.nrows(), 1]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            _ => Err(pyo3::exceptions::PyValueError::new_err("axis must be 0 or 1")),
        }
    }

    #[pyo3(signature = (axis=None, keepdims=false))]
    pub fn std<'py>(&self, py: Python<'py>, axis: Option<isize>, keepdims: bool) -> PyResult<Bound<'py, PyAny>> {
        self.std_dev(py, axis, keepdims)
    }

    #[pyo3(signature = (axis=None, keepdims=false))]
    pub fn max<'py>(&self, py: Python<'py>, axis: Option<isize>, keepdims: bool) -> PyResult<Bound<'py, PyAny>> {
        let resolved = resolve_axis(axis, self.ndim())?;
        if self.len() == 0 && (self.ndim() == 2 || resolved.is_none()) {
            return Err(empty_reduction("max"));
        }
        if let Some(axis_index) = resolved {
            if self.ndim() != 2 {
                let result = reduce_nd_axis(self, axis_index, keepdims, 4)?;
                return nd_axis_result(py, result);
            }
        }
        match resolved {
            None => {
                let v = self.max_no_axis();
                if keepdims {
                    Ok(Array::from_flat(vec![v], vec![1, 1]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            Some(0) => {
                let v = self.max_axis0()?;
                if keepdims {
                    Ok(Array::from_flat(v.copy_to_vec(), vec![1, self.ncols()]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            Some(1) => {
                let v = self.max_axis1()?;
                if keepdims {
                    Ok(Array::from_flat(v.copy_to_vec(), vec![self.nrows(), 1]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            _ => Err(pyo3::exceptions::PyValueError::new_err("axis must be 0 or 1")),
        }
    }

    #[pyo3(signature = (axis=None, keepdims=false))]
    pub fn min<'py>(&self, py: Python<'py>, axis: Option<isize>, keepdims: bool) -> PyResult<Bound<'py, PyAny>> {
        let resolved = resolve_axis(axis, self.ndim())?;
        if self.len() == 0 && (self.ndim() == 2 || resolved.is_none()) {
            return Err(empty_reduction("min"));
        }
        if let Some(axis_index) = resolved {
            if self.ndim() != 2 {
                let result = reduce_nd_axis(self, axis_index, keepdims, 5)?;
                return nd_axis_result(py, result);
            }
        }
        match resolved {
            None => {
                let v = self.min_no_axis();
                if keepdims {
                    Ok(Array::from_flat(vec![v], vec![1, 1]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            Some(0) => {
                let v = self.min_axis0()?;
                if keepdims {
                    Ok(Array::from_flat(v.copy_to_vec(), vec![1, self.ncols()]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            Some(1) => {
                let v = self.min_axis1()?;
                if keepdims {
                    Ok(Array::from_flat(v.copy_to_vec(), vec![self.nrows(), 1]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            _ => Err(pyo3::exceptions::PyValueError::new_err("axis must be 0 or 1")),
        }
    }

    #[pyo3(signature = (axis=None, keepdims=false))]
    pub fn argmax<'py>(&self, py: Python<'py>, axis: Option<isize>, keepdims: bool) -> PyResult<Bound<'py, PyAny>> {
        let resolved = resolve_axis(axis, self.ndim())?;
        if self.len() == 0 && (self.ndim() == 2 || resolved.is_none()) {
            return Err(pyo3::exceptions::PyValueError::new_err("argmax: cannot operate on empty array"));
        }
        if let Some(axis_index) = resolved {
            if self.ndim() != 2 {
                let result = reduce_nd_axis(self, axis_index, keepdims, 6)?;
                return nd_axis_result(py, result);
            }
        }
        match resolved {
            None => {
                let index = self.argmax_no_axis();
                if keepdims {
                    Ok(Array::from_flat(vec![index as f64], vec![1, 1]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(index.into_pyobject(py)?.into_any())
                }
            }
            Some(0) => {
                let v = self.argmax_axis0()?;
                if keepdims {
                    let vals: Vec<f64> = v.to_list_internal().into_iter().map(|x| x as f64).collect();
                    Ok(Array::from_flat(vals, vec![1, self.ncols()]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            Some(1) => {
                let v = self.argmax_axis1()?;
                if keepdims {
                    let vals: Vec<f64> = v.to_list_internal().into_iter().map(|x| x as f64).collect();
                    Ok(Array::from_flat(vals, vec![self.nrows(), 1]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            _ => Err(pyo3::exceptions::PyValueError::new_err("axis must be 0 or 1")),
        }
    }

    #[pyo3(signature = (axis=None, keepdims=false))]
    pub fn argmin<'py>(&self, py: Python<'py>, axis: Option<isize>, keepdims: bool) -> PyResult<Bound<'py, PyAny>> {
        let resolved = resolve_axis(axis, self.ndim())?;
        if self.len() == 0 && (self.ndim() == 2 || resolved.is_none()) {
            return Err(pyo3::exceptions::PyValueError::new_err("argmin: cannot operate on empty array"));
        }
        if let Some(axis_index) = resolved {
            if self.ndim() != 2 {
                let result = reduce_nd_axis(self, axis_index, keepdims, 7)?;
                return nd_axis_result(py, result);
            }
        }
        match resolved {
            None => {
                let index = self.argmin_no_axis();
                if keepdims {
                    Ok(Array::from_flat(vec![index as f64], vec![1, 1]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(index.into_pyobject(py)?.into_any())
                }
            }
            Some(0) => {
                let v = self.argmin_axis0()?;
                if keepdims {
                    let vals: Vec<f64> = v.to_list_internal().into_iter().map(|x| x as f64).collect();
                    Ok(Array::from_flat(vals, vec![1, self.ncols()]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            Some(1) => {
                let v = self.argmin_axis1()?;
                if keepdims {
                    let vals: Vec<f64> = v.to_list_internal().into_iter().map(|x| x as f64).collect();
                    Ok(Array::from_flat(vals, vec![self.nrows(), 1]).into_pyobject(py)?.into_any().into())
                } else {
                    Ok(v.into_pyobject(py)?.into_any().into())
                }
            }
            _ => Err(pyo3::exceptions::PyValueError::new_err("axis must be 0 or 1")),
        }
    }

    // â”€â”€ Comparison / mask ops â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    // Use with_slice_f64 to borrow the data in-place rather than copying via to_vec_f64.
    // Scalar comparisons return ArrayBool (bit-packed), same as the dunders.
    // These delegate to the proven AVX2 pack kernels — no Vec<bool>, no list.
    pub fn gt<'py>(&self, val: &Bound<'py, PyAny>) -> PyResult<ArrayBool> {
        self.cmp_any_bool(val, Cmp::Gt)
    }
    pub fn lt<'py>(&self, val: &Bound<'py, PyAny>) -> PyResult<ArrayBool> {
        self.cmp_any_bool(val, Cmp::Lt)
    }
    pub fn ge<'py>(&self, val: &Bound<'py, PyAny>) -> PyResult<ArrayBool> {
        self.cmp_any_bool(val, Cmp::Ge)
    }
    pub fn le<'py>(&self, val: &Bound<'py, PyAny>) -> PyResult<ArrayBool> {
        self.cmp_any_bool(val, Cmp::Le)
    }
    pub fn eq_scalar<'py>(&self, val: &Bound<'py, PyAny>) -> PyResult<ArrayBool> {
        self.cmp_any_bool(val, Cmp::Eq)
    }
    pub fn ne_scalar<'py>(&self, val: &Bound<'py, PyAny>) -> PyResult<ArrayBool> {
        self.cmp_any_bool(val, Cmp::Ne)
    }
    pub fn isnan(&self) -> ArrayBool {
        self.isnan_bool()
    }
    pub fn isfinite(&self) -> ArrayBool {
        self.isfinite_bool()
    }
    pub fn isinf(&self) -> ArrayBool {
        self.isinf_bool()
    }

    /// `where(mask, self, other)` with a bit-packed `ArrayBool` mask. Delegates
    /// to `where_bool` — the scalar-broadcast AVX2 blend. No `Vec<bool>`, no
    /// `to_vec_*` copy of the source.
    pub fn where_scalar(&self, mask: &ArrayBool, other: f64) -> PyResult<Self> {
        if mask.len() != self.len() {
            return Err(pyo3::exceptions::PyValueError::new_err("Mask len mismatch"));
        }
        let n = self.len();
        let contig = self.to_contiguous();
        if self.is_f32() {
            let out = select_bits_f32_scalar(contig.data_f32(), other as f32, &mask.words, n);
            Ok(Self::from_flat_f32(out, self.shape.clone()))
        } else {
            let out = select_bits_f64_scalar(contig.data(), other, &mask.words, n);
            Ok(self.same_dtype(Self::from_flat(out, self.shape.clone())))
        }
    }

    /// Bit-packed where: keep elements where `mask` (ArrayBool) is set, else `other`.
    /// Borrows the contiguous source (cheap Arc clone if already contiguous) and
    /// delegates to a scalar-broadcast AVX2 blend — the false-side is a
    /// broadcast scalar, never a materialized n-element buffer. The blend reads
    /// the packed words directly (branch-free): no `trailing_zeros` scatter, no
    /// `Vec<bool>`, no per-element branch mispredicts at ~50% density.
    pub fn where_bool<'py>(&self, mask: &ArrayBool, other: &Bound<'py, PyAny>) -> PyResult<Self> {
        if mask.len() != self.len() {
            return Err(pyo3::exceptions::PyValueError::new_err("Mask len mismatch"));
        }
        if let Ok(other_array) = other.extract::<PyRef<Array>>() {
            if other_array.shape != self.shape {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "where_bool Array operand must have the same shape",
                ));
            }
            let lhs = self.to_vec_f64();
            let rhs = other_array.to_vec_f64();
            let bits = mask.to_bool_vec();
            let result: Vec<f64> = lhs.iter().zip(rhs.iter()).zip(bits.iter())
                .map(|((&a, &b), &take_a)| if take_a { a } else { b })
                .collect();
            return Ok(self.same_dtype(Self::from_flat(result, self.shape.clone())));
        }
        let other: f64 = other.extract().map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err("where_bool expects a scalar or Array")
        })?;
        let n = self.len();
        let contig = self.to_contiguous();
        if self.is_f32() {
            let src = contig.data_f32();
            let out = select_bits_f32_scalar(src, other as f32, &mask.words, n);
            Ok(Self::from_flat_f32(out, self.shape.clone()))
        } else {
            let src = contig.data();
            let out = select_bits_f64_scalar(src, other, &mask.words, n);
            Ok(self.same_dtype(Self::from_flat(out, self.shape.clone())))
        }
    }

    /// Compute the Pearson correlation matrix (rows = variables).
    ///
    /// Returns an N x N correlation matrix where element (i, j) is the
    /// correlation between row i and row j.
    pub fn correlation_matrix<'py>(&self, py: Python<'py>) -> PyResult<Self> {
        crate::stats::inferential::correlation_matrix(py, self)
    }

    /// Compute the pairwise Euclidean distance matrix between rows of two arrays.
    ///
    /// Returns an M x N array of distances where M is self.nrows() and N is other.nrows().
    pub fn cdist<'py>(&self, py: Python<'py>, other: &Array) -> PyResult<Self> {
        crate::geometry::cdist(py, self, other)
    }

    /// Calculate the Euclidean distance between this Array (rows) and a query point.
    /// If the query is a 1D Vector, returns a 1D Vector of distances.
    pub fn distance<'py>(
        &self,
        py: Python<'py>,
        query: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if let Ok(v) = query.extract::<PyRef<Vector>>() {
            let (r, c) = (self.nrows(), self.ncols());
            if c != v.len_internal() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Dimension mismatch between Array columns and query Vector",
                ));
            }
            let contig = self.to_contiguous();
            let d = contig.to_vec_f64();
            let distances: Vec<f64> = v.with_slice(|vs| {
                if r >= PAR_THRESHOLD {
                    (0..r)
                        .into_par_iter()
                        .map(|i| {
                            let row = &d[i * c..(i + 1) * c];
                            row.iter()
                                .zip(vs.iter())
                                .map(|(a, b)| (a - b).powi(2))
                                .sum::<f64>()
                                .sqrt()
                        })
                        .collect()
                } else {
                    (0..r)
                        .map(|i| {
                            let row = &d[i * c..(i + 1) * c];
                            row.iter()
                                .zip(vs.iter())
                                .map(|(a, b)| (a - b).powi(2))
                                .sum::<f64>()
                                .sqrt()
                        })
                        .collect()
                }
            });
            Ok(Vector::new(distances).into_pyobject(py)?.into_any().into())
        } else if let Ok(arr) = query.extract::<PyRef<Array>>() {
            // Fall back to cdist if passing an Array
            let res = crate::geometry::cdist(py, self, &arr)?;
            Ok(res.into_pyobject(py)?.into_any().into())
        } else {
            Err(pyo3::exceptions::PyTypeError::new_err(
                "Query must be a Vector or Array",
            ))
        }
    }

    /// Sort all elements in flattened order, returning a new 1Ã—n Array.
    /// Uses branchless f64â†’u64 bit transform for IEEE-754 total ordering.
    /// Parallel via rayon above PAR_THRESHOLD.
    pub fn sort(&self) -> Self {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let n = data.len();

        if n <= 1 {
            return self.clone();
        }

        let mut sorted: Vec<f64> = data.to_vec();

        if n >= PAR_THRESHOLD {
            sorted.par_sort_unstable_by_key(|&x| crate::vector::core::f64_to_sortable_u64(x));
        } else {
            sorted.sort_unstable_by_key(|&x| crate::vector::core::f64_to_sortable_u64(x));
        }

        self.same_dtype(Self::from_flat(sorted, vec![n]))
    }

    /// Sort along the given axis, returning a new Array of the same shape.
    /// axis=0 sorts each column; axis=1 sorts each row (default for 2D).
    #[pyo3(signature = (axis=None))]
    pub fn sort_axis(&self, axis: Option<isize>) -> PyResult<Self> {
        let ndim = self.ndim();
        let axis = match axis {
            Some(a) => {
                let resolved = if a < 0 { (a + ndim as isize) as usize } else { a as usize };
                if resolved >= ndim {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        format!("axis {} is out of bounds for array of dimension {}", a, ndim),
                    ));
                }
                resolved
            }
            None => ndim - 1,
        };

        if ndim == 2 {
            let rows = self.shape[0];
            let cols = self.shape[1];
            if axis == 1 {
                let src = self.to_contiguous();
                let mut result = src.flat_f64().to_vec();
                for r in 0..rows {
                    let start = r * cols;
                    let end = start + cols;
                    let mut row_data: Vec<f64> = result[start..end].to_vec();
                    if cols >= PAR_THRESHOLD {
                        row_data.par_sort_unstable_by_key(|&x| crate::vector::core::f64_to_sortable_u64(x));
                    } else {
                        row_data.sort_unstable_by_key(|&x| crate::vector::core::f64_to_sortable_u64(x));
                    }
                    result[start..end].copy_from_slice(&row_data);
                }
                Ok(self.same_dtype(Self::from_flat(result, self.shape.clone())))
            } else {
                let src = self.to_contiguous();
                let base = src.flat_f64();
                let mut cols_data: Vec<Vec<f64>> = (0..cols).map(|c| {
                    (0..rows).map(|r| base[r * cols + c]).collect()
                }).collect();

                for col in &mut cols_data {
                    if rows >= PAR_THRESHOLD {
                        col.par_sort_unstable_by_key(|&x| crate::vector::core::f64_to_sortable_u64(x));
                    } else {
                        col.sort_unstable_by_key(|&x| crate::vector::core::f64_to_sortable_u64(x));
                    }
                }

                let mut result = vec![0.0; rows * cols];
                for c in 0..cols {
                    for r in 0..rows {
                        result[r * cols + c] = cols_data[c][r];
                    }
                }
                Ok(self.same_dtype(Self::from_flat(result, self.shape.clone())))
            }
        } else {
            let src = self.to_contiguous();
            let mut sorted = src.flat_f64().to_vec();
            if sorted.len() >= PAR_THRESHOLD {
                sorted.par_sort_unstable_by_key(|&x| crate::vector::core::f64_to_sortable_u64(x));
            } else {
                sorted.sort_unstable_by_key(|&x| crate::vector::core::f64_to_sortable_u64(x));
            }
            Ok(self.same_dtype(Self::from_flat(sorted, self.shape.clone())))
        }
    }

    /// Sort in descending order, returning a new 1Ã—n Array.
    pub fn sort_desc(&self) -> Self {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let n = data.len();
        if n <= 1 {
            return self.clone();
        }
        let mut sorted: Vec<f64> = data.to_vec();
        if n >= PAR_THRESHOLD {
            sorted.par_sort_unstable_by(|&a, &b| {
                crate::vector::core::f64_to_sortable_u64(b).cmp(&crate::vector::core::f64_to_sortable_u64(a))
            });
        } else {
            sorted.sort_unstable_by(|&a, &b| {
                crate::vector::core::f64_to_sortable_u64(b).cmp(&crate::vector::core::f64_to_sortable_u64(a))
            });
        }
        self.same_dtype(Self::from_flat(sorted, vec![n]))
    }

    /// Return sorted indices (argsort) for the flattened array.
    pub fn argsort(&self) -> Vec<usize> {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let n = data.len();
        let mut idx: Vec<usize> = (0..n).collect();
        if n >= PAR_THRESHOLD {
            idx.par_sort_unstable_by_key(|&i| crate::vector::core::f64_to_sortable_u64(data[i]));
        } else {
            idx.sort_unstable_by_key(|&i| crate::vector::core::f64_to_sortable_u64(data[i]));
        }
        idx
    }

    /// Return sorted indices in descending order.
    pub fn argsort_desc(&self) -> Vec<usize> {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let n = data.len();
        let mut idx: Vec<usize> = (0..n).collect();
        if n >= PAR_THRESHOLD {
            idx.par_sort_unstable_by(|&a, &b| {
                crate::vector::core::f64_to_sortable_u64(data[b]).cmp(&crate::vector::core::f64_to_sortable_u64(data[a]))
            });
        } else {
            idx.sort_unstable_by(|&a, &b| {
                crate::vector::core::f64_to_sortable_u64(data[b]).cmp(&crate::vector::core::f64_to_sortable_u64(data[a]))
            });
        }
        idx
    }

    /// In-place sort: sorts the flattened data, replaces `self` with the sorted
    /// 1Ã—n array, and returns a copy of the new value.
    pub fn sort_inplace(&mut self) -> Self {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let n = data.len();
        if n <= 1 {
            return self.clone();
        }
        let mut sorted: Vec<f64> = data.to_vec();
        if n >= PAR_THRESHOLD {
            sorted.par_sort_unstable_by_key(|&x| crate::vector::core::f64_to_sortable_u64(x));
        } else {
            sorted.sort_unstable_by_key(|&x| crate::vector::core::f64_to_sortable_u64(x));
        }
        let out = self.same_dtype(Self::from_flat(sorted, vec![n]));
        *self = out.clone();
        out
    }

    /// Median of flattened array using one-copy introselect.
    pub fn median(&self) -> f64 {
        let mut data = selection_values_f64(self);
        let n = data.len();
        if n == 0 || data.iter().any(|x| x.is_nan()) {
            return f64::NAN;
        }
        let mid = n / 2;
        let (lower, upper, _) = data.select_nth_unstable_by(mid, compare_f64_total);
        let upper = *upper;
        if n % 2 == 1 {
            upper
        } else {
            let lower = lower.iter().copied()
                .max_by_key(|&value| crate::vector::core::f64_to_sortable_u64(value))
                .expect("even non-empty input has a lower median");
            if self.is_f32() {
                ((lower as f32 + upper as f32) / 2.0_f32) as f64
            } else {
                (lower + upper) / 2.0
            }
        }
    }

    /// Cumulative sum (prefix sum) along flattened array.
    /// Uses parallel Blelloch scan for large arrays â€” O(n/p + p) work.
    #[pyo3(signature = (axis=None))]
    pub fn cumsum(&self, axis: Option<isize>) -> PyResult<Self> {
        match axis {
            None => Ok(self.cumsum_flat()),
            Some(axis) => self.cumulate_axis(axis, |a, b| a + b),
        }
    }

    /// Cumulative product along flattened array.
    #[pyo3(signature = (axis=None))]
    pub fn cumprod(&self, axis: Option<isize>) -> PyResult<Self> {
        match axis {
            None => Ok(self.cumprod_flat()),
            Some(axis) => self.cumulate_axis(axis, |a, b| a * b),
        }
    }

    /// Finite differences: diff[i] = data[i+1] - data[i].
    /// Returns array of length n-1 (or empty if n < 2).
    #[pyo3(signature = (n=1, axis=None))]
    pub fn diff(&self, n: usize, axis: Option<isize>) -> PyResult<Self> {
        if n == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err("diff requires n >= 1"));
        }
        if let Some(axis) = axis {
            return self.diff_axis(n, axis);
        }

        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let len = data.len();

        if len <= n {
            return Ok(self.same_dtype(Self::from_flat(vec![], vec![0])));
        }

        let mut result: Vec<f64> = data.to_vec();
        for _ in 0..n {
            let prev = result.clone();
            let new_len = prev.len() - 1;
            result.resize(new_len, 0.0);
            if new_len >= PAR_THRESHOLD {
                result
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(i, out)| {
                        *out = prev[i + 1] - prev[i];
                    });
            } else {
                for i in 0..new_len {
                    result[i] = prev[i + 1] - prev[i];
                }
            }
        }

        let out_len = result.len();
        Ok(self.same_dtype(Self::from_flat(result, vec![out_len])))
    }

    /// Inner product (dot product) of flattened arrays.
    /// Returns a scalar f64. Uses 8x unrolled branchless kernel + parallel reduction.
    pub fn dot(&self, other: &Array) -> PyResult<f64> {
        let a_flat = self.to_contiguous();
        let b_flat = other.to_contiguous();
        let a_data = a_flat.flat_f64();
        let b_data = b_flat.flat_f64();
        let n = a_data.len();

        if n != b_data.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "dot: Arrays must have the same number of elements: {} vs {}",
                n,
                b_data.len()
            )));
        }

        if n == 0 {
            return Ok(0.0);
        }

        let result = if n >= PAR_THRESHOLD {
            let num_threads = rayon::current_num_threads();
            let chunk_size = (n + num_threads - 1) / num_threads;

            a_data
                .par_chunks(chunk_size)
                .zip(b_data.par_chunks(chunk_size))
                .map(|(a_chunk, b_chunk)| {
                    let mut sum = 0.0_f64;
                    let len = a_chunk.len();
                    let p1 = a_chunk.as_ptr();
                    let p2 = b_chunk.as_ptr();
                    let mut i = 0;
                    while i + 8 <= len {
                        unsafe {
                            sum += p1.add(i).read() * p2.add(i).read()
                                + p1.add(i + 1).read() * p2.add(i + 1).read()
                                + p1.add(i + 2).read() * p2.add(i + 2).read()
                                + p1.add(i + 3).read() * p2.add(i + 3).read()
                                + p1.add(i + 4).read() * p2.add(i + 4).read()
                                + p1.add(i + 5).read() * p2.add(i + 5).read()
                                + p1.add(i + 6).read() * p2.add(i + 6).read()
                                + p1.add(i + 7).read() * p2.add(i + 7).read();
                        }
                        i += 8;
                    }
                    while i < len {
                        unsafe {
                            sum += p1.add(i).read() * p2.add(i).read();
                        }
                        i += 1;
                    }
                    sum
                })
                .sum()
        } else {
            let mut sum = 0.0_f64;
            let p1 = a_data.as_ptr();
            let p2 = b_data.as_ptr();
            let mut i = 0;
            while i + 8 <= n {
                unsafe {
                    sum += p1.add(i).read() * p2.add(i).read()
                        + p1.add(i + 1).read() * p2.add(i + 1).read()
                        + p1.add(i + 2).read() * p2.add(i + 2).read()
                        + p1.add(i + 3).read() * p2.add(i + 3).read()
                        + p1.add(i + 4).read() * p2.add(i + 4).read()
                        + p1.add(i + 5).read() * p2.add(i + 5).read()
                        + p1.add(i + 6).read() * p2.add(i + 6).read()
                        + p1.add(i + 7).read() * p2.add(i + 7).read();
                }
                i += 8;
            }
            while i < n {
                unsafe {
                    sum += p1.add(i).read() * p2.add(i).read();
                }
                i += 1;
            }
            sum
        };

        Ok(result)
    }

    /// Dot product of all elements, in row-major order, with a Vector of the
    /// same total length. For a matrix-vector product, use `a @ v`.
    pub fn dot_vec(&self, other: &Vector) -> PyResult<f64> {
        let a_flat = self.to_contiguous();
        let a_data = a_flat.flat_f64();
        let n = a_data.len();

        if n != other.len_internal() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "dot: Array has {} elements, Vector has {}",
                n,
                other.len_internal()
            )));
        }

        other.with_slice(|b_data| {
            let mut sum = 0.0_f64;
            let p1 = a_data.as_ptr();
            let p2 = b_data.as_ptr();
            let mut i = 0;
            while i + 8 <= n {
                unsafe {
                    sum += p1.add(i).read() * p2.add(i).read()
                        + p1.add(i + 1).read() * p2.add(i + 1).read()
                        + p1.add(i + 2).read() * p2.add(i + 2).read()
                        + p1.add(i + 3).read() * p2.add(i + 3).read()
                        + p1.add(i + 4).read() * p2.add(i + 4).read()
                        + p1.add(i + 5).read() * p2.add(i + 5).read()
                        + p1.add(i + 6).read() * p2.add(i + 6).read()
                        + p1.add(i + 7).read() * p2.add(i + 7).read();
                }
                i += 8;
            }
            while i < n {
                unsafe {
                    sum += p1.add(i).read() * p2.add(i).read();
                }
                i += 1;
            }
            Ok(sum)
        })
    }

    /// Euclidean norm (L2): sqrt(sum(xÂ²)).
    /// Hybrid: parallel chunked sum-of-squares for large, serial 8x unrolled for small.
    pub fn norm(&self) -> f64 {
        let first = if self.is_f32() && self.is_contiguous() {
            (sum_sq_f32(self.data_f32()) as f64).sqrt()
        } else {
            sum_sq_f64(&self.to_contiguous().flat_f64()).sqrt()
        };
        if crate::in_safe_range(first) {
            return first;
        }
        self.with_slice_f64(|d| crate::rescale_if_extreme(first, d, crate::l2_of))
    }

    /// Percentile at given q (0-100), using one-copy introselect.
    #[pyo3(signature = (q))]
    pub fn percentile(&self, q: f64) -> PyResult<f64> {
        if !(0.0..=100.0).contains(&q) {
            return Err(pyo3::exceptions::PyValueError::new_err("q must be between 0 and 100"));
        }
        let mut data = selection_values_f64(self);
        let n = data.len();
        if n == 0 || data.iter().any(|x| x.is_nan()) { return Ok(f64::NAN); }
        if n == 1 { return Ok(data[0]); }
        let idx = (q / 100.0) * (n - 1) as f64;
        let lo = idx.floor() as usize;
        let hi = idx.ceil() as usize;
        Ok(if lo == hi {
            let (_, value, _) = data.select_nth_unstable_by(lo, compare_f64_total);
            *value
        } else {
            let (_, lower, upper_partition) = data.select_nth_unstable_by(lo, compare_f64_total);
            let lower = *lower;
            let upper_index = hi - lo - 1;
            let (_, upper, _) = upper_partition.select_nth_unstable_by(upper_index, compare_f64_total);
            let upper = *upper;
            let frac = idx - lo as f64;
            if self.is_f32() {
                let frac = frac as f32;
                (lower as f32 * (1.0_f32 - frac) + upper as f32 * frac) as f64
            } else {
                lower * (1.0 - frac) + upper * frac
            }
        })
    }

    /// Top-k largest or smallest elements. Returns (values, indices).
    #[pyo3(signature = (k, largest=true))]
    pub fn topk(&self, k: usize, largest: bool) -> PyResult<(Vec<f64>, Vec<usize>)> {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let n = data.len();
        if k > n {
            return Err(pyo3::exceptions::PyValueError::new_err(
                format!("topk: k={} > array size {}", k, n),
            ));
        }
        if k == 0 { return Ok((vec![], vec![])); }

        let mut idx: Vec<usize> = (0..n).collect();
        if largest {
            idx.select_nth_unstable_by(k - 1, |&a, &b| {
                crate::vector::core::f64_to_sortable_u64(data[b]).cmp(&crate::vector::core::f64_to_sortable_u64(data[a]))
            });
            idx[..k].sort_unstable_by(|&a, &b| {
                crate::vector::core::f64_to_sortable_u64(data[b]).cmp(&crate::vector::core::f64_to_sortable_u64(data[a]))
            });
        } else {
            idx.select_nth_unstable_by(k - 1, |&a, &b| {
                crate::vector::core::f64_to_sortable_u64(data[a]).cmp(&crate::vector::core::f64_to_sortable_u64(data[b]))
            });
            idx[..k].sort_unstable_by(|&a, &b| {
                crate::vector::core::f64_to_sortable_u64(data[a]).cmp(&crate::vector::core::f64_to_sortable_u64(data[b]))
            });
        }
        let values: Vec<f64> = idx[..k].iter().map(|&i| data[i]).collect();
        let indices = idx[..k].to_vec();
        Ok((values, indices))
    }

    /// Z-score normalization: (x - mean) / std.
    pub fn standardize(&self) -> Self {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let n = data.len();
        if n == 0 { return self.clone(); }

        let mean = data.iter().sum::<f64>() / n as f64;
        let var = data.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n as f64;
        let std = var.sqrt();
        if std == 0.0 { return self.same_dtype(Self::from_flat(vec![0.0; n], vec![n])); }

        let result: Vec<f64> = data.iter().map(|&x| (x - mean) / std).collect();
        self.same_dtype(Self::from_flat(result, vec![n]))
    }

    /// Population standard deviation (ddof=0).
    pub fn pop_std_dev(&self) -> f64 {
        self.pop_variance().sqrt()
    }

    /// Population variance (ddof=0).
    pub fn pop_variance(&self) -> f64 {
        self.var_two_pass(0)
    }

    /// Partial sum over index range [start, end).
    #[pyo3(signature = (start, end))]
    pub fn sum_range(&self, start: usize, end: usize) -> f64 {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let n = data.len();
        let start = start.min(n);
        let end = end.min(n);
        if start >= end { return 0.0; }
        data[start..end].iter().sum()
    }

    /// Reverse element order.
    pub fn reverse(&self) -> Self {
        let flat = self.to_contiguous();
        let mut data: Vec<f64> = flat.flat_f64().to_vec();
        data.reverse();
        self.same_dtype(Self::from_flat(data, self.shape.clone()))
    }

    /// First N elements.
    #[pyo3(signature = (n))]
    pub fn head(&self, n: usize) -> Self {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let take = n.min(data.len());
        self.same_dtype(Self::from_flat(data[..take].to_vec(), vec![take]))
    }

    /// Last N elements.
    #[pyo3(signature = (n))]
    pub fn tail(&self, n: usize) -> Self {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let take = n.min(data.len());
        let start = data.len() - take;
        self.same_dtype(Self::from_flat(data[start..].to_vec(), vec![take]))
    }

    /// Unique elements (sorted, deduplicated). Returns sorted unique values.
    pub fn unique(&self) -> Self {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let n = data.len();
        if n == 0 {
            return self.same_dtype(Self::from_flat(vec![], vec![0]));
        }

        let mut sorted: Vec<f64> = data.to_vec();
        if n >= PAR_THRESHOLD {
            sorted.par_sort_unstable_by_key(|&x| crate::vector::core::f64_to_sortable_u64(x));
        } else {
            sorted.sort_unstable_by_key(|&x| crate::vector::core::f64_to_sortable_u64(x));
        }

        sorted.dedup_by(|a, b| {
            crate::vector::core::f64_to_sortable_u64(*a) == crate::vector::core::f64_to_sortable_u64(*b)
        });

        let len = sorted.len();
        self.same_dtype(Self::from_flat(sorted, vec![len]))
    }

    /// Number of unique elements.
    pub fn nunique(&self) -> usize {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let n = data.len();
        if n == 0 { return 0; }

        let mut sorted: Vec<f64> = data.to_vec();
        if n >= PAR_THRESHOLD {
            sorted.par_sort_unstable_by_key(|&x| crate::vector::core::f64_to_sortable_u64(x));
        } else {
            sorted.sort_unstable_by_key(|&x| crate::vector::core::f64_to_sortable_u64(x));
        }

        sorted.dedup_by(|a, b| {
            crate::vector::core::f64_to_sortable_u64(*a) == crate::vector::core::f64_to_sortable_u64(*b)
        });

        sorted.len()
    }

    /// Count occurrences of each unique value. Returns (values, counts) sorted by value.
    pub fn value_counts(&self) -> PyResult<(Vec<f64>, Vec<usize>)> {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let n = data.len();
        if n == 0 {
            return Ok((vec![], vec![]));
        }

        let mut sorted: Vec<f64> = data.to_vec();
        if n >= PAR_THRESHOLD {
            sorted.par_sort_unstable_by_key(|&x| crate::vector::core::f64_to_sortable_u64(x));
        } else {
            sorted.sort_unstable_by_key(|&x| crate::vector::core::f64_to_sortable_u64(x));
        }

        let mut values = vec![];
        let mut counts = vec![];
        let mut current = sorted[0];
        let mut count = 1usize;
        for i in 1..n {
            if crate::vector::core::f64_to_sortable_u64(sorted[i]) == crate::vector::core::f64_to_sortable_u64(current) {
                count += 1;
            } else {
                values.push(current);
                counts.push(count);
                current = sorted[i];
                count = 1;
            }
        }
        values.push(current);
        counts.push(count);

        Ok((values, counts))
    }

    // â”€â”€ NaN-aware reductions â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    /// Sum ignoring NaN values.
    pub fn nansum(&self) -> f64 {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        data.iter().filter(|x| !x.is_nan()).sum()
    }

    /// Mean ignoring NaN values.
    pub fn nanmean(&self) -> f64 {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let (sum, count) = data.iter().fold((0.0, 0usize), |(s, c), &x| {
            if x.is_nan() { (s, c) } else { (s + x, c + 1) }
        });
        if count == 0 { f64::NAN } else { sum / count as f64 }
    }

    /// Min ignoring NaN values.
    pub fn nanmin(&self) -> f64 {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let mut result = f64::INFINITY;
        for &x in data.iter() {
            if !x.is_nan() && x < result {
                result = x;
            }
        }
        if result == f64::INFINITY { f64::NAN } else { result }
    }

    /// Max ignoring NaN values.
    pub fn nanmax(&self) -> f64 {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let mut result = f64::NEG_INFINITY;
        for &x in data.iter() {
            if !x.is_nan() && x > result {
                result = x;
            }
        }
        if result == f64::NEG_INFINITY { f64::NAN } else { result }
    }

    /// Index of min ignoring NaN values.
    pub fn nanargmin(&self) -> PyResult<usize> {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let mut best_val = f64::INFINITY;
        let mut best_idx = 0;
        let mut found = false;
        for (i, &x) in data.iter().enumerate() {
            if !x.is_nan() && x < best_val {
                best_val = x;
                best_idx = i;
                found = true;
            }
        }
        if !found {
            return Err(pyo3::exceptions::PyValueError::new_err("nanargmin: all NaN values"));
        }
        Ok(best_idx)
    }

    /// Index of max ignoring NaN values.
    pub fn nanargmax(&self) -> PyResult<usize> {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let mut best_val = f64::NEG_INFINITY;
        let mut best_idx = 0;
        let mut found = false;
        for (i, &x) in data.iter().enumerate() {
            if !x.is_nan() && x > best_val {
                best_val = x;
                best_idx = i;
                found = true;
            }
        }
        if !found {
            return Err(pyo3::exceptions::PyValueError::new_err("nanargmax: all NaN values"));
        }
        Ok(best_idx)
    }

    /// Product ignoring NaN values.
    pub fn nanprod(&self) -> f64 {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        data.iter().filter(|x| !x.is_nan()).product()
    }

    /// Sample variance ignoring NaN values (ddof=1), like `var`.
    pub fn nanvar(&self) -> f64 {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let valid: Vec<f64> = data.iter().copied().filter(|x| !x.is_nan()).collect();
        let n = valid.len();
        if n < 2 { return f64::NAN; }
        let mean = valid.iter().sum::<f64>() / n as f64;
        valid.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64
    }

    /// Sample standard deviation ignoring NaN values (ddof=1), like `std`.
    pub fn nanstd(&self) -> f64 {
        self.nanvar().sqrt()
    }

    // â”€â”€ Common 1D operations â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    /// Peak-to-peak (max - min).
    pub fn ptp(&self) -> PyResult<f64> {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        if data.is_empty() { return Err(empty_reduction("ptp")); }
        if data.iter().any(|x| x.is_nan()) { return Ok(f64::NAN); }
        let mut lo = data[0];
        let mut hi = data[0];
        for &x in &data[1..] {
            if x < lo { lo = x; }
            if x > hi { hi = x; }
        }
        Ok(hi - lo)
    }

    /// Flat indices of the non-zero elements, as a `VectorInt`.
    pub fn nonzero(&self) -> VectorInt {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let n = data.len();
        if n == 0 { return VectorInt::new(Vec::new()); }

        VectorInt::new(nonzero_scalar(&data).into_iter().map(|i| i as i64).collect())
    }

    /// Binary search in sorted array. Adaptive: per-query binary search for small q,
    /// sort+merge for large q (cache-friendly sequential scan).
    pub fn searchsorted(&self, values: &Array) -> Vec<usize> {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let v_flat = values.to_contiguous();
        let queries = v_flat.flat_f64();
        let q = queries.len();
        let n = data.len();

        if q == 0 { return vec![]; }
        if n == 0 { return vec![0; q]; }

        // Adaptive: if q * log2(n) < n, binary search wins; otherwise sort+merge
        let log_n = (64 - n.leading_zeros()) as usize; // ceil(log2(n))
        if q * log_n < n {
            // Small q: per-query binary search
            return queries.iter().map(|&v| {
                match data.binary_search_by(|x| x.partial_cmp(&v).unwrap_or(std::cmp::Ordering::Equal)) {
                    Ok(i) | Err(i) => i,
                }
            }).collect();
        }

        // Large q: sort queries + single sequential merge pass
        let mut order: Vec<usize> = (0..q).collect();
        order.sort_unstable_by(|&a, &b| {
            queries[a].partial_cmp(&queries[b]).unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut results = vec![0usize; q];
        let mut cursor = 0usize;
        for &qi in &order {
            let val = queries[qi];
            while cursor < n && data[cursor] < val {
                cursor += 1;
            }
            results[qi] = cursor;
        }
        results
    }
}

// â”€â”€ nonzero helpers (free functions, not PyO3 methods) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

fn nonzero_scalar(data: &[f64]) -> Vec<usize> {
    let n = data.len();
    let nwords = n.div_ceil(64);
    let mut masks = Vec::with_capacity(nwords);
    let mut total = 0usize;
    for chunk in data.chunks(64) {
        let mut m: u64 = 0;
        for (i, &x) in chunk.iter().enumerate() {
            m |= ((x != 0.0) as u64) << i;
        }
        total += m.count_ones() as usize;
        masks.push(m);
    }

    let mut out = Vec::with_capacity(total);
    for (chunk_idx, &m) in masks.iter().enumerate() {
        let base = chunk_idx * 64;
        let mut bits = m;
        while bits != 0 {
            let tz = bits.trailing_zeros();
            out.push(base + tz as usize);
            bits &= bits - 1;
        }
    }
    out
}

// â”€â”€ Module-level Functional API â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

#[pyfunction]
pub fn arange(start: f64, stop: f64, step: f64) -> PyResult<Array> {
    Array::arange(start, stop, step)
}

#[pyfunction(name = "range")]
pub fn array_range(start: f64, stop: f64, step: f64) -> PyResult<Array> {
    Array::arange(start, stop, step)
}

/// Create a new Array of zeros of the given shape.
///
/// Example:
///     >>> ra.zeros(3)
///     Array([0.0, 0.0, 0.0])
///     >>> ra.zeros(2, 3)
///     Array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
#[pyfunction(signature = (*shape))]
pub fn zeros(shape: Vec<usize>) -> PyResult<Array> {
    if shape.is_empty() {
        return Err(pyo3::exceptions::PyTypeError::new_err("zeros() needs a shape"));
    }
    let n = crate::alloc::checked_len(&shape)?;
    crate::alloc::check_fits::<f64>(n)?;
    Ok(Array::zeros_internal(&shape))
}

/// Create a new Array of ones of the given shape.
///
/// Example:
///     >>> ra.ones(3)
///     Array([1.0, 1.0, 1.0])
///     >>> ra.ones(2, 2)
///     Array([[1.0, 1.0], [1.0, 1.0]])
#[pyfunction(signature = (*shape))]
pub fn ones(shape: Vec<usize>) -> PyResult<Array> {
    if shape.is_empty() {
        return Err(pyo3::exceptions::PyTypeError::new_err("ones() needs a shape"));
    }
    let n = crate::alloc::checked_len(&shape)?;
    crate::alloc::check_fits::<f64>(n)?;
    Ok(Array::ones_internal(&shape))
}

/// Put 1-D and 2-D Arrays (or Vectors) side by side as one matrix.
///
/// A 1-D input becomes one column. All inputs need the same number of rows.
/// The result is float32 only when every input is float32.
///
/// Example:
///     >>> ra.column_stack([ra.ones(2), ra.Array([[1, 2], [3, 4]])])
///     Array([[1.0, 1.0, 2.0], [1.0, 3.0, 4.0]])
#[pyfunction]
pub fn column_stack(py: Python<'_>, arrays: Vec<Bound<'_, PyAny>>) -> PyResult<Array> {
    let invalid = |m: String| pyo3::exceptions::PyValueError::new_err(m);
    let mut parts: Vec<Array> = Vec::with_capacity(arrays.len());
    for item in &arrays {
        if let Ok(a) = item.extract::<PyRef<Array>>() {
            parts.push(a.to_contiguous());
        } else if let Ok(v) = item.extract::<PyRef<Vector>>() {
            let values = v.with_slice(|s| s.to_vec());
            let n = values.len();
            parts.push(Array::from_flat(values, vec![n]));
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "column_stack takes a list of Arrays or Vectors",
            ));
        }
    }
    if parts.is_empty() {
        return Err(invalid("column_stack needs at least one array".into()));
    }
    if let Some(a) = parts.iter().find(|a| a.ndim() != 1 && a.ndim() != 2) {
        return Err(invalid(format!("column_stack takes 1-D or 2-D arrays, got {}-D", a.ndim())));
    }
    let rows = parts[0].shape[0];
    if let Some(a) = parts.iter().find(|a| a.shape[0] != rows) {
        return Err(invalid(format!(
            "column_stack: row counts differ ({rows} and {})", a.shape[0])));
    }
    let widths: Vec<usize> = parts.iter().map(|a| a.shape.get(1).copied().unwrap_or(1)).collect();
    let cols: usize = widths.iter().sum();
    let n = crate::alloc::checked_len(&[rows, cols])?;
    crate::alloc::check_fits::<f64>(n)?;
    let single = parts.iter().all(|a| a.is_f32());

    let out = py.allow_threads(|| {
        let mut out = vec![0.0_f64; n];
        let mut start = 0;
        for (part, &width) in parts.iter().zip(&widths) {
            let values = part.flat_f64();
            if rows > 0 && width > 0 {
                out.par_chunks_mut(cols)
                    .zip(values.par_chunks(width))
                    .with_min_len(1024)
                    .for_each(|(row, from)| row[start..start + width].copy_from_slice(from));
            }
            start += width;
        }
        out
    });
    Ok(if single {
        Array::from_flat_f32(out.iter().map(|&x| x as f32).collect(), vec![rows, cols])
    } else {
        Array::from_flat(out, vec![rows, cols])
    })
}

/// Create a new Array with samples from the standard normal distribution.
///
/// Example:
///     >>> ra.randn(100, 100) # Create 100x100 weight matrix
#[pyfunction(signature = (*shape, seed = None))]
pub fn randn(shape: Vec<usize>, seed: Option<u64>) -> PyResult<Array> {
    Array::randn(shape, seed)
}

#[pyfunction(signature = (*shape, seed = None))]
pub fn rand_uniform(shape: Vec<usize>, seed: Option<u64>) -> PyResult<Array> {
    Array::rand_uniform(shape, seed)
}

#[pyfunction(name = "rand", signature = (*shape, seed = None))]
pub fn array_rand(shape: Vec<usize>, seed: Option<u64>) -> PyResult<Array> {
    Array::rand_uniform(shape, seed)
}

#[pyfunction]
pub fn rand_seeded(shape: Vec<usize>, seed: u64) -> PyResult<Array> {
    Array::rand_seeded(shape, seed)
}

#[pyfunction]
pub fn randn_seeded(shape: Vec<usize>, seed: u64) -> PyResult<Array> {
    Array::randn_seeded(shape, seed)
}

#[pyfunction(signature = (low, high, *shape, seed = None))]
pub fn uniform(low: f64, high: f64, shape: Vec<usize>, seed: Option<u64>) -> PyResult<Array> {
    Array::uniform(low, high, shape, seed)
}

#[pyfunction(signature = (loc, scale, *shape, seed = None))]
pub fn normal(loc: f64, scale: f64, shape: Vec<usize>, seed: Option<u64>) -> PyResult<Array> {
    Array::normal(loc, scale, shape, seed)
}

macro_rules! binary_elem_op {
    ($out:expr, $a:expr, $b:expr, $n:expr, $t:ty, $op:tt) => {{
        if $n >= crate::vector::kernels::PAR_THRESHOLD {
            let chunk_size = ($n / (rayon::current_num_threads() * 4)).max(4096);
            $out.par_chunks_mut(chunk_size)
                .zip($a.par_chunks(chunk_size))
                .zip($b.par_chunks(chunk_size))
                .for_each(|((d, a), b): ((&mut [$t], &[$t]), &[$t])| {
                    let len = d.len();
                    let p_d: *mut $t = d.as_mut_ptr();
                    let p_a: *const $t = a.as_ptr();
                    let p_b: *const $t = b.as_ptr();
                    let mut i = 0;
                    while i + 8 <= len {
                        unsafe {
                            *p_d.add(i) = *p_a.add(i) $op *p_b.add(i);
                            *p_d.add(i + 1) = *p_a.add(i + 1) $op *p_b.add(i + 1);
                            *p_d.add(i + 2) = *p_a.add(i + 2) $op *p_b.add(i + 2);
                            *p_d.add(i + 3) = *p_a.add(i + 3) $op *p_b.add(i + 3);
                            *p_d.add(i + 4) = *p_a.add(i + 4) $op *p_b.add(i + 4);
                            *p_d.add(i + 5) = *p_a.add(i + 5) $op *p_b.add(i + 5);
                            *p_d.add(i + 6) = *p_a.add(i + 6) $op *p_b.add(i + 6);
                            *p_d.add(i + 7) = *p_a.add(i + 7) $op *p_b.add(i + 7);
                        }
                        i += 8;
                    }
                    while i < len {
                        unsafe {
                            *p_d.add(i) = *p_a.add(i) $op *p_b.add(i);
                        }
                        i += 1;
                    }
                });
        } else {
            let p_d: *mut $t = $out.as_mut_ptr();
            let p_a: *const $t = $a.as_ptr();
            let p_b: *const $t = $b.as_ptr();
            let mut i = 0;
            while i + 8 <= $n {
                unsafe {
                    *p_d.add(i) = *p_a.add(i) $op *p_b.add(i);
                    *p_d.add(i + 1) = *p_a.add(i + 1) $op *p_b.add(i + 1);
                    *p_d.add(i + 2) = *p_a.add(i + 2) $op *p_b.add(i + 2);
                    *p_d.add(i + 3) = *p_a.add(i + 3) $op *p_b.add(i + 3);
                    *p_d.add(i + 4) = *p_a.add(i + 4) $op *p_b.add(i + 4);
                    *p_d.add(i + 5) = *p_a.add(i + 5) $op *p_b.add(i + 5);
                    *p_d.add(i + 6) = *p_a.add(i + 6) $op *p_b.add(i + 6);
                    *p_d.add(i + 7) = *p_a.add(i + 7) $op *p_b.add(i + 7);
                }
                i += 8;
            }
            while i < $n {
                unsafe {
                    *p_d.add(i) = *p_a.add(i) $op *p_b.add(i);
                }
                i += 1;
            }
        }
    }};
}

// â”€â”€ Internal non-pymethods â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

/// Element-wise op for a one-row result, where each operand holds either `n`
/// values or a single value that repeats. Splits the row itself across threads
/// (the 2-D tier only splits between rows) and allocates just the output.
fn broadcast_row<T: Copy + Send + Sync>(
    a: &[T],
    b: &[T],
    n: usize,
    f: impl Fn(T, T) -> T + Sync + Send,
) -> Vec<T> {
    if n < crate::vector::kernels::PAR_THRESHOLD {
        match (a.len() == n, b.len() == n) {
            (true, true) => a.iter().zip(b).map(|(&x, &y)| f(x, y)).collect(),
            (true, false) => a.iter().map(|&x| f(x, b[0])).collect(),
            _ => b.iter().map(|&y| f(a[0], y)).collect(),
        }
    } else {
        match (a.len() == n, b.len() == n) {
            (true, true) => a.par_iter().zip(b.par_iter()).map(|(&x, &y)| f(x, y)).collect(),
            (true, false) => a.par_iter().map(|&x| f(x, b[0])).collect(),
            _ => b.par_iter().map(|&y| f(a[0], y)).collect(),
        }
    }
}

impl Array {
    pub(crate) fn broadcast_op(
        &self,
        other: &Array,
        f: impl Fn(f64, f64) -> f64 + Sync + Send + Copy,
        _op: &str,
    ) -> PyResult<Self> {
        let res_shape = Array::broadcast_shapes(&self.shape, &other.shape)?;
        let is_both_f32 = self.is_f32() && other.is_f32();

        if is_both_f32 {
            let s_contig = self.to_contiguous();
            let o_contig = other.to_contiguous();
            let s_data = s_contig.data_f32();
            let o_data = o_contig.data_f32();

            // Tier 1: Identical Shapes
            if self.shape == other.shape {
                let n = s_data.len();
                let mut out: Vec<f32> = Vec::with_capacity(n);
                unsafe { out.set_len(n); }
                match _op {
                    "+" => binary_elem_op!(out, s_data, o_data, n, f32, +),
                    "-" => binary_elem_op!(out, s_data, o_data, n, f32, -),
                    "*" => binary_elem_op!(out, s_data, o_data, n, f32, *),
                    "/" => binary_elem_op!(out, s_data, o_data, n, f32, /),
                    _ => {
                        zip_kernel_f32(s_data, o_data, &mut out, |a, b| f(a as f64, b as f64) as f32);
                    }
                }
                return Ok(Self::from_flat_f32(out, self.shape.clone()));
            }

            // Tier 2: 2D Broadcasting
            if self.ndim() <= 2 && other.ndim() <= 2 {
                fn get_rc(s: &[usize]) -> (usize, usize) {
                    match s.len() {
                        0 => (1, 1),
                        1 => (1, s[0]),
                        _ => (s[0], s[1]),
                    }
                }
                let (r1, c1) = get_rc(&self.shape);
                let (r2, c2) = get_rc(&other.shape);
                // A 1-D result is one row, the same way get_rc reads the operands.
                let (rout, cout) = get_rc(&res_shape);
                let total = rout * cout;
                if total == 0 {
                    return Ok(Self::from_flat_f32(Vec::new(), res_shape));
                }
                if rout == 1 {
                    let out = broadcast_row(s_data, o_data, total, |a: f32, b: f32| f(a as f64, b as f64) as f32);
                    return Ok(Self::from_flat_f32(out, res_shape));
                }

                let d1 = &s_data;
                let d2 = &o_data;

                let mut out: Vec<f32> = Vec::with_capacity(total);
                unsafe { out.set_len(total); }
                if total >= crate::vector::kernels::PAR_THRESHOLD {
                    out.par_chunks_exact_mut(cout)
                        .enumerate()
                        .for_each(|(i, out_row)| {
                            let row1_idx = if r1 == 1 { 0 } else { i * c1 };
                            let row2_idx = if r2 == 1 { 0 } else { i * c2 };
                            if c1 == cout && c2 == cout {
                                let r1_slice = &d1[row1_idx..row1_idx + cout];
                                let r2_slice = &d2[row2_idx..row2_idx + cout];
                                for j in 0..cout {
                                    out_row[j] = f(r1_slice[j] as f64, r2_slice[j] as f64) as f32;
                                }
                            } else if c1 == 1 && c2 == cout {
                                let v1 = d1[row1_idx] as f64;
                                let r2_slice = &d2[row2_idx..row2_idx + cout];
                                for j in 0..cout {
                                    out_row[j] = f(v1, r2_slice[j] as f64) as f32;
                                }
                            } else if c1 == cout && c2 == 1 {
                                let r1_slice = &d1[row1_idx..row1_idx + cout];
                                let v2 = d2[row2_idx] as f64;
                                for j in 0..cout {
                                    out_row[j] = f(r1_slice[j] as f64, v2) as f32;
                                }
                            } else {
                                for j in 0..cout {
                                    let v1 = d1[row1_idx + if c1 == 1 { 0 } else { j }];
                                    let v2 = d2[row2_idx + if c2 == 1 { 0 } else { j }];
                                    out_row[j] = f(v1 as f64, v2 as f64) as f32;
                                }
                            }
                        });
                } else {
                    for (i, out_row) in out.chunks_exact_mut(cout).enumerate() {
                        let row1_idx = if r1 == 1 { 0 } else { i * c1 };
                        let row2_idx = if r2 == 1 { 0 } else { i * c2 };
                        if c1 == cout && c2 == cout {
                            let r1_slice = &d1[row1_idx..row1_idx + cout];
                            let r2_slice = &d2[row2_idx..row2_idx + cout];
                            for j in 0..cout {
                                out_row[j] = f(r1_slice[j] as f64, r2_slice[j] as f64) as f32;
                            }
                        } else if c1 == 1 && c2 == cout {
                            let v1 = d1[row1_idx] as f64;
                            let r2_slice = &d2[row2_idx..row2_idx + cout];
                            for j in 0..cout {
                                out_row[j] = f(v1, r2_slice[j] as f64) as f32;
                            }
                        } else if c1 == cout && c2 == 1 {
                            let r1_slice = &d1[row1_idx..row1_idx + cout];
                            let v2 = d2[row2_idx] as f64;
                            for j in 0..cout {
                                out_row[j] = f(r1_slice[j] as f64, v2) as f32;
                            }
                        } else {
                            for j in 0..cout {
                                let v1 = d1[row1_idx + if c1 == 1 { 0 } else { j }];
                                let v2 = d2[row2_idx + if c2 == 1 { 0 } else { j }];
                                out_row[j] = f(v1 as f64, v2 as f64) as f32;
                            }
                        }
                    }
                }
                return Ok(Self::from_flat_f32(out, res_shape));
            }

            // Tier 3: General ND
            let n: usize = res_shape.iter().product();
            let res_strides = Array::compute_strides(&res_shape);
            let s1 = &self.shape;
            let s2 = &other.shape;
            let st1 = &self.strides;
            let st2 = &other.strides;
            let res_ndim = res_shape.len();
            let off1 = self.offset as isize;
            let off2 = other.offset as isize;

            let compute_element = |i: usize| -> f32 {
                let mut idx1 = off1;
                let mut idx2 = off2;
                let mut rem = i;
                for d in 0..res_ndim {
                    let res_stride_d = res_strides[d] as usize;
                    let coord = rem / res_stride_d;
                    rem %= res_stride_d;
                    if d >= res_ndim - s1.len() {
                        let s_d = d - (res_ndim - s1.len());
                        if s1[s_d] > 1 {
                            idx1 += coord as isize * st1[s_d];
                        }
                    }
                    if d >= res_ndim - s2.len() {
                        let s_d = d - (res_ndim - s2.len());
                        if s2[s_d] > 1 {
                            idx2 += coord as isize * st2[s_d];
                        }
                    }
                }
                f(self.get_f32_flat(idx1 as usize) as f64, other.get_f32_flat(idx2 as usize) as f64) as f32
            };

            let out_data: Vec<f32> = if n >= PAR_THRESHOLD {
                (0..n).into_par_iter().map(compute_element).collect()
            } else {
                (0..n).map(compute_element).collect()
            };
            return Ok(Self::from_flat_f32(out_data, res_shape));
        }

        // f64 path or mixed f32/f64 (promoted to f64).
        // data() panics on f32 storage, which aborts the whole interpreter under
        // panic="abort" â€” so promote any f32 operand to owned f64 storage first.
        let s_contig = self.to_contiguous();
        let o_contig = other.to_contiguous();
        let s_buf: Vec<f64>;
        let o_buf: Vec<f64>;
        let s_data: &[f64] = if s_contig.is_f32() {
            s_buf = s_contig.data_f32().iter().map(|&x| x as f64).collect();
            &s_buf
        } else {
            s_contig.data()
        };
        let o_data: &[f64] = if o_contig.is_f32() {
            o_buf = o_contig.data_f32().iter().map(|&x| x as f64).collect();
            &o_buf
        } else {
            o_contig.data()
        };

        // Tier 1: Identical Shapes (Hot Path)
        if self.shape == other.shape {
            let n = s_data.len();
            let mut out: Vec<f64> = Vec::with_capacity(n);
            unsafe { out.set_len(n); }
            match _op {
                "+" => binary_elem_op!(out, s_data, o_data, n, f64, +),
                "-" => binary_elem_op!(out, s_data, o_data, n, f64, -),
                "*" => binary_elem_op!(out, s_data, o_data, n, f64, *),
                "/" => binary_elem_op!(out, s_data, o_data, n, f64, /),
                _ => {
                    zip_kernel(s_data, o_data, &mut out, f);
                }
            }
            return Ok(Self::from_flat(out, self.shape.clone()));
        }

        // Tier 2: 2D Broadcasting Fast-Path (Parallelized)
        if self.ndim() <= 2 && other.ndim() <= 2 {
            fn get_rc(s: &[usize]) -> (usize, usize) {
                match s.len() {
                    0 => (1, 1),
                    1 => (1, s[0]), // [N] -> [1, N]
                    _ => (s[0], s[1]),
                }
            }
            let (r1, c1) = get_rc(&self.shape);
            let (r2, c2) = get_rc(&other.shape);
            // A 1-D result is one row, the same way get_rc reads the operands.
            let (rout, cout) = get_rc(&res_shape);

            let d1 = &s_data;
            let d2 = &o_data;
            let total = rout * cout;
            if total == 0 {
                return Ok(Self::from_flat(Vec::new(), res_shape));
            }
            if rout == 1 {
                return Ok(Self::from_flat(broadcast_row(s_data, o_data, total, f), res_shape));
            }

            let mut out: Vec<f64> = Vec::with_capacity(total);
            unsafe { out.set_len(total); }
            if total >= crate::vector::kernels::PAR_THRESHOLD {
                out.par_chunks_exact_mut(cout)
                    .enumerate()
                    .for_each(|(i, out_row)| {
                        let row1_idx = if r1 == 1 { 0 } else { i * c1 };
                        let row2_idx = if r2 == 1 { 0 } else { i * c2 };
                        if c1 == cout && c2 == cout {
                            let r1_slice = &d1[row1_idx..row1_idx + cout];
                            let r2_slice = &d2[row2_idx..row2_idx + cout];
                            for j in 0..cout {
                                out_row[j] = f(r1_slice[j], r2_slice[j]);
                            }
                        } else if c1 == 1 && c2 == cout {
                            let v1 = d1[row1_idx];
                            let r2_slice = &d2[row2_idx..row2_idx + cout];
                            for j in 0..cout {
                                out_row[j] = f(v1, r2_slice[j]);
                            }
                        } else if c1 == cout && c2 == 1 {
                            let r1_slice = &d1[row1_idx..row1_idx + cout];
                            let v2 = d2[row2_idx];
                            for j in 0..cout {
                                out_row[j] = f(r1_slice[j], v2);
                            }
                        } else {
                            for j in 0..cout {
                                let v1 = d1[row1_idx + if c1 == 1 { 0 } else { j }];
                                let v2 = d2[row2_idx + if c2 == 1 { 0 } else { j }];
                                out_row[j] = f(v1, v2);
                            }
                        }
                    });
            } else {
                for (i, out_row) in out.chunks_exact_mut(cout).enumerate() {
                    let row1_idx = if r1 == 1 { 0 } else { i * c1 };
                    let row2_idx = if r2 == 1 { 0 } else { i * c2 };
                    if c1 == cout && c2 == cout {
                        let r1_slice = &d1[row1_idx..row1_idx + cout];
                        let r2_slice = &d2[row2_idx..row2_idx + cout];
                        for j in 0..cout {
                            out_row[j] = f(r1_slice[j], r2_slice[j]);
                        }
                    } else if c1 == 1 && c2 == cout {
                        let v1 = d1[row1_idx];
                        let r2_slice = &d2[row2_idx..row2_idx + cout];
                        for j in 0..cout {
                            out_row[j] = f(v1, r2_slice[j]);
                        }
                    } else if c1 == cout && c2 == 1 {
                        let r1_slice = &d1[row1_idx..row1_idx + cout];
                        let v2 = d2[row2_idx];
                        for j in 0..cout {
                            out_row[j] = f(r1_slice[j], v2);
                        }
                    } else {
                        for j in 0..cout {
                            let v1 = d1[row1_idx + if c1 == 1 { 0 } else { j }];
                            let v2 = d2[row2_idx + if c2 == 1 { 0 } else { j }];
                            out_row[j] = f(v1, v2);
                        }
                    }
                }
            }
            return Ok(Self::from_flat(out, res_shape));
        }

        // Tier 3: General N-D Broadcasting (Stride-Aware, Parallelized)
        let n: usize = res_shape.iter().product();
        let res_strides = Array::compute_strides(&res_shape);
        let s1 = &self.shape;
        let s2 = &other.shape;
        let st1 = &self.strides;
        let st2 = &other.strides;
        let res_ndim = res_shape.len();
        let off1 = self.offset as isize;
        let off2 = other.offset as isize;

        let compute_element = |i: usize| -> f64 {
            let mut idx1 = off1;
            let mut idx2 = off2;
            let mut rem = i;
            for d in 0..res_ndim {
                let res_stride_d = res_strides[d] as usize;
                let coord = rem / res_stride_d;
                rem %= res_stride_d;
                if d >= res_ndim - s1.len() {
                    let s_d = d - (res_ndim - s1.len());
                    if s1[s_d] > 1 {
                        idx1 += coord as isize * st1[s_d];
                    }
                }
                if d >= res_ndim - s2.len() {
                    let s_d = d - (res_ndim - s2.len());
                    if s2[s_d] > 1 {
                        idx2 += coord as isize * st2[s_d];
                    }
                }
            }
            f(self.get_f64_flat(idx1 as usize), other.get_f64_flat(idx2 as usize))
        };

        let out_data: Vec<f64> = if n >= PAR_THRESHOLD {
            (0..n).into_par_iter().map(compute_element).collect()
        } else {
            (0..n).map(compute_element).collect()
        };

        Ok(Self::from_flat(out_data, res_shape))
    }

    /// Broadcasting comparison: returns Array of 0.0/1.0 values.
    pub(crate) fn broadcast_cmp(
        &self,
        other: &Array,
        f: impl Fn(f64, f64) -> bool + Sync + Send + Copy,
        _op: &str,
    ) -> PyResult<Self> {
        self.broadcast_op(other, |a, b| if f(a, b) { 1.0 } else { 0.0 }, _op)
    }

    fn broadcast_vector(
        &self,
        v: &Vector,
        f: impl Fn(f64, f64) -> f64 + Sync + Send + Copy,
    ) -> PyResult<Self> {
        if self.ndim() < 2 || v.len_internal() != self.ncols() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Vector broadcast len mismatch",
            ));
        }
        let (r, c) = (self.nrows(), self.ncols());
        let contig = self.to_contiguous();
        let sd = contig.flat_f64();
        let n = r * c;
        let data: Vec<f64> = v.with_slice(|vs| {
            if n >= PAR_THRESHOLD {
                (0..n)
                    .into_par_iter()
                    .map(|k| f(sd[k], vs[k % c]))
                    .collect()
            } else {
                (0..n).map(|k| f(sd[k], vs[k % c])).collect()
            }
        });
        Ok(Self::from_flat(data, vec![r, c]))
    }

    /// Shared body of `+=`, `-=`, `*=` and `/=`. An Array right-hand side (including the array
    /// itself, as in `a += a`) is read before `self` is borrowed mutably; scalars, Vectors and
    /// Vector32 go through `inplace_scalar_op`.
    fn inplace_dispatch<'py>(
        slf: &Bound<'py, Self>,
        rhs: &Bound<'py, PyAny>,
        f: impl Fn(f64, f64) -> f64 + Sync + Send + Copy,
        op: &str,
    ) -> PyResult<()> {
        if let Ok(other) = rhs.extract::<PyRef<Array>>() {
            let other_arr = other.clone();
            drop(other);
            let py = rhs.py();
            let mut me = slf.try_borrow_mut()?;
            let res_shape = Array::broadcast_shapes(&me.shape, &other_arr.shape)?;
            if res_shape != me.shape {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "non-broadcastable output operand with shape {:?} doesn't match the broadcast shape {:?}",
                    me.shape, res_shape
                )));
            }
            let this = me.clone();
            let mut res = py.allow_threads(move || this.broadcast_op(&other_arr, f, op))?;
            // In-place keeps the left operand's dtype (float32 += float64 stays float32).
            if me.is_f32() && !res.is_f32() {
                res = res.to_f32()?;
            }
            *me = res;
            return Ok(());
        }
        slf.try_borrow_mut()?.inplace_scalar_op(rhs, f)
    }

    fn inplace_scalar_op<'py>(
        &mut self,
        rhs: &Bound<'py, PyAny>,
        f: impl Fn(f64, f64) -> f64,
    ) -> PyResult<()> {
        if let Ok(s) = rhs.extract::<f64>() {
            self.make_owned();
            let n = self.len();
            match &mut self.storage {
                crate::array::core::ArrayStorage::Inline(d, _) => {
                    for i in 0..n {
                        d[i] = f(d[i], s);
                    }
                }
                crate::array::core::ArrayStorage::Heap(arc) => {
                    let v = std::sync::Arc::get_mut(arc).unwrap();
                    for x in v.iter_mut() {
                        *x = f(*x, s);
                    }
                }
                crate::array::core::ArrayStorage::InlineF32(d, _) => {
                    for i in 0..n {
                        d[i] = f(d[i] as f64, s) as f32;
                    }
                }
                crate::array::core::ArrayStorage::HeapF32(arc) => {
                    let v = std::sync::Arc::get_mut(arc).unwrap();
                    for x in v.iter_mut() {
                        *x = f(*x as f64, s) as f32;
                    }
                }
            }
            return Ok(());
        }
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            if v.len_internal() != self.ncols() {
                return Err(pyo3::exceptions::PyValueError::new_err("Len mismatch"));
            }
            self.make_owned();
            let (r, c) = (self.nrows(), self.ncols());
            v.with_slice(|vs| match &mut self.storage {
                crate::array::core::ArrayStorage::Inline(d, _) => {
                    for i in 0..r {
                        for j in 0..c {
                            d[i * c + j] = f(d[i * c + j], vs[j]);
                        }
                    }
                }
                crate::array::core::ArrayStorage::Heap(arc) => {
                    let data = std::sync::Arc::get_mut(arc).unwrap();
                    for i in 0..r {
                        for j in 0..c {
                            data[i * c + j] = f(data[i * c + j], vs[j]);
                        }
                    }
                }
                crate::array::core::ArrayStorage::InlineF32(d, _) => {
                    for i in 0..r {
                        for j in 0..c {
                            d[i * c + j] = f(d[i * c + j] as f64, vs[j]) as f32;
                        }
                    }
                }
                crate::array::core::ArrayStorage::HeapF32(arc) => {
                    let data = std::sync::Arc::get_mut(arc).unwrap();
                    for i in 0..r {
                        for j in 0..c {
                            data[i * c + j] = f(data[i * c + j] as f64, vs[j]) as f32;
                        }
                    }
                }
            });
            return Ok(());
        }
        if let Ok(v32) = rhs.extract::<PyRef<crate::vector::Vector32>>() {
            if v32.len_internal() != self.ncols() {
                return Err(pyo3::exceptions::PyValueError::new_err("Len mismatch"));
            }
            self.make_owned();
            let (r, c) = (self.nrows(), self.ncols());
            v32.with_slice(|vs| match &mut self.storage {
                crate::array::core::ArrayStorage::InlineF32(d, _) => {
                    for i in 0..r {
                        for j in 0..c {
                            d[i * c + j] = f(d[i * c + j] as f64, vs[j] as f64) as f32;
                        }
                    }
                }
                crate::array::core::ArrayStorage::HeapF32(arc) => {
                    let data = std::sync::Arc::get_mut(arc).unwrap();
                    for i in 0..r {
                        for j in 0..c {
                            data[i * c + j] = f(data[i * c + j] as f64, vs[j] as f64) as f32;
                        }
                    }
                }
                crate::array::core::ArrayStorage::Inline(d, _) => {
                    for i in 0..r {
                        for j in 0..c {
                            d[i * c + j] = f(d[i * c + j], vs[j] as f64);
                        }
                    }
                }
                crate::array::core::ArrayStorage::Heap(arc) => {
                    let data = std::sync::Arc::get_mut(arc).unwrap();
                    for i in 0..r {
                        for j in 0..c {
                            data[i * c + j] = f(data[i * c + j], vs[j] as f64);
                        }
                    }
                }
            });
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "Expected float, Vector, or Vector32",
        ))
    }

    pub fn matmul_array(&self, other: &Array) -> PyResult<Array> {
        // Promote 1D inputs to 2D and recurse
        let nd1 = self.ndim();
        let nd2 = other.ndim();
        if nd1 < 2 || nd2 < 2 {
            let s2d = if nd1 == 0 {
                self.reshape(vec![1, 1])?
            } else if nd1 == 1 {
                self.reshape(vec![1, self.shape[0] as isize])?
            } else {
                self.clone()
            };
            let o2d = if nd2 == 0 {
                other.reshape(vec![1, 1])?
            } else if nd2 == 1 {
                other.reshape(vec![other.shape[0] as isize, 1])?
            } else {
                other.clone()
            };
            let res = s2d.matmul_array(&o2d)?;
            // Squeeze back to original rank: (1D @ 2D) -> (m,), (2D @ 1D) -> (m,)
            if nd1 == 1 && nd2 >= 2 && res.ndim() == 2 && res.shape[0] == 1 {
                return res.reshape(vec![res.shape[1] as isize]);
            }
            if nd2 == 1 && nd1 >= 2 && res.ndim() == 2 && res.shape[1] == 1 {
                return res.reshape(vec![res.shape[0] as isize]);
            }
            return Ok(res);
        }

        // Tiny inner/output dimensions avoid GEMM packing overhead. Keep this
        // path limited to contiguous 2-D operands; strided views use the
        // general implementation below, which materializes them safely.
        if nd1 == 2 && nd2 == 2 {
            let m = self.nrows();
            let k = self.ncols();
            let n = other.ncols();
            crate::alloc::checked_len(&[m, n])?;
            if k != other.nrows() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "matmul dim mismatch: {}x{} @ {}x{}", m, k, other.nrows(), n
                )));
            }

            if k <= 8
                && n <= 8
                && n > 0
                && self.is_contiguous()
                && other.is_contiguous()
                && self.is_f32() == other.is_f32()
            {
                let output_len = m * n;
                const ROWS_PER_BLOCK: usize = 8192;

                if self.is_f32() {
                    let lhs = self.data_f32();
                    let rhs = other.data_f32();
                    let mut out = Vec::<f32>::with_capacity(output_len);

                    if output_len >= PAR_THRESHOLD {
                        out.spare_capacity_mut()[..output_len]
                            .par_chunks_mut(ROWS_PER_BLOCK * n)
                            .enumerate()
                            .for_each(|(block_idx, block)| {
                                let first_row = block_idx * ROWS_PER_BLOCK;
                                for (row_idx, row) in block.chunks_mut(n).enumerate() {
                                    let i = first_row + row_idx;
                                    let a = &lhs[i * k..(i + 1) * k];
                                    // Accumulate output columns together and traverse each RHS row contiguously.
                                    let mut sums = [0.0_f32; 8];
                                    for p in 0..k {
                                        let a_value = a[p];
                                        let rhs_row = &rhs[p * n..(p + 1) * n];
                                        for j in 0..n {
                                            sums[j] += a_value * rhs_row[j];
                                        }
                                    }
                                    for j in 0..n {
                                        row[j].write(sums[j]);
                                    }
                                }
                            });
                    } else {
                        for (i, row) in out.spare_capacity_mut()[..output_len]
                            .chunks_mut(n)
                            .enumerate()
                        {
                            let a = &lhs[i * k..(i + 1) * k];
                            // Accumulate output columns together and traverse each RHS row contiguously.
                            let mut sums = [0.0_f32; 8];
                            for p in 0..k {
                                let a_value = a[p];
                                let rhs_row = &rhs[p * n..(p + 1) * n];
                                for j in 0..n {
                                    sums[j] += a_value * rhs_row[j];
                                }
                            }
                            for j in 0..n {
                                row[j].write(sums[j]);
                            }
                        }
                    }

                    // SAFETY: every slot in 0..output_len was initialized above.
                    // The length is set only after all parallel workers have completed.
                    unsafe { out.set_len(output_len); }
                    return Ok(Self::from_flat_f32(out, vec![m, n]));
                } else {
                    let lhs = self.data();
                    let rhs = other.data();
                    let mut out = Vec::<f64>::with_capacity(output_len);

                    if output_len >= PAR_THRESHOLD {
                        out.spare_capacity_mut()[..output_len]
                            .par_chunks_mut(ROWS_PER_BLOCK * n)
                            .enumerate()
                            .for_each(|(block_idx, block)| {
                                let first_row = block_idx * ROWS_PER_BLOCK;
                                for (row_idx, row) in block.chunks_mut(n).enumerate() {
                                    let i = first_row + row_idx;
                                    let a = &lhs[i * k..(i + 1) * k];
                                    // Accumulate output columns together and traverse each RHS row contiguously.
                                    let mut sums = [0.0_f64; 8];
                                    for p in 0..k {
                                        let a_value = a[p];
                                        let rhs_row = &rhs[p * n..(p + 1) * n];
                                        for j in 0..n {
                                            sums[j] += a_value * rhs_row[j];
                                        }
                                    }
                                    for j in 0..n {
                                        row[j].write(sums[j]);
                                    }
                                }
                            });
                    } else {
                        for (i, row) in out.spare_capacity_mut()[..output_len]
                            .chunks_mut(n)
                            .enumerate()
                        {
                            let a = &lhs[i * k..(i + 1) * k];
                            // Accumulate output columns together and traverse each RHS row contiguously.
                            let mut sums = [0.0_f64; 8];
                            for p in 0..k {
                                let a_value = a[p];
                                let rhs_row = &rhs[p * n..(p + 1) * n];
                                for j in 0..n {
                                    sums[j] += a_value * rhs_row[j];
                                }
                            }
                            for j in 0..n {
                                row[j].write(sums[j]);
                            }
                        }
                    }

                    // SAFETY: every slot in 0..output_len was initialized above.
                    // The length is set only after all parallel workers have completed.
                    unsafe { out.set_len(output_len); }
                    return Ok(Self::from_flat(out, vec![m, n]));
                }
            }
        }

        let is_both_f32 = self.is_f32() && other.is_f32();

        if is_both_f32 {
            // 2D Fast Path using faer gemm (single precision)
            if nd1 == 2 && nd2 == 2 {
                let m = self.nrows();
                let k = self.ncols();
                let n = other.ncols();
                if k != other.nrows() {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "matmul dim mismatch: {}x{} @ {}x{}", m, k, other.nrows(), n
                    )));
                }

                let mut out = vec![0.0_f32; m * n];

                // Same-dtype 2-D views can be passed directly: GEMM accepts
                // arbitrary non-negative input strides and packs them itself.
                if let (Some((a_offset, rsa, csa)), Some((b_offset, rsb, csb))) =
                    (matmul_2d_view_bounds(self), matmul_2d_view_bounds(other))
                {
                    if matches!(&self.storage, ArrayStorage::InlineF32(_, _) | ArrayStorage::HeapF32(_))
                        && matches!(&other.storage, ArrayStorage::InlineF32(_, _) | ArrayStorage::HeapF32(_))
                    {
                        let a_storage = self.storage_slice_f32();
                        let b_storage = other.storage_slice_f32();
                        // SAFETY: the validated maximum addressed element for
                        // each view is strictly below its storage length. The
                        // output is a fresh allocation and cannot alias either input.
                        unsafe {
                            crate::array::gemm::gemm_f32(
                                m, k, n,
                                a_storage.as_ptr().add(a_offset), rsa, csa,
                                b_storage.as_ptr().add(b_offset), rsb, csb,
                                out.as_mut_ptr(), n as isize, 1,
                            );
                        }
                        return Ok(Self::from_flat_f32(out, vec![m, n]));
                    }
                }

                let s_contig = self.to_contiguous();
                let o_contig = other.to_contiguous();
                let rsa = s_contig.strides[0];
                let csa = s_contig.strides[1];
                let rsb = o_contig.strides[0];
                let csb = o_contig.strides[1];
                let s_slice = s_contig.data_f32();
                let o_slice = o_contig.data_f32();

                unsafe {
                    crate::array::gemm::gemm_f32(
                        m,
                        k,
                        n,
                        s_slice.as_ptr(),
                        rsa,
                        csa,
                        o_slice.as_ptr(),
                        rsb,
                        csb,
                        out.as_mut_ptr(),
                        n as isize,
                        1,
                    );
                }
                return Ok(Self::from_flat_f32(out, vec![m, n]));
            }

            // Batch MatMul f32 (Rank 3+)
            let batch_shape1 = if nd1 > 2 { &self.shape[..nd1 - 2] } else { &[] };
            let batch_shape2 = if nd2 > 2 {
                &other.shape[..nd2 - 2]
            } else {
                &[]
            };

            let res_batch = Array::broadcast_shapes(batch_shape1, batch_shape2)?;
            let m = self.shape[nd1 - 2];
            let k = self.shape[nd1 - 1];
            let n = other.shape[nd2 - 1];
            if k != other.shape[nd2 - 2] {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "matmul dim mismatch: inner dimensions {} and {} differ", k, other.shape[nd2 - 2]
                )));
            }

            let mut res_shape = res_batch.clone();
            res_shape.push(m);
            res_shape.push(n);

            let batch_count: usize = res_batch.iter().product();

            let s_contig = self.to_contiguous();
            let o_contig = other.to_contiguous();
            let rsa = s_contig.strides[nd1 - 2];
            let csa = s_contig.strides[nd1 - 1];
            let rsb = o_contig.strides[nd2 - 2];
            let csb = o_contig.strides[nd2 - 1];

            let res_batch_strides = Array::compute_strides(&res_batch);
            let b_st1 = if nd1 > 2 {
                &s_contig.strides[..nd1 - 2]
            } else {
                &[]
            };
            let b_st2 = if nd2 > 2 {
                &o_contig.strides[..nd2 - 2]
            } else {
                &[]
            };

            let out_data = batched_gemm(
                s_contig.data_f32(),
                o_contig.data_f32(),
                batch_count,
                (m, k, n),
                (rsa, csa, rsb, csb),
                |i| batch_offsets(i, &res_batch, &res_batch_strides, batch_shape1, batch_shape2, b_st1, b_st2),
                crate::array::gemm::gemm_f32,
                crate::array::gemm::gemm_f32_st,
            );

            return Ok(Self::from_flat_f32(out_data, res_shape));
        }

        // 2D Fast Path using faer gemm (double precision)
        if nd1 == 2 && nd2 == 2 {
            let m = self.nrows();
            let k = self.ncols();
            let n = other.ncols();
            crate::alloc::checked_len(&[m, n])?;
            if k != other.nrows() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "matmul dim mismatch: {}x{} @ {}x{}", m, k, other.nrows(), n
                )));
            }

            let mut out = vec![0.0; m * n];

            // Avoid materializing same-dtype f64 2-D views (notably X.T).
            // Mixed precision continues through the promotion/copy path.
            if !self.is_f32() && !other.is_f32() {
                if let (Some((a_offset, rsa, csa)), Some((b_offset, rsb, csb))) =
                    (matmul_2d_view_bounds(self), matmul_2d_view_bounds(other))
                {
                    if matches!(&self.storage, ArrayStorage::Inline(_, _) | ArrayStorage::Heap(_))
                        && matches!(&other.storage, ArrayStorage::Inline(_, _) | ArrayStorage::Heap(_))
                    {
                        let a_storage = self.storage_slice();
                        let b_storage = other.storage_slice();
                        // SAFETY: the validated maximum addressed element for
                        // each view is strictly below its storage length. The
                        // output is a fresh allocation and cannot alias either input.
                        unsafe {
                            crate::array::gemm::gemm_f64(
                                m, k, n,
                                a_storage.as_ptr().add(a_offset), rsa, csa,
                                b_storage.as_ptr().add(b_offset), rsb, csb,
                                out.as_mut_ptr(), n as isize, 1,
                            );
                        }
                        return Ok(Self::from_flat(out, vec![m, n]));
                    }
                }
            }

            let s_contig = self.to_contiguous();
            let o_contig = other.to_contiguous();
            let rsa = s_contig.strides[0];
            let csa = s_contig.strides[1];
            let rsb = o_contig.strides[0];
            let csb = o_contig.strides[1];
            // data() panics on f32 storage (process abort under panic="abort");
            // mixed f32/f64 operands are promoted to owned f64 buffers here.
            let s_buf: Vec<f64>;
            let o_buf: Vec<f64>;
            let s_slice: &[f64] = if s_contig.is_f32() {
                s_buf = s_contig.data_f32().iter().map(|&x| x as f64).collect();
                &s_buf
            } else {
                s_contig.data()
            };
            let o_slice: &[f64] = if o_contig.is_f32() {
                o_buf = o_contig.data_f32().iter().map(|&x| x as f64).collect();
                &o_buf
            } else {
                o_contig.data()
            };

            unsafe {
                crate::array::gemm::gemm_f64(
                    m,
                    k,
                    n,
                    s_slice.as_ptr(),
                    rsa,
                    csa,
                    o_slice.as_ptr(),
                    rsb,
                    csb,
                    out.as_mut_ptr(),
                    n as isize,
                    1,
                );
            }
            return Ok(Self::from_flat(out, vec![m, n]));
        }

        // Batch MatMul (Rank 3+)
        let batch_shape1 = if nd1 > 2 { &self.shape[..nd1 - 2] } else { &[] };
        let batch_shape2 = if nd2 > 2 {
            &other.shape[..nd2 - 2]
        } else {
            &[]
        };

        let res_batch = Array::broadcast_shapes(batch_shape1, batch_shape2)?;
        let m = self.shape[nd1 - 2];
        let k = self.shape[nd1 - 1];
        let n = other.shape[nd2 - 1];
        if k != other.shape[nd2 - 2] {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "matmul dim mismatch: inner dimensions {} and {} differ", k, other.shape[nd2 - 2]
            )));
        }

        let mut res_shape = res_batch.clone();
        res_shape.push(m);
        res_shape.push(n);

        let batch_count: usize = res_batch.iter().product();

        let s_contig = self.to_contiguous();
        let o_contig = other.to_contiguous();
        let rsa = s_contig.strides[nd1 - 2];
        let csa = s_contig.strides[nd1 - 1];
        let rsb = o_contig.strides[nd2 - 2];
        let csb = o_contig.strides[nd2 - 1];
        // A float32 operand mixed with a float64 one is widened once; float64 operands are borrowed.
        let s_wide: Option<Vec<f64>> = if s_contig.is_f32() { Some(s_contig.to_vec_f64()) } else { None };
        let o_wide: Option<Vec<f64>> = if o_contig.is_f32() { Some(o_contig.to_vec_f64()) } else { None };
        let s_slice: &[f64] = match &s_wide { Some(v) => v, None => s_contig.data() };
        let o_slice: &[f64] = match &o_wide { Some(v) => v, None => o_contig.data() };

        let res_batch_strides = Array::compute_strides(&res_batch);
        let b_st1 = if nd1 > 2 {
            &s_contig.strides[..nd1 - 2]
        } else {
            &[]
        };
        let b_st2 = if nd2 > 2 {
            &o_contig.strides[..nd2 - 2]
        } else {
            &[]
        };

        let out_data = batched_gemm(
            s_slice,
            o_slice,
            batch_count,
            (m, k, n),
            (rsa, csa, rsb, csb),
            |i| batch_offsets(i, &res_batch, &res_batch_strides, batch_shape1, batch_shape2, b_st1, b_st2),
            crate::array::gemm::gemm_f64,
            crate::array::gemm::gemm_f64_st,
        );

        Ok(Self::from_flat(out_data, res_shape))
    }

    pub fn matmul_vec(&self, v: &Vector) -> Vec<f64> {
        let (r, c) = (self.nrows(), self.ncols());
        let contig = self.to_contiguous();
        let d = contig.flat_f64();
        v.with_slice(|s| {
            (0..r)
                .into_par_iter()
                .map(|i| (0..c).map(|j| d[i * c + j] * s[j]).sum())
                .collect()
        })
    }
}

// â”€â”€ Internal performance kernels (not exposed to Python) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

impl Array {
    /// Fused division backward pass with direct accumulation.
    /// If da_acc or db_acc are provided, results are added directly to them.
    pub fn div_backward_fused(
        &self,
        other: &Array,
        grad: &Array,
        mut da_acc: Option<&mut [f64]>,
        mut db_acc: Option<&mut [f64]>,
    ) -> (Option<Array>, Option<Array>) {
        let n = self.len();

        let a_contig = self.to_contiguous();
        let b_contig = other.to_contiguous();
        let g_contig = grad.to_contiguous();

        let a_data = a_contig.flat_f64();
        let b_data = b_contig.flat_f64();
        let g_data = g_contig.flat_f64();

        if n >= crate::array::core::PAR_THRESHOLD {
            // Parallel fused kernel with True Dual-Buffer Fusion
            if da_acc.is_some() && db_acc.is_some() {
                let da = da_acc.unwrap();
                let db = db_acc.unwrap();
                da.par_iter_mut()
                    .zip(db.par_iter_mut())
                    .zip(
                        a_data
                            .par_iter()
                            .zip(b_data.par_iter().zip(g_data.par_iter())),
                    )
                    .for_each(|((da_out, db_out), (&ai, (&bi, &gi)))| {
                        let r = 1.0 / bi;
                        *da_out += gi * r;
                        *db_out += gi * (-ai * (r * r));
                    });
            } else if let Some(acc) = da_acc {
                acc.par_iter_mut()
                    .zip(b_data.par_iter().zip(g_data.par_iter()))
                    .for_each(|(out, (&bi, &gi))| *out += gi * (1.0 / bi));
            } else if let Some(acc) = db_acc {
                acc.par_iter_mut()
                    .zip(
                        a_data
                            .par_iter()
                            .zip(b_data.par_iter().zip(g_data.par_iter())),
                    )
                    .for_each(|(out, (&ai, (&bi, &gi)))| {
                        let r = 1.0 / bi;
                        *out += gi * (-ai * (r * r));
                    });
            }
        } else {
            // Serial fused kernel
            for i in 0..n {
                let r = 1.0 / b_data[i];
                let gi = g_data[i];
                if let Some(ref mut acc) = da_acc {
                    acc[i] += gi * r;
                }
                if let Some(ref mut acc) = db_acc {
                    acc[i] += gi * (-a_data[i] * (r * r));
                }
            }
        }

        (None, None) // Buffers were accumulated in-place
    }
}

// â”€â”€ Fast SIMD-friendly Unrolled Reduction Helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

/// Block size of the pairwise summation tree's leaves. Inside a block the
/// 8-way unrolled loop chains at most `SUM_BLOCK / 8` additions per
/// accumulator, which bounds that block's rounding error; leaf blocks are
/// merged through a small binary-counter stack (a handful of additions per
/// block), and leaves are combined by an 8-way tree, so the total error
/// grows like O(log8(n)) additions instead of O(n). Leaves are processed
/// iteratively in one function so
/// large slices do not pay one call per block.
const SUM_BLOCK: usize = 128;
const SUM_LEAF: usize = 16_384;

fn fast_sum_f64(s: &[f64]) -> f64 {
    if s.len() <= SUM_LEAF {
        return sum_leaf_f64(s);
    }
    let part = (s.len() + 7) / 8;
    let a = fast_sum_f64(&s[0..part]);
    let b = fast_sum_f64(&s[part..2 * part]);
    let c = fast_sum_f64(&s[2 * part..3 * part]);
    let d = fast_sum_f64(&s[3 * part..4 * part]);
    let e = fast_sum_f64(&s[4 * part..5 * part]);
    let f = fast_sum_f64(&s[5 * part..6 * part]);
    let g = fast_sum_f64(&s[6 * part..7 * part]);
    let h = fast_sum_f64(&s[7 * part..]);
    ((a + b) + (c + d)) + ((e + f) + (g + h))
}

/// Iterative pairwise leaf: sum `SUM_BLOCK`-element blocks (chain <= 16 per
/// accumulator) and merge their partials through a binary counter so each
/// block sum is added to the result at most log2(#blocks) times.
#[inline(always)]
fn sum_leaf_f64(s: &[f64]) -> f64 {
    let mut levels: [f64; 64] = [0.0; 64];
    let mut used: u64 = 0;
    let mut blocks = s.chunks(SUM_BLOCK);
    for block in &mut blocks {
        let mut x = sum_block_f64(block);
        let mut k = 0usize;
        while used & (1u64 << k) != 0 {
            x = levels[k] + x;
            levels[k] = 0.0;
            used &= !(1u64 << k);
            k += 1;
        }
        levels[k] = x;
        used |= 1u64 << k;
    }
    if used == 0 {
        return 0.0;
    }
    // Merge occupied slots low-to-high (each partial added once; empty slots
    // are skipped, so no zero-fill noise).
    let mut total = 0.0;
    let mut u = used;
    while u != 0 {
        let k = u.trailing_zeros() as usize;
        total += levels[k];
        u &= u - 1;
    }
    total
}

#[inline(always)]
fn sum_block_f64(s: &[f64]) -> f64 {
    let mut chunks = s.chunks_exact(8);
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut s4 = 0.0f64;
    let mut s5 = 0.0f64;
    let mut s6 = 0.0f64;
    let mut s7 = 0.0f64;
    for c in &mut chunks {
        s0 += c[0];
        s1 += c[1];
        s2 += c[2];
        s3 += c[3];
        s4 += c[4];
        s5 += c[5];
        s6 += c[6];
        s7 += c[7];
    }
    let mut total = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for &rem in chunks.remainder() {
        total += rem;
    }
    total
}

fn fast_sum_f32(s: &[f32]) -> f64 {
    if s.len() <= SUM_LEAF {
        return sum_leaf_f32(s);
    }
    let part = (s.len() + 7) / 8;
    let a = fast_sum_f32(&s[0..part]);
    let b = fast_sum_f32(&s[part..2 * part]);
    let c = fast_sum_f32(&s[2 * part..3 * part]);
    let d = fast_sum_f32(&s[3 * part..4 * part]);
    let e = fast_sum_f32(&s[4 * part..5 * part]);
    let f = fast_sum_f32(&s[5 * part..6 * part]);
    let g = fast_sum_f32(&s[6 * part..7 * part]);
    let h = fast_sum_f32(&s[7 * part..]);
    ((a + b) + (c + d)) + ((e + f) + (g + h))
}

#[inline(always)]
fn sum_leaf_f32(s: &[f32]) -> f64 {
    let mut levels: [f64; 64] = [0.0; 64];
    let mut used: u64 = 0;
    let mut blocks = s.chunks(SUM_BLOCK);
    for block in &mut blocks {
        let mut x = sum_block_f32(block);
        let mut k = 0usize;
        while used & (1u64 << k) != 0 {
            x = levels[k] + x;
            levels[k] = 0.0;
            used &= !(1u64 << k);
            k += 1;
        }
        levels[k] = x;
        used |= 1u64 << k;
    }
    if used == 0 {
        return 0.0;
    }
    let mut total = 0.0;
    let mut u = used;
    while u != 0 {
        let k = u.trailing_zeros() as usize;
        total += levels[k];
        u &= u - 1;
    }
    total
}

#[inline(always)]
fn sum_block_f32(s: &[f32]) -> f64 {
    let mut chunks = s.chunks_exact(8);
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut s4 = 0.0f64;
    let mut s5 = 0.0f64;
    let mut s6 = 0.0f64;
    let mut s7 = 0.0f64;
    for c in &mut chunks {
        s0 += c[0] as f64;
        s1 += c[1] as f64;
        s2 += c[2] as f64;
        s3 += c[3] as f64;
        s4 += c[4] as f64;
        s5 += c[5] as f64;
        s6 += c[6] as f64;
        s7 += c[7] as f64;
    }
    let mut total = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for &rem in chunks.remainder() {
        total += rem as f64;
    }
    total
}

// â”€â”€ squared-deviation pass for two-pass variance â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
// Mirrors the sum scheme (8-way split above SUM_LEAF, iterative leaf with
// a binary-counter merge) but accumulates (x - mean)^2 instead of x, so
// the error of the deviations sum also grows like O(log8(n)) additions.

fn fast_sq_dev_f64(s: &[f64], mean: f64) -> f64 {
    if s.len() <= SUM_LEAF {
        return sq_dev_leaf_f64(s, mean);
    }
    let part = (s.len() + 7) / 8;
    let a = fast_sq_dev_f64(&s[0..part], mean);
    let b = fast_sq_dev_f64(&s[part..2 * part], mean);
    let c = fast_sq_dev_f64(&s[2 * part..3 * part], mean);
    let d = fast_sq_dev_f64(&s[3 * part..4 * part], mean);
    let e = fast_sq_dev_f64(&s[4 * part..5 * part], mean);
    let f = fast_sq_dev_f64(&s[5 * part..6 * part], mean);
    let g = fast_sq_dev_f64(&s[6 * part..7 * part], mean);
    let h = fast_sq_dev_f64(&s[7 * part..], mean);
    ((a + b) + (c + d)) + ((e + f) + (g + h))
}

fn fast_sq_dev_f32(s: &[f32], mean: f64) -> f64 {
    if s.len() <= SUM_LEAF {
        return sq_dev_leaf_f32(s, mean);
    }
    let part = (s.len() + 7) / 8;
    let a = fast_sq_dev_f32(&s[0..part], mean);
    let b = fast_sq_dev_f32(&s[part..2 * part], mean);
    let c = fast_sq_dev_f32(&s[2 * part..3 * part], mean);
    let d = fast_sq_dev_f32(&s[3 * part..4 * part], mean);
    let e = fast_sq_dev_f32(&s[4 * part..5 * part], mean);
    let f = fast_sq_dev_f32(&s[5 * part..6 * part], mean);
    let g = fast_sq_dev_f32(&s[6 * part..7 * part], mean);
    let h = fast_sq_dev_f32(&s[7 * part..], mean);
    ((a + b) + (c + d)) + ((e + f) + (g + h))
}

#[inline(always)]
fn sq_dev_leaf_f64(s: &[f64], mean: f64) -> f64 {
    let mut levels: [f64; 64] = [0.0; 64];
    let mut used: u64 = 0;
    let mut blocks = s.chunks(SUM_BLOCK);
    for block in &mut blocks {
        let mut x = sq_dev_block_f64(block, mean);
        let mut k = 0usize;
        while used & (1u64 << k) != 0 {
            x = levels[k] + x;
            levels[k] = 0.0;
            used &= !(1u64 << k);
            k += 1;
        }
        levels[k] = x;
        used |= 1u64 << k;
    }
    if used == 0 {
        return 0.0;
    }
    let mut total = 0.0;
    let mut u = used;
    while u != 0 {
        let k = u.trailing_zeros() as usize;
        total += levels[k];
        u &= u - 1;
    }
    total
}

#[inline(always)]
fn sq_dev_leaf_f32(s: &[f32], mean: f64) -> f64 {
    let mut levels: [f64; 64] = [0.0; 64];
    let mut used: u64 = 0;
    let mut blocks = s.chunks(SUM_BLOCK);
    for block in &mut blocks {
        let mut x = sq_dev_block_f32(block, mean);
        let mut k = 0usize;
        while used & (1u64 << k) != 0 {
            x = levels[k] + x;
            levels[k] = 0.0;
            used &= !(1u64 << k);
            k += 1;
        }
        levels[k] = x;
        used |= 1u64 << k;
    }
    if used == 0 {
        return 0.0;
    }
    let mut total = 0.0;
    let mut u = used;
    while u != 0 {
        let k = u.trailing_zeros() as usize;
        total += levels[k];
        u &= u - 1;
    }
    total
}

#[inline(always)]
fn sq_dev_block_f64(s: &[f64], mean: f64) -> f64 {
    let mut chunks = s.chunks_exact(8);
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut s4 = 0.0f64;
    let mut s5 = 0.0f64;
    let mut s6 = 0.0f64;
    let mut s7 = 0.0f64;
    for c in &mut chunks {
        let d0 = c[0] - mean;
        let d1 = c[1] - mean;
        let d2 = c[2] - mean;
        let d3 = c[3] - mean;
        let d4 = c[4] - mean;
        let d5 = c[5] - mean;
        let d6 = c[6] - mean;
        let d7 = c[7] - mean;
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
        s4 += d4 * d4;
        s5 += d5 * d5;
        s6 += d6 * d6;
        s7 += d7 * d7;
    }
    let mut total = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for &rem in chunks.remainder() {
        let d = rem - mean;
        total += d * d;
    }
    total
}

#[inline(always)]
fn sq_dev_block_f32(s: &[f32], mean: f64) -> f64 {
    let mut chunks = s.chunks_exact(8);
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut s4 = 0.0f64;
    let mut s5 = 0.0f64;
    let mut s6 = 0.0f64;
    let mut s7 = 0.0f64;
    for c in &mut chunks {
        let d0 = c[0] as f64 - mean;
        let d1 = c[1] as f64 - mean;
        let d2 = c[2] as f64 - mean;
        let d3 = c[3] as f64 - mean;
        let d4 = c[4] as f64 - mean;
        let d5 = c[5] as f64 - mean;
        let d6 = c[6] as f64 - mean;
        let d7 = c[7] as f64 - mean;
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
        s4 += d4 * d4;
        s5 += d5 * d5;
        s6 += d6 * d6;
        s7 += d7 * d7;
    }
    let mut total = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for &rem in chunks.remainder() {
        let d = rem as f64 - mean;
        total += d * d;
    }
    total
}

#[inline(always)]
fn fast_min_f64(s: &[f64]) -> f64 {
    if s.is_empty() { return f64::INFINITY; }
    let mut chunks = s.chunks_exact(8);
    let mut m0 = f64::INFINITY;
    let mut m1 = f64::INFINITY;
    let mut m2 = f64::INFINITY;
    let mut m3 = f64::INFINITY;
    let mut m4 = f64::INFINITY;
    let mut m5 = f64::INFINITY;
    let mut m6 = f64::INFINITY;
    let mut m7 = f64::INFINITY;
    let mut has_nan = false;
    for c in &mut chunks {
        if c[0] < m0 { m0 = c[0]; }
        if c[1] < m1 { m1 = c[1]; }
        if c[2] < m2 { m2 = c[2]; }
        if c[3] < m3 { m3 = c[3]; }
        if c[4] < m4 { m4 = c[4]; }
        if c[5] < m5 { m5 = c[5]; }
        if c[6] < m6 { m6 = c[6]; }
        if c[7] < m7 { m7 = c[7]; }
        // Exactly 8 elements (chunks_exact): const trip count lets LLVM
        // vectorize the NaN test to compare+movemask instead of a
        // serialized per-lane scalar chain.
        let arr: &[f64; 8] = c.try_into().unwrap();
        has_nan |= arr.iter().any(|&v| v.is_nan());
    }
    let mut min_val = if m0 < m1 { m0 } else { m1 };
    let min_23 = if m2 < m3 { m2 } else { m3 };
    let min_45 = if m4 < m5 { m4 } else { m5 };
    let min_67 = if m6 < m7 { m6 } else { m7 };
    min_val = if min_val < min_23 { min_val } else { min_23 };
    let min_47 = if min_45 < min_67 { min_45 } else { min_67 };
    min_val = if min_val < min_47 { min_val } else { min_47 };
    for &rem in chunks.remainder() {
        if rem < min_val { min_val = rem; }
        has_nan |= rem.is_nan();
    }
    if has_nan { f64::NAN } else { min_val }
}

#[inline(always)]
fn fast_min_f32(s: &[f32]) -> f64 {
    if s.is_empty() { return f64::INFINITY; }
    let mut chunks = s.chunks_exact(8);
    let mut m0 = f32::INFINITY;
    let mut m1 = f32::INFINITY;
    let mut m2 = f32::INFINITY;
    let mut m3 = f32::INFINITY;
    let mut m4 = f32::INFINITY;
    let mut m5 = f32::INFINITY;
    let mut m6 = f32::INFINITY;
    let mut m7 = f32::INFINITY;
    let mut has_nan = false;
    for c in &mut chunks {
        if c[0] < m0 { m0 = c[0]; }
        if c[1] < m1 { m1 = c[1]; }
        if c[2] < m2 { m2 = c[2]; }
        if c[3] < m3 { m3 = c[3]; }
        if c[4] < m4 { m4 = c[4]; }
        if c[5] < m5 { m5 = c[5]; }
        if c[6] < m6 { m6 = c[6]; }
        if c[7] < m7 { m7 = c[7]; }
        let arr: &[f32; 8] = c.try_into().unwrap();
        has_nan |= arr.iter().any(|&v| v.is_nan());
    }
    let mut min_val = if m0 < m1 { m0 } else { m1 };
    let min_23 = if m2 < m3 { m2 } else { m3 };
    let min_45 = if m4 < m5 { m4 } else { m5 };
    let min_67 = if m6 < m7 { m6 } else { m7 };
    min_val = if min_val < min_23 { min_val } else { min_23 };
    let min_47 = if min_45 < min_67 { min_45 } else { min_67 };
    min_val = if min_val < min_47 { min_val } else { min_47 };
    for &rem in chunks.remainder() {
        if rem < min_val { min_val = rem; }
        has_nan |= rem.is_nan();
    }
    if has_nan { f64::NAN } else { min_val as f64 }
}

#[inline(always)]
fn fast_max_f64(s: &[f64]) -> f64 {
    if s.is_empty() { return f64::NEG_INFINITY; }
    let mut chunks = s.chunks_exact(8);
    let mut m0 = f64::NEG_INFINITY;
    let mut m1 = f64::NEG_INFINITY;
    let mut m2 = f64::NEG_INFINITY;
    let mut m3 = f64::NEG_INFINITY;
    let mut m4 = f64::NEG_INFINITY;
    let mut m5 = f64::NEG_INFINITY;
    let mut m6 = f64::NEG_INFINITY;
    let mut m7 = f64::NEG_INFINITY;
    let mut has_nan = false;
    for c in &mut chunks {
        if c[0] > m0 { m0 = c[0]; }
        if c[1] > m1 { m1 = c[1]; }
        if c[2] > m2 { m2 = c[2]; }
        if c[3] > m3 { m3 = c[3]; }
        if c[4] > m4 { m4 = c[4]; }
        if c[5] > m5 { m5 = c[5]; }
        if c[6] > m6 { m6 = c[6]; }
        if c[7] > m7 { m7 = c[7]; }
        let arr: &[f64; 8] = c.try_into().unwrap();
        has_nan |= arr.iter().any(|&v| v.is_nan());
    }
    let mut max_val = if m0 > m1 { m0 } else { m1 };
    let max_23 = if m2 > m3 { m2 } else { m3 };
    let max_45 = if m4 > m5 { m4 } else { m5 };
    let max_67 = if m6 > m7 { m6 } else { m7 };
    max_val = if max_val > max_23 { max_val } else { max_23 };
    let max_47 = if max_45 > max_67 { max_45 } else { max_67 };
    max_val = if max_val > max_47 { max_val } else { max_47 };
    for &rem in chunks.remainder() {
        if rem > max_val { max_val = rem; }
        has_nan |= rem.is_nan();
    }
    if has_nan { f64::NAN } else { max_val }
}

#[inline(always)]
fn fast_max_f32(s: &[f32]) -> f64 {
    if s.is_empty() { return f64::NEG_INFINITY; }
    let mut chunks = s.chunks_exact(8);
    let mut m0 = f32::NEG_INFINITY;
    let mut m1 = f32::NEG_INFINITY;
    let mut m2 = f32::NEG_INFINITY;
    let mut m3 = f32::NEG_INFINITY;
    let mut m4 = f32::NEG_INFINITY;
    let mut m5 = f32::NEG_INFINITY;
    let mut m6 = f32::NEG_INFINITY;
    let mut m7 = f32::NEG_INFINITY;
    let mut has_nan = false;
    for c in &mut chunks {
        if c[0] > m0 { m0 = c[0]; }
        if c[1] > m1 { m1 = c[1]; }
        if c[2] > m2 { m2 = c[2]; }
        if c[3] > m3 { m3 = c[3]; }
        if c[4] > m4 { m4 = c[4]; }
        if c[5] > m5 { m5 = c[5]; }
        if c[6] > m6 { m6 = c[6]; }
        if c[7] > m7 { m7 = c[7]; }
        let arr: &[f32; 8] = c.try_into().unwrap();
        has_nan |= arr.iter().any(|&v| v.is_nan());
    }
    let mut max_val = if m0 > m1 { m0 } else { m1 };
    let max_23 = if m2 > m3 { m2 } else { m3 };
    let max_45 = if m4 > m5 { m4 } else { m5 };
    let max_67 = if m6 > m7 { m6 } else { m7 };
    max_val = if max_val > max_23 { max_val } else { max_23 };
    let max_47 = if max_45 > max_67 { max_45 } else { max_67 };
    max_val = if max_val > max_47 { max_val } else { max_47 };
    for &rem in chunks.remainder() {
        if rem > max_val { max_val = rem; }
        has_nan |= rem.is_nan();
    }
    if has_nan { f64::NAN } else { max_val as f64 }
}

/// Strided argmin down column `j` (row stride `c`) -- first-occurrence
/// ties and first-NaN rule, same semantics as `fast_argmin_f64` but
/// without materializing the column into a temp Vec.
#[inline(always)]
fn argmin_col_f64(d: &[f64], c: usize, j: usize, r: usize) -> usize {
    if r == 0 {
        return 0;
    }
    let mut best_i = 0;
    let mut best_val = d[j];
    let mut first_nan = usize::MAX;
    if best_val.is_nan() {
        first_nan = 0;
    }
    for i in 1..r {
        let v = d[i * c + j];
        if v.is_nan() {
            if first_nan == usize::MAX {
                first_nan = i;
            }
        } else if v < best_val {
            best_val = v;
            best_i = i;
        }
    }
    if first_nan != usize::MAX { first_nan } else { best_i }
}

/// f32 storage variant: cast to f64 for comparison (exact,
/// order-preserving -- ties identical to `fast_argmin_f32`).
#[inline(always)]
fn argmin_col_f32(d: &[f32], c: usize, j: usize, r: usize) -> usize {
    if r == 0 {
        return 0;
    }
    let mut best_i = 0;
    let mut best_val = d[j] as f64;
    let mut first_nan = usize::MAX;
    if best_val.is_nan() {
        first_nan = 0;
    }
    for i in 1..r {
        let v = d[i * c + j];
        if v.is_nan() {
            if first_nan == usize::MAX {
                first_nan = i;
            }
        } else if (v as f64) < best_val {
            best_val = v as f64;
            best_i = i;
        }
    }
    if first_nan != usize::MAX { first_nan } else { best_i }
}

#[inline(always)]
fn fast_argmin_f64(s: &[f64]) -> usize {
    if s.is_empty() { return 0; }
    let mut min_idx = 0;
    let mut min_val = s[0];
    // First-NaN rule: argmin over data containing NaN returns the FIRST
    // NaN's index. Ascending scan order => first match is the answer.
    let mut first_nan = usize::MAX;
    let chunks = s.chunks_exact(4);
    let rem = chunks.remainder();
    let mut base = 0;
    for c in chunks {
        if c[0] < min_val { min_val = c[0]; min_idx = base; }
        if c[1] < min_val { min_val = c[1]; min_idx = base + 1; }
        if c[2] < min_val { min_val = c[2]; min_idx = base + 2; }
        if c[3] < min_val { min_val = c[3]; min_idx = base + 3; }
        if first_nan == usize::MAX {
            if c[0].is_nan() { first_nan = base; }
            else if c[1].is_nan() { first_nan = base + 1; }
            else if c[2].is_nan() { first_nan = base + 2; }
            else if c[3].is_nan() { first_nan = base + 3; }
        }
        base += 4;
    }
    for (i, &v) in rem.iter().enumerate() {
        if first_nan == usize::MAX && v.is_nan() { first_nan = base + i; }
        if v < min_val { min_val = v; min_idx = base + i; }
    }
    if first_nan != usize::MAX { first_nan } else { min_idx }
}

fn parallel_argmin_f64(s: &[f64]) -> usize {
    // 65k threshold: serial scan is competitive up to ~65k elements;
    // above that Rayon's parallel scan wins despite task-spawn overhead.
    if s.len() < 65_536 {
        return fast_argmin_f64(s);
    }
    let chunk_size = (s.len() / rayon::current_num_threads()).max(32_768);
    s.par_chunks(chunk_size)
        .enumerate()
        .map(|(chunk_idx, chunk)| {
            let local_idx = fast_argmin_f64(chunk);
            (chunk_idx * chunk_size + local_idx, chunk[local_idx])
        })
        .reduce(
            || (0, f64::INFINITY),
            |(idx_a, val_a), (idx_b, val_b)| {
                let a_nan = val_a.is_nan();
                let b_nan = val_b.is_nan();
                if a_nan || b_nan {
                    // If any NaN exists the answer is the FIRST NaN.
                    if a_nan && b_nan {
                        if idx_b < idx_a { (idx_b, val_b) } else { (idx_a, val_a) }
                    } else if a_nan { (idx_a, val_a) } else { (idx_b, val_b) }
                } else if val_b < val_a || (val_b == val_a && idx_b < idx_a) {
                    (idx_b, val_b)
                } else {
                    (idx_a, val_a)
                }
            },
        )
        .0
}

#[inline(always)]
fn fast_argmin_f32(s: &[f32]) -> usize {
    if s.is_empty() { return 0; }
    let mut min_idx = 0;
    let mut min_val = s[0];
    let mut first_nan = usize::MAX;
    let chunks = s.chunks_exact(4);
    let rem = chunks.remainder();
    let mut base = 0;
    for c in chunks {
        if c[0] < min_val { min_val = c[0]; min_idx = base; }
        if c[1] < min_val { min_val = c[1]; min_idx = base + 1; }
        if c[2] < min_val { min_val = c[2]; min_idx = base + 2; }
        if c[3] < min_val { min_val = c[3]; min_idx = base + 3; }
        if first_nan == usize::MAX {
            if c[0].is_nan() { first_nan = base; }
            else if c[1].is_nan() { first_nan = base + 1; }
            else if c[2].is_nan() { first_nan = base + 2; }
            else if c[3].is_nan() { first_nan = base + 3; }
        }
        base += 4;
    }
    for (i, &v) in rem.iter().enumerate() {
        if first_nan == usize::MAX && v.is_nan() { first_nan = base + i; }
        if v < min_val { min_val = v; min_idx = base + i; }
    }
    if first_nan != usize::MAX { first_nan } else { min_idx }
}

fn parallel_argmin_f32(s: &[f32]) -> usize {
    if s.len() < 65_536 {
        return fast_argmin_f32(s);
    }
    let chunk_size = (s.len() / rayon::current_num_threads()).max(32_768);
    s.par_chunks(chunk_size)
        .enumerate()
        .map(|(chunk_idx, chunk)| {
            let local_idx = fast_argmin_f32(chunk);
            (chunk_idx * chunk_size + local_idx, chunk[local_idx])
        })
        .reduce(
            || (0, f32::INFINITY),
            |(idx_a, val_a), (idx_b, val_b)| {
                let a_nan = val_a.is_nan();
                let b_nan = val_b.is_nan();
                if a_nan || b_nan {
                    if a_nan && b_nan {
                        if idx_b < idx_a { (idx_b, val_b) } else { (idx_a, val_a) }
                    } else if a_nan { (idx_a, val_a) } else { (idx_b, val_b) }
                } else if val_b < val_a || (val_b == val_a && idx_b < idx_a) {
                    (idx_b, val_b)
                } else {
                    (idx_a, val_a)
                }
            },
        )
        .0
}

#[inline(always)]
/// Strided argmax down column `j` (row stride `c`) -- first-occurrence
/// ties and first-NaN rule, same semantics as `fast_argmax_f64` but
/// without materializing the column into a temp Vec.
fn argmax_col_f64(d: &[f64], c: usize, j: usize, r: usize) -> usize {
    if r == 0 {
        return 0;
    }
    let mut best_i = 0;
    let mut best_val = d[j];
    let mut first_nan = usize::MAX;
    if best_val.is_nan() {
        first_nan = 0;
    }
    for i in 1..r {
        let v = d[i * c + j];
        if v.is_nan() {
            if first_nan == usize::MAX {
                first_nan = i;
            }
        } else if v > best_val {
            best_val = v;
            best_i = i;
        }
    }
    if first_nan != usize::MAX { first_nan } else { best_i }
}

/// f32 storage variant: cast to f64 for comparison (exact,
/// order-preserving -- ties identical to `fast_argmax_f32`).
#[inline]
fn argmax_col_f32(d: &[f32], c: usize, j: usize, r: usize) -> usize {
    if r == 0 {
        return 0;
    }
    let mut best_i = 0;
    let mut best_val = d[j] as f64;
    let mut first_nan = usize::MAX;
    if best_val.is_nan() {
        first_nan = 0;
    }
    for i in 1..r {
        let v = d[i * c + j];
        if v.is_nan() {
            if first_nan == usize::MAX {
                first_nan = i;
            }
        } else if (v as f64) > best_val {
            best_val = v as f64;
            best_i = i;
        }
    }
    if first_nan != usize::MAX { first_nan } else { best_i }
}

#[inline(always)]
/// Fused sum-of-squares over a flat f64 slice: 8x unrolled serial
/// below 65536 elements, rayon chunked reduction above. Shared by
/// `Array::norm` and `Array::norm_frobenius` (both are
/// sqrt(sum of squares); Frobenius == L2 of the flattened array).
pub(crate) fn sum_sq_f64(data: &[f64]) -> f64 {
    let n = data.len();
    if n == 0 { return 0.0; }
    if n >= 65536 {
        let num_threads = rayon::current_num_threads();
        let chunk_size = (n + num_threads - 1) / num_threads;
        data.par_chunks(chunk_size)
            .map(|chunk| {
                let mut s = 0.0_f64;
                let len = chunk.len();
                let p = chunk.as_ptr();
                let mut i = 0;
                while i + 8 <= len {
                    unsafe {
                        let a = p.add(i).read(); let b = p.add(i+1).read();
                        let c = p.add(i+2).read(); let d = p.add(i+3).read();
                        let e = p.add(i+4).read(); let f = p.add(i+5).read();
                        let g = p.add(i+6).read(); let h = p.add(i+7).read();
                        s += a*a + b*b + c*c + d*d + e*e + f*f + g*g + h*h;
                    }
                    i += 8;
                }
                while i < len {
                    unsafe { let v = p.add(i).read(); s += v * v; }
                    i += 1;
                }
                s
            })
            .sum()
    } else {
        let mut s = 0.0_f64;
        let p = data.as_ptr();
        let mut i = 0;
        while i + 8 <= n {
            unsafe {
                let a = p.add(i).read(); let b = p.add(i+1).read();
                let c = p.add(i+2).read(); let d = p.add(i+3).read();
                let e = p.add(i+4).read(); let f = p.add(i+5).read();
                let g = p.add(i+6).read(); let h = p.add(i+7).read();
                s += a*a + b*b + c*c + d*d + e*e + f*f + g*g + h*h;
            }
            i += 8;
        }
        while i < n {
            unsafe { let v = p.add(i).read(); s += v * v; }
            i += 1;
        }
        s
    }
}

/// Fused sum-of-squares over a flat f32 slice: same chunking as
/// `sum_sq_f64` (serial 8x unroll below 65536, rayon above). Lets f32
/// storage compute L2/Frobenius directly instead of paying a full
/// f32→f64 conversion (an extra 4N-byte alloc + copy) first.
pub(crate) fn sum_sq_f32(data: &[f32]) -> f32 {
    let n = data.len();
    if n == 0 { return 0.0; }
    if n >= 65536 {
        let num_threads = rayon::current_num_threads();
        let chunk_size = (n + num_threads - 1) / num_threads;
        data.par_chunks(chunk_size)
            .map(|chunk| {
                let mut s = 0.0_f32;
                let len = chunk.len();
                let p = chunk.as_ptr();
                let mut i = 0;
                while i + 8 <= len {
                    unsafe {
                        let a = p.add(i).read(); let b = p.add(i+1).read();
                        let c = p.add(i+2).read(); let d = p.add(i+3).read();
                        let e = p.add(i+4).read(); let f = p.add(i+5).read();
                        let g = p.add(i+6).read(); let h = p.add(i+7).read();
                        s += a*a + b*b + c*c + d*d + e*e + f*f + g*g + h*h;
                    }
                    i += 8;
                }
                while i < len {
                    unsafe { let v = p.add(i).read(); s += v * v; }
                    i += 1;
                }
                s
            })
            .sum()
    } else {
        let mut s = 0.0_f32;
        let p = data.as_ptr();
        let mut i = 0;
        while i + 8 <= n {
            unsafe {
                let a = p.add(i).read(); let b = p.add(i+1).read();
                let c = p.add(i+2).read(); let d = p.add(i+3).read();
                let e = p.add(i+4).read(); let f = p.add(i+5).read();
                let g = p.add(i+6).read(); let h = p.add(i+7).read();
                s += a*a + b*b + c*c + d*d + e*e + f*f + g*g + h*h;
            }
            i += 8;
        }
        while i < n {
            unsafe { let v = p.add(i).read(); s += v * v; }
            i += 1;
        }
        s
    }
}

fn fast_argmax_f64(s: &[f64]) -> usize {
    if s.is_empty() { return 0; }
    let mut max_idx = 0;
    let mut max_val = s[0];
    // First-NaN rule: argmax over data containing NaN returns the FIRST
    // NaN's index.
    let mut first_nan = usize::MAX;
    let chunks = s.chunks_exact(4);
    let rem = chunks.remainder();
    let mut base = 0;
    for c in chunks {
        if c[0] > max_val { max_val = c[0]; max_idx = base; }
        if c[1] > max_val { max_val = c[1]; max_idx = base + 1; }
        if c[2] > max_val { max_val = c[2]; max_idx = base + 2; }
        if c[3] > max_val { max_val = c[3]; max_idx = base + 3; }
        if first_nan == usize::MAX {
            if c[0].is_nan() { first_nan = base; }
            else if c[1].is_nan() { first_nan = base + 1; }
            else if c[2].is_nan() { first_nan = base + 2; }
            else if c[3].is_nan() { first_nan = base + 3; }
        }
        base += 4;
    }
    for (i, &v) in rem.iter().enumerate() {
        if first_nan == usize::MAX && v.is_nan() { first_nan = base + i; }
        if v > max_val { max_val = v; max_idx = base + i; }
    }
    if first_nan != usize::MAX { first_nan } else { max_idx }
}

fn parallel_argmax_f64(s: &[f64]) -> usize {
    if s.len() < 65_536 {
        return fast_argmax_f64(s);
    }
    let chunk_size = (s.len() / rayon::current_num_threads()).max(32_768);
    s.par_chunks(chunk_size)
        .enumerate()
        .map(|(chunk_idx, chunk)| {
            let local_idx = fast_argmax_f64(chunk);
            (chunk_idx * chunk_size + local_idx, chunk[local_idx])
        })
        .reduce(
            || (0, f64::NEG_INFINITY),
            |(idx_a, val_a), (idx_b, val_b)| {
                let a_nan = val_a.is_nan();
                let b_nan = val_b.is_nan();
                if a_nan || b_nan {
                    if a_nan && b_nan {
                        if idx_b < idx_a { (idx_b, val_b) } else { (idx_a, val_a) }
                    } else if a_nan { (idx_a, val_a) } else { (idx_b, val_b) }
                } else if val_b > val_a || (val_b == val_a && idx_b < idx_a) {
                    (idx_b, val_b)
                } else {
                    (idx_a, val_a)
                }
            },
        )
        .0
}

#[inline(always)]
fn fast_argmax_f32(s: &[f32]) -> usize {
    if s.is_empty() { return 0; }
    let mut max_idx = 0;
    let mut max_val = s[0];
    let mut first_nan = usize::MAX;
    let chunks = s.chunks_exact(4);
    let rem = chunks.remainder();
    let mut base = 0;
    for c in chunks {
        if c[0] > max_val { max_val = c[0]; max_idx = base; }
        if c[1] > max_val { max_val = c[1]; max_idx = base + 1; }
        if c[2] > max_val { max_val = c[2]; max_idx = base + 2; }
        if c[3] > max_val { max_val = c[3]; max_idx = base + 3; }
        if first_nan == usize::MAX {
            if c[0].is_nan() { first_nan = base; }
            else if c[1].is_nan() { first_nan = base + 1; }
            else if c[2].is_nan() { first_nan = base + 2; }
            else if c[3].is_nan() { first_nan = base + 3; }
        }
        base += 4;
    }
    for (i, &v) in rem.iter().enumerate() {
        if first_nan == usize::MAX && v.is_nan() { first_nan = base + i; }
        if v > max_val { max_val = v; max_idx = base + i; }
    }
    if first_nan != usize::MAX { first_nan } else { max_idx }
}

fn parallel_argmax_f32(s: &[f32]) -> usize {
    if s.len() < 65_536 {
        return fast_argmax_f32(s);
    }
    let chunk_size = (s.len() / rayon::current_num_threads()).max(32_768);
    s.par_chunks(chunk_size)
        .enumerate()
        .map(|(chunk_idx, chunk)| {
            let local_idx = fast_argmax_f32(chunk);
            (chunk_idx * chunk_size + local_idx, chunk[local_idx])
        })
        .reduce(
            || (0, f32::NEG_INFINITY),
            |(idx_a, val_a), (idx_b, val_b)| {
                let a_nan = val_a.is_nan();
                let b_nan = val_b.is_nan();
                if a_nan || b_nan {
                    if a_nan && b_nan {
                        if idx_b < idx_a { (idx_b, val_b) } else { (idx_a, val_a) }
                    } else if a_nan { (idx_a, val_a) } else { (idx_b, val_b) }
                } else if val_b > val_a || (val_b == val_a && idx_b < idx_a) {
                    (idx_b, val_b)
                } else {
                    (idx_a, val_a)
                }
            },
        )
        .0
}

#[inline(always)]
fn fast_prod_f64(s: &[f64]) -> f64 {
    if s.is_empty() { return 1.0; }
    let mut chunks = s.chunks_exact(8);
    let mut p0 = 1.0f64;
    let mut p1 = 1.0f64;
    let mut p2 = 1.0f64;
    let mut p3 = 1.0f64;
    let mut p4 = 1.0f64;
    let mut p5 = 1.0f64;
    let mut p6 = 1.0f64;
    let mut p7 = 1.0f64;
    for c in &mut chunks {
        p0 *= c[0];
        p1 *= c[1];
        p2 *= c[2];
        p3 *= c[3];
        p4 *= c[4];
        p5 *= c[5];
        p6 *= c[6];
        p7 *= c[7];
    }
    let mut total = ((p0 * p1) * (p2 * p3)) * ((p4 * p5) * (p6 * p7));
    for &rem in chunks.remainder() {
        total *= rem;
    }
    total
}

#[inline(always)]
fn fast_prod_f32(s: &[f32]) -> f64 {
    if s.is_empty() { return 1.0; }
    let mut chunks = s.chunks_exact(8);
    let mut p0 = 1.0f32;
    let mut p1 = 1.0f32;
    let mut p2 = 1.0f32;
    let mut p3 = 1.0f32;
    let mut p4 = 1.0f32;
    let mut p5 = 1.0f32;
    let mut p6 = 1.0f32;
    let mut p7 = 1.0f32;
    for c in &mut chunks {
        p0 *= c[0];
        p1 *= c[1];
        p2 *= c[2];
        p3 *= c[3];
        p4 *= c[4];
        p5 *= c[5];
        p6 *= c[6];
        p7 *= c[7];
    }
    let mut total = ((p0 * p1) * (p2 * p3)) * ((p4 * p5) * (p6 * p7));
    for &rem in chunks.remainder() {
        total *= rem;
    }
    total as f64
}


// ── Axis helpers ────────────────────────────────────────────────────────────

impl Array {
    /// Resolve `axis` and return it with the number of elements before it,
    /// along it and after it.
    pub(crate) fn split_at_axis(&self, axis: isize) -> PyResult<(usize, usize, usize, usize)> {
        let nd = self.shape.len() as isize;
        let ax = if axis < 0 { axis + nd } else { axis };
        if ax < 0 || ax >= nd {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "axis {} is out of bounds for array of dimension {}", axis, nd
            )));
        }
        let ax = ax as usize;
        Ok((
            ax,
            self.shape[..ax].iter().product(),
            self.shape[ax],
            self.shape[ax + 1..].iter().product(),
        ))
    }

    fn cumulate_axis(&self, axis: isize, f: fn(f64, f64) -> f64) -> PyResult<Self> {
        let (_, outer, len, inner) = self.split_at_axis(axis)?;
        let mut out = self.to_vec_f64();
        for o in 0..outer {
            for i in 1..len {
                for j in 0..inner {
                    let at = (o * len + i) * inner + j;
                    out[at] = f(out[at - inner], out[at]);
                }
            }
        }
        Ok(self.same_dtype(Self::from_flat(out, self.shape.clone())))
    }

    fn diff_axis(&self, n: usize, axis: isize) -> PyResult<Self> {
        let (ax, outer, mut len, inner) = self.split_at_axis(axis)?;
        let mut data = self.to_vec_f64();
        for _ in 0..n {
            if len == 0 {
                break;
            }
            let next = len - 1;
            let mut out = Vec::with_capacity(outer * next * inner);
            for o in 0..outer {
                for i in 0..next {
                    for j in 0..inner {
                        let at = (o * len + i) * inner + j;
                        out.push(data[at + inner] - data[at]);
                    }
                }
            }
            data = out;
            len = next;
        }
        let mut shape = self.shape.clone();
        shape[ax] = len;
        Ok(self.same_dtype(Self::from_flat(data, shape)))
    }

    fn cumsum_flat(&self) -> Self {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let n = data.len();

        if n == 0 {
            return self.clone();
        }

        let mut result = vec![0.0f64; n];

        if n < 4096 {
            // Serial path for small arrays
            let mut acc = 0.0;
            for i in 0..n {
                acc += data[i];
                result[i] = acc;
            }
        } else {
            let num_threads = rayon::current_num_threads();
            let chunk_size = (n + num_threads - 1) / num_threads;
            let actual_chunks = (n + chunk_size - 1) / chunk_size;

            // Phase 1: Each thread computes local cumsum within its chunk
            result
                .par_chunks_mut(chunk_size)
                .enumerate()
                .for_each(|(chunk_idx, chunk_out)| {
                    let start = chunk_idx * chunk_size;
                    let end = (start + chunk_size).min(n);
                    let chunk_in = &data[start..end];
                    let mut acc = 0.0;
                    for i in 0..chunk_in.len() {
                        acc += chunk_in[i];
                        chunk_out[i] = acc;
                    }
                });

            // Phase 2: Compute prefix sums of chunk tails (serial â€” small)
            let mut chunk_prefixes = vec![0.0f64; actual_chunks];
            for c in 0..actual_chunks {
                let end_idx = ((c + 1) * chunk_size).min(n) - 1;
                chunk_prefixes[c] = result[end_idx];
            }
            for c in 1..actual_chunks {
                chunk_prefixes[c] += chunk_prefixes[c - 1];
            }

            // Phase 3: Add chunk prefix to each element (except first chunk)
            result
                .par_chunks_mut(chunk_size)
                .enumerate()
                .for_each(|(chunk_idx, chunk_out)| {
                    if chunk_idx == 0 {
                        return; // First chunk unchanged
                    }
                    let offset = chunk_prefixes[chunk_idx - 1];
                    for val in chunk_out.iter_mut() {
                        *val += offset;
                    }
                });
        }

        self.same_dtype(Self::from_flat(result, vec![n]))
    }

    fn cumprod_flat(&self) -> Self {
        let flat = self.to_contiguous();
        let data = flat.flat_f64();
        let n = data.len();

        if n == 0 {
            return self.clone();
        }

        let mut result = vec![0.0f64; n];

        if n < 4096 {
            let mut acc = 1.0;
            for i in 0..n {
                acc *= data[i];
                result[i] = acc;
            }
        } else {
            let num_threads = rayon::current_num_threads();
            let chunk_size = (n + num_threads - 1) / num_threads;
            let actual_chunks = (n + chunk_size - 1) / chunk_size;

            // Phase 1: Local cumprod within each chunk
            result
                .par_chunks_mut(chunk_size)
                .enumerate()
                .for_each(|(chunk_idx, chunk_out)| {
                    let start = chunk_idx * chunk_size;
                    let end = (start + chunk_size).min(n);
                    let chunk_in = &data[start..end];
                    let mut acc = 1.0;
                    for i in 0..chunk_in.len() {
                        acc *= chunk_in[i];
                        chunk_out[i] = acc;
                    }
                });

            // Phase 2: Prefix product of chunk tails
            let mut chunk_prefixes = vec![1.0f64; actual_chunks];
            for c in 0..actual_chunks {
                let end_idx = ((c + 1) * chunk_size).min(n) - 1;
                chunk_prefixes[c] = result[end_idx];
            }
            for c in 1..actual_chunks {
                chunk_prefixes[c] *= chunk_prefixes[c - 1];
            }

            // Phase 3: Multiply chunk prefix into each element
            result
                .par_chunks_mut(chunk_size)
                .enumerate()
                .for_each(|(chunk_idx, chunk_out)| {
                    if chunk_idx == 0 {
                        return;
                    }
                    let multiplier = chunk_prefixes[chunk_idx - 1];
                    for val in chunk_out.iter_mut() {
                        *val *= multiplier;
                    }
                });
        }

        self.same_dtype(Self::from_flat(result, vec![n]))
    }
}
