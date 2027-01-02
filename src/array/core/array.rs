use crate::vector::{Vector, VectorBool};
use crate::array::core::array_bool::ArrayBool;
use faer::Mat;
use pyo3::prelude::*;
use pyo3::types::{PyList, PySlice, PyTuple};
use crate::slicing::slice_positions;
use rand::prelude::*;
use rand_distr::StandardNormal;
use rayon::prelude::*;

// ─── Constants ──────────────────────────────────────────────────────────────

pub const INLINE_MAX: usize = 32; // Zero-alloc threshold for f64 (32 * 8 bytes = 256 bytes)
pub const INLINE_MAX_F32: usize = 64; // Zero-alloc threshold for f32 (64 * 4 bytes = 256 bytes)
pub const PAR_THRESHOLD: usize = 8_192; // Rayon crossover — unified with Vector

// ─── Storage ────────────────────────────────────────────────────────────────

/// High-performance storage with multi-precision access:
/// 1. Inline / InlineF32: Fixed stack array (256 bytes) for zero-allocation hotspots.
/// 2. Heap / HeapF32: Arc-backed flat Vec for shared ownership and GB-scale data.
#[derive(Clone, Debug)]
pub enum ArrayStorage {
    Inline([f64; INLINE_MAX], usize),
    Heap(std::sync::Arc<Vec<f64>>),
    InlineF32([f32; INLINE_MAX_F32], usize),
    HeapF32(std::sync::Arc<Vec<f32>>),
}

impl ArrayStorage {
    #[inline]
    pub fn is_f32(&self) -> bool {
        matches!(self, ArrayStorage::InlineF32(_, _) | ArrayStorage::HeapF32(_))
    }

    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        match self {
            ArrayStorage::Inline(d, n) => &d[..*n],
            ArrayStorage::Heap(v) => v.as_slice(),
            _ => panic!("Attempted to access float32 ArrayStorage with as_slice() (f64). Use as_slice_f32()."),
        }
    }

    #[inline]
    pub fn as_slice_f32(&self) -> &[f32] {
        match self {
            ArrayStorage::InlineF32(d, n) => &d[..*n],
            ArrayStorage::HeapF32(v) => v.as_slice(),
            _ => panic!("Attempted to access float64 ArrayStorage with as_slice_f32(). Use as_slice()."),
        }
    }

    pub fn from_vec(v: Vec<f64>) -> Self {
        let n = v.len();
        if n <= INLINE_MAX {
            let mut data = [0.0f64; INLINE_MAX];
            data[..n].copy_from_slice(&v);
            ArrayStorage::Inline(data, n)
        } else {
            ArrayStorage::Heap(std::sync::Arc::new(v))
        }
    }

    pub fn from_vec_f32(v: Vec<f32>) -> Self {
        let n = v.len();
        if n <= INLINE_MAX_F32 {
            let mut data = [0.0f32; INLINE_MAX_F32];
            data[..n].copy_from_slice(&v);
            ArrayStorage::InlineF32(data, n)
        } else {
            ArrayStorage::HeapF32(std::sync::Arc::new(v))
        }
    }

    pub fn is_writeable(&self) -> bool {
        match self {
            ArrayStorage::Inline(_, _) => true,
            ArrayStorage::Heap(_) => true,
            ArrayStorage::InlineF32(_, _) => true,
            ArrayStorage::HeapF32(_) => true,
        }
    }
}

// ─── Array ──────────────────────────────────────────────────────────────────

/// High-performance N-dimensional array engine for numerical computing.
///
/// `Array` is the central data structure in RMath, providing a zero-copy
/// bridge between Rust's speed and Python's flexibility. It supports
/// GB-scale data with its three-tier storage architecture (Inline, Heap, Mmap).
///
/// Examples:
///     >>> import rmath.array as ra
///     >>> a = ra.Array([[1, 2], [3, 4]])
///     >>> a.shape
///     [2, 2]
///     >>> (a * 2).exp()
///     Array([[7.389, 54.598], [403.429, 2980.958]])
#[pyclass(subclass, module = "rmath.array")]
#[derive(Clone, Debug)]
pub struct Array {
    pub storage: ArrayStorage,
    pub shape: Vec<usize>,   // e.g. [3, 4] or [2, 3, 4]
    pub strides: Vec<isize>, // potentially non-contiguous strides
    pub offset: usize,       // data pointer offset for slicing
    #[pyo3(get)]
    pub dtype: String, // primitive choice tag (e.g. "float64", "float32")
}

// ── Internal helpers ─────────────────────────────────────────────────────────

impl Array {
    /// Compute row-major strides from shape.
    pub fn compute_strides(shape: &[usize]) -> Vec<isize> {
        let ndim = shape.len();
        let mut strides = vec![1isize; ndim];
        for i in (0..ndim.saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1] as isize;
        }
        strides
    }

    /// Calculate the resulting shape of broadcasting two shapes.
    pub fn broadcast_shapes(s1: &[usize], s2: &[usize]) -> PyResult<Vec<usize>> {
        let ndim1 = s1.len();
        let ndim2 = s2.len();
        let max_ndim = ndim1.max(ndim2);
        let mut res = vec![0usize; max_ndim];

        for i in 0..max_ndim {
            let dim1 = if i < max_ndim - ndim1 {
                1
            } else {
                s1[i - (max_ndim - ndim1)]
            };
            let dim2 = if i < max_ndim - ndim2 {
                1
            } else {
                s2[i - (max_ndim - ndim2)]
            };

            if dim1 != dim2 && dim1 != 1 && dim2 != 1 {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Cannot broadcast shapes {:?} and {:?}",
                    s1, s2
                )));
            }
            res[i] = dim1.max(dim2);
        }
        crate::alloc::checked_len(&res)?;
        Ok(res)
    }

    /// Materialize this array broadcast to `shape` (numpy right-aligned rules).
    pub fn broadcast_to(&self, shape: Vec<usize>) -> PyResult<Self> {
        let src = &self.shape;
        if src.len() > shape.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Cannot broadcast {:?} to fewer dimensions {:?}", src, shape
            )));
        }
        let offset = shape.len() - src.len();
        for (i, &sd) in src.iter().enumerate() {
            let od = shape[offset + i];
            if sd != od && sd != 1 {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Cannot broadcast shape {:?} to {:?}", src, shape
                )));
            }
        }
        let nd = shape.len();
        let out_len = crate::alloc::checked_len(&shape)?;
        let mut out_strides = vec![1usize; nd];
        for i in (0..nd.saturating_sub(1)).rev() {
            out_strides[i] = out_strides[i + 1] * shape[i + 1];
        }
        let sn = src.len();
        let mut src_strides = vec![1usize; sn];
        for i in (0..sn.saturating_sub(1)).rev() {
            src_strides[i] = src_strides[i + 1] * src[i + 1];
        }
        let data = self.with_slice_f64(|d| {
            let mut out = vec![0.0f64; out_len];
            for (idx, v) in out.iter_mut().enumerate() {
                let mut rem = idx;
                let mut sidx = 0usize;
                for ax in 0..nd {
                    let coord = if shape[ax] == 0 { 0 } else { rem / out_strides[ax] };
                    rem %= out_strides[ax].max(1);
                    let s_ax = ax as isize - offset as isize;
                    if s_ax >= 0 {
                        let si = s_ax as usize;
                        if src[si] != 1 {
                            sidx += coord * src_strides[si];
                        }
                    }
                }
                *v = d[sidx];
            }
            out
        });
        Ok(Self::from_flat(data, shape))
    }

    pub fn from_flat(data: Vec<f64>, shape: Vec<usize>) -> Self {
        let strides = Self::compute_strides(&shape);
        Array {
            storage: ArrayStorage::from_vec(data),
            shape,
            strides,
            offset: 0,
            dtype: "float64".to_string(),
        }
    }

    pub fn from_flat_f32(data: Vec<f32>, shape: Vec<usize>) -> Self {
        let strides = Self::compute_strides(&shape);
        Array {
            storage: ArrayStorage::from_vec_f32(data),
            shape,
            strides,
            offset: 0,
            dtype: "float32".to_string(),
        }
    }

    #[inline]
    pub fn is_f32(&self) -> bool {
        self.dtype == "float32" || self.storage.is_f32()
    }

    #[inline]
    /// Access the underlying raw storage slice.
    /// WARNING: This ignores strides and offset. Use only for contiguous IO or copying.
    pub fn storage_slice(&self) -> &[f64] {
        self.storage.as_slice()
    }

    #[inline]
    pub fn storage_slice_f32(&self) -> &[f32] {
        self.storage.as_slice_f32()
    }

    /// Returns a flat slice of the data if the array is contiguous.
    /// Panics if the array is a non-contiguous view.
    pub fn data(&self) -> &[f64] {
        if !self.is_contiguous() {
            panic!("Attempted to access non-contiguous Array as a flat slice. Call .to_contiguous() first.");
        }
        match &self.storage {
            ArrayStorage::Inline(d, n) => &d[self.offset..self.offset + self.len().min(*n)],
            ArrayStorage::Heap(v) => &v[self.offset..self.offset + self.len()],
            _ => panic!("Attempted to access float32 Array with data() (f64). Call .to_f64() or .data_f32()."),
        }
    }

    pub fn data_f32(&self) -> &[f32] {
        if !self.is_contiguous() {
            panic!("Attempted to access non-contiguous Array as a flat slice. Call .to_contiguous() first.");
        }
        match &self.storage {
            ArrayStorage::InlineF32(d, n) => &d[self.offset..self.offset + self.len().min(*n)],
            ArrayStorage::HeapF32(v) => &v[self.offset..self.offset + self.len()],
            _ => panic!("Attempted to access float64 Array with data_f32(). Call .to_f32() or .data()."),
        }
    }

    pub fn to_vec_f64(&self) -> Vec<f64> {
        if self.is_contiguous() {
            if self.is_f32() {
                self.data_f32().iter().map(|&x| x as f64).collect()
            } else {
                self.data().to_vec()
            }
        } else {
            let contig = self.to_contiguous();
            contig.to_vec_f64()
        }
    }

    pub fn to_vec_f32(&self) -> Vec<f32> {
        if self.is_contiguous() {
            if self.is_f32() {
                self.data_f32().to_vec()
            } else {
                self.data().iter().map(|&x| x as f32).collect()
            }
        } else {
            let contig = self.to_contiguous();
            contig.to_vec_f32()
        }
    }

    pub fn with_slice_f64<R, F: FnOnce(&[f64]) -> R>(&self, f: F) -> R {
        if !self.is_f32() && self.is_contiguous() {
            f(self.data())
        } else if !self.is_f32() {
            let contig = self.to_contiguous();
            f(contig.data())
        } else {
            let buf = self.to_vec_f64();
            f(&buf)
        }
    }

    /// Flat f64 view of the data. Borrows the underlying slice for f64
    /// storage (zero copy); converts f32 storage to a temporary f64 buffer.
    pub fn flat_f64(&self) -> std::borrow::Cow<'_, [f64]> {
        if self.is_f32() {
            std::borrow::Cow::Owned(self.to_vec_f64())
        } else if self.is_contiguous() {
            std::borrow::Cow::Borrowed(self.data())
        } else {
            std::borrow::Cow::Owned(self.to_vec_f64())
        }
    }

    /// Return the result with self's storage dtype: downcasts an f64 result
    /// to f32 when self is f32 (f32 in, f32 out). No-op for f64 inputs.
    pub fn same_dtype(&self, out: Self) -> Self {
        if self.is_f32() && !out.is_f32() {
            let vals: Vec<f32> = out.to_vec_f64().iter().map(|&x| x as f32).collect();
            Self::from_flat_f32(vals, out.shape.clone())
        } else {
            out
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Flat index from multi-index (based on strides and offset)
    #[inline]
    pub fn flat_index(&self, idx: &[usize]) -> usize {
        let mut res = self.offset as isize;
        for (&i, &s) in idx.iter().zip(self.strides.iter()) {
            res += i as isize * s;
        }
        res as usize
    }

    /// Get element at multi-index
    #[inline]
    pub fn get(&self, idx: &[usize]) -> f64 {
        match &self.storage {
            ArrayStorage::Inline(d, _) => d[self.flat_index(idx)],
            ArrayStorage::Heap(v) => v[self.flat_index(idx)],
            ArrayStorage::InlineF32(d, _) => d[self.flat_index(idx)] as f64,
            ArrayStorage::HeapF32(v) => v[self.flat_index(idx)] as f64,
        }
    }

    #[inline]
    pub fn get_f32(&self, idx: &[usize]) -> f32 {
        match &self.storage {
            ArrayStorage::InlineF32(d, _) => d[self.flat_index(idx)],
            ArrayStorage::HeapF32(v) => v[self.flat_index(idx)],
            ArrayStorage::Inline(d, _) => d[self.flat_index(idx)] as f32,
            ArrayStorage::Heap(v) => v[self.flat_index(idx)] as f32,
        }
    }

    #[inline]
    pub fn get_f64_flat(&self, flat_idx: usize) -> f64 {
        match &self.storage {
            ArrayStorage::Inline(d, _) => d[flat_idx],
            ArrayStorage::Heap(v) => v[flat_idx],
            ArrayStorage::InlineF32(d, _) => d[flat_idx] as f64,
            ArrayStorage::HeapF32(v) => v[flat_idx] as f64,
        }
    }

    #[inline]
    pub fn get_f32_flat(&self, flat_idx: usize) -> f32 {
        match &self.storage {
            ArrayStorage::InlineF32(d, _) => d[flat_idx],
            ArrayStorage::HeapF32(v) => v[flat_idx],
            ArrayStorage::Inline(d, _) => d[flat_idx] as f32,
            ArrayStorage::Heap(v) => v[flat_idx] as f32,
        }
    }

    pub fn to_mat(&self) -> Mat<f64> {
        let (r, c) = (self.nrows(), self.ncols());
        if self.ndim() == 2 {
            Mat::from_fn(r, c, |i, j| self.get(&[i, j]))
        } else {
            panic!("to_mat only supported for 2D arrays");
        }
    }

    pub fn from_mat(m: Mat<f64>) -> Self {
        let r = m.nrows();
        let c = m.ncols();
        let mut data = vec![0.0; r * c];
        for i in 0..r {
            for j in 0..c {
                data[i * c + j] = m[(i, j)];
            }
        }
        Self::from_flat(data, vec![r, c])
    }

    pub fn to_mat_f32(&self) -> Mat<f32> {
        let (r, c) = (self.nrows(), self.ncols());
        if self.ndim() == 2 {
            Mat::from_fn(r, c, |i, j| self.get_f32(&[i, j]))
        } else {
            panic!("to_mat_f32 only supported for 2D arrays");
        }
    }

    pub fn from_mat_f32(m: Mat<f32>) -> Self {
        let r = m.nrows();
        let c = m.ncols();
        let mut data = vec![0.0_f32; r * c];
        for i in 0..r {
            for j in 0..c {
                data[i * c + j] = m[(i, j)];
            }
        }
        Self::from_flat_f32(data, vec![r, c])
    }

    /// Sum array elements down to `target_shape` (for autograd gradient broadcasting reduction).
    pub fn sum_to_shape(&self, target_shape: &[usize]) -> Array {
        if &self.shape == target_shape {
            return self.clone();
        }
        
        let contig = self.to_contiguous();
        let target_len: usize = target_shape.iter().product();
        if target_len == 0 {
            return if contig.is_f32() {
                Array::zeros_internal_f32(target_shape)
            } else {
                Array::zeros_internal(target_shape)
            };
        }

        let src_shape = &self.shape;
        let mut padded_target = vec![1usize; src_shape.len()];
        let offset = src_shape.len().saturating_sub(target_shape.len());
        for i in 0..target_shape.len() {
            padded_target[offset + i] = target_shape[i];
        }
        
        let target_strides = Array::compute_strides(target_shape);
        let ndim = src_shape.len();
        let mut idx = vec![0usize; ndim];

        if contig.is_f32() {
            let src_data = contig.data_f32();
            let mut res_flat = vec![0.0_f32; target_len];
            let total_src = src_data.len();
            
            for elem_i in 0..total_src {
                let val = src_data[elem_i];
                let mut target_flat_idx = 0usize;
                for d in 0..ndim {
                    let target_dim = padded_target[d];
                    let target_pos = if target_dim == 1 { 0 } else { idx[d] };
                    if d >= offset {
                        target_flat_idx += target_pos * (target_strides[d - offset] as usize);
                    }
                }
                res_flat[target_flat_idx] += val;
                for d in (0..ndim).rev() {
                    idx[d] += 1;
                    if idx[d] < src_shape[d] {
                        break;
                    }
                    idx[d] = 0;
                }
            }
            Array::from_flat_f32(res_flat, target_shape.to_vec())
        } else {
            let src_data = contig.data();
            let mut res_flat = vec![0.0_f64; target_len];
            let total_src = src_data.len();
            
            for elem_i in 0..total_src {
                let val = src_data[elem_i];
                let mut target_flat_idx = 0usize;
                for d in 0..ndim {
                    let target_dim = padded_target[d];
                    let target_pos = if target_dim == 1 { 0 } else { idx[d] };
                    if d >= offset {
                        target_flat_idx += target_pos * (target_strides[d - offset] as usize);
                    }
                }
                res_flat[target_flat_idx] += val;
                for d in (0..ndim).rev() {
                    idx[d] += 1;
                    if idx[d] < src_shape[d] {
                        break;
                    }
                    idx[d] = 0;
                }
            }
            Array::from_flat(res_flat, target_shape.to_vec())
        }
    }

    /// Mutable data — only when storage is uniquely owned (Heap with refcount=1)
    pub fn data_mut(&mut self) -> Option<&mut [f64]> {
        match &mut self.storage {
            ArrayStorage::Inline(d, n) => Some(&mut d[..*n]),
            ArrayStorage::Heap(arc) => std::sync::Arc::get_mut(arc).map(|v| v.as_mut_slice()),
            _ => None,
        }
    }

    pub fn data_mut_f32(&mut self) -> Option<&mut [f32]> {
        match &mut self.storage {
            ArrayStorage::InlineF32(d, n) => Some(&mut d[..*n]),
            ArrayStorage::HeapF32(arc) => std::sync::Arc::get_mut(arc).map(|v| v.as_mut_slice()),
            _ => None,
        }
    }

    /// Ensure we own the data (copy-on-write)
    pub fn make_owned(&mut self) {
        match &self.storage {
            ArrayStorage::Heap(arc) => {
                if std::sync::Arc::strong_count(arc) > 1 {
                    let v = arc.as_ref().clone();
                    self.storage = ArrayStorage::Heap(std::sync::Arc::new(v));
                }
            }
            ArrayStorage::HeapF32(arc) => {
                if std::sync::Arc::strong_count(arc) > 1 {
                    let v = arc.as_ref().clone();
                    self.storage = ArrayStorage::HeapF32(std::sync::Arc::new(v));
                }
            }
            _ => {}
        }
    }
    
    /// In-place addition: self += other (handles broadcasting)
    pub fn add_assign_array(&mut self, other: &Array) -> PyResult<()> {
        if self.is_f32() || other.is_f32() {
            let res = self.add_array(other)?;
            *self = res;
            return Ok(());
        }
        if self.shape == other.shape {
            self.make_owned();
            let n = self.len();
            let self_data = self.storage_slice_mut();
            let other_data = other.to_contiguous();
            let od = other_data.data();

            if n >= PAR_THRESHOLD {
                self_data[..n]
                    .par_iter_mut()
                    .zip(od.par_iter())
                    .for_each(|(a, &b)| *a += b);
            } else {
                for i in 0..n {
                    self_data[i] += od[i];
                }
            }
            Ok(())
        } else {
            let res = self.add_array(other)?;
            *self = res;
            Ok(())
        }
    }

    /// In-place subtraction: self -= other (handles broadcasting)
    pub fn sub_assign_array(&mut self, other: &Array) -> PyResult<()> {
        if self.is_f32() || other.is_f32() {
            let res = self.sub_array(other)?;
            *self = res;
            return Ok(());
        }
        if self.shape == other.shape {
            self.make_owned();
            let n = self.len();
            let self_data = self.storage_slice_mut();
            let other_data = other.to_contiguous();
            let od = other_data.data();

            if n >= PAR_THRESHOLD {
                self_data[..n]
                    .par_iter_mut()
                    .zip(od.par_iter())
                    .for_each(|(a, &b)| *a -= b);
            } else {
                for i in 0..n {
                    self_data[i] -= od[i];
                }
            }
            Ok(())
        } else {
            let res = self.sub_array(other)?;
            *self = res;
            Ok(())
        }
    }

    /// In-place multiplication: self *= other (handles broadcasting)
    pub fn mul_assign_array(&mut self, other: &Array) -> PyResult<()> {
        if self.is_f32() || other.is_f32() {
            let res = self.mul_array_elementwise(other)?;
            *self = res;
            return Ok(());
        }
        if self.shape == other.shape {
            self.make_owned();
            let n = self.len();
            let self_data = self.storage_slice_mut();
            let other_data = other.to_contiguous();
            let od = other_data.data();

            if n >= PAR_THRESHOLD {
                self_data[..n]
                    .par_iter_mut()
                    .zip(od.par_iter())
                    .for_each(|(a, &b)| *a *= b);
            } else {
                for i in 0..n {
                    self_data[i] *= od[i];
                }
            }
            Ok(())
        } else {
            let res = self.mul_array_elementwise(other)?;
            *self = res;
            Ok(())
        }
    }

    /// In-place division: self /= other (handles broadcasting)
    pub fn div_assign_array(&mut self, other: &Array) -> PyResult<()> {
        if self.is_f32() || other.is_f32() {
            let res = self.div_array_elementwise(other)?;
            *self = res;
            return Ok(());
        }
        if self.shape == other.shape {
            self.make_owned();
            let n = self.len();
            let self_data = self.storage_slice_mut();
            let other_data = other.to_contiguous();
            let od = other_data.data();

            if n >= PAR_THRESHOLD {
                self_data[..n]
                    .par_iter_mut()
                    .zip(od.par_iter())
                    .for_each(|(a, &b)| *a /= b);
            } else {
                for i in 0..n {
                    self_data[i] /= od[i];
                }
            }
            Ok(())
        } else {
            let res = self.div_array_elementwise(other)?;
            *self = res;
            Ok(())
        }
    }

    /// Access raw storage mutably. WARNING: Check ownership and strides first.
    pub fn storage_slice_mut(&mut self) -> &mut [f64] {
        self.make_owned();
        match &mut self.storage {
            ArrayStorage::Inline(d, n) => &mut d[..*n],
            ArrayStorage::Heap(arc) => std::sync::Arc::get_mut(arc).unwrap().as_mut_slice(),
            _ => panic!("Attempted to access float32 ArrayStorage with storage_slice_mut() (f64)."),
        }
    }

    pub fn storage_slice_mut_f32(&mut self) -> &mut [f32] {
        self.make_owned();
        match &mut self.storage {
            ArrayStorage::InlineF32(d, n) => &mut d[..*n],
            ArrayStorage::HeapF32(arc) => std::sync::Arc::get_mut(arc).unwrap().as_mut_slice(),
            _ => panic!("Attempted to access float64 ArrayStorage with storage_slice_mut_f32()."),
        }
    }

    pub fn map_elements<F: Fn(f64) -> f64 + Sync + Send + Copy>(&self, f: F) -> Self {
        use crate::vector::kernels::{apply_kernel, map_kernel_f32};
        if self.is_f32() {
            let contig_storage;
            let sd = if self.is_contiguous() {
                self.data_f32()
            } else {
                contig_storage = self.to_contiguous();
                contig_storage.data_f32()
            };
            let n = sd.len();
            let mut out = Vec::with_capacity(n);
            unsafe { out.set_len(n); }
            map_kernel_f32(sd, &mut out, |x| f(x as f64) as f32);
            Self::from_flat_f32(out, self.shape.clone())
        } else {
            let contig_storage;
            let sd = if self.is_contiguous() {
                self.data()
            } else {
                contig_storage = self.to_contiguous();
                contig_storage.data()
            };
            let n = sd.len();
            let mut out = Vec::with_capacity(n);
            unsafe { out.set_len(n); }
            apply_kernel(sd, &mut out, f);
            Self::from_flat(out, self.shape.clone())
        }
    }

    pub fn map_elements_f32<F: Fn(f32) -> f32 + Sync + Send + Copy>(&self, f: F) -> Self {
        use crate::vector::kernels::{apply_kernel, map_kernel_f32};
        if self.is_f32() {
            let contig_storage;
            let sd = if self.is_contiguous() {
                self.data_f32()
            } else {
                contig_storage = self.to_contiguous();
                contig_storage.data_f32()
            };
            let n = sd.len();
            let mut out = Vec::with_capacity(n);
            unsafe { out.set_len(n); }
            map_kernel_f32(sd, &mut out, f);
            Self::from_flat_f32(out, self.shape.clone())
        } else {
            let contig_storage;
            let sd = if self.is_contiguous() {
                self.data()
            } else {
                contig_storage = self.to_contiguous();
                contig_storage.data()
            };
            let n = sd.len();
            let mut out = Vec::with_capacity(n);
            unsafe { out.set_len(n); }
            apply_kernel(sd, &mut out, |x| f(x as f32) as f64);
            Self::from_flat(out, self.shape.clone())
        }
    }

    /// Monomorphized zero-cost unary / scalar kernel applicator.
    /// LLVM inlines the closure into the loop and generates native AVX/SIMD instructions.
    pub fn op_unary<F64, F32>(&self, f64_op: F64, f32_op: F32) -> Self
    where
        F64: Fn(f64) -> f64 + Sync + Send + Copy,
        F32: Fn(f32) -> f32 + Sync + Send + Copy,
    {
        use rayon::prelude::*;
        if self.is_f32() {
            let contig_storage;
            let sd = if self.is_contiguous() {
                self.data_f32()
            } else {
                contig_storage = self.to_contiguous();
                contig_storage.data_f32()
            };
            let n = sd.len();
            let mut out: Vec<f32> = Vec::with_capacity(n);
            unsafe { out.set_len(n); }
            if n >= crate::vector::kernels::PAR_THRESHOLD {
                let chunk_size = (n / (rayon::current_num_threads() * 4)).max(4096);
                out.par_chunks_mut(chunk_size)
                    .zip(sd.par_chunks(chunk_size))
                    .for_each(|(o_c, s_c)| {
                        let len = o_c.len();
                        let p_d = o_c.as_mut_ptr();
                        let p_s = s_c.as_ptr();
                        let mut i = 0;
                        while i + 8 <= len {
                            unsafe {
                                *p_d.add(i) = f32_op(*p_s.add(i));
                                *p_d.add(i + 1) = f32_op(*p_s.add(i + 1));
                                *p_d.add(i + 2) = f32_op(*p_s.add(i + 2));
                                *p_d.add(i + 3) = f32_op(*p_s.add(i + 3));
                                *p_d.add(i + 4) = f32_op(*p_s.add(i + 4));
                                *p_d.add(i + 5) = f32_op(*p_s.add(i + 5));
                                *p_d.add(i + 6) = f32_op(*p_s.add(i + 6));
                                *p_d.add(i + 7) = f32_op(*p_s.add(i + 7));
                            }
                            i += 8;
                        }
                        while i < len {
                            unsafe {
                                *p_d.add(i) = f32_op(*p_s.add(i));
                            }
                            i += 1;
                        }
                    });
            } else {
                let p_d = out.as_mut_ptr();
                let p_s = sd.as_ptr();
                let mut i = 0;
                while i + 8 <= n {
                    unsafe {
                        *p_d.add(i) = f32_op(*p_s.add(i));
                        *p_d.add(i + 1) = f32_op(*p_s.add(i + 1));
                        *p_d.add(i + 2) = f32_op(*p_s.add(i + 2));
                        *p_d.add(i + 3) = f32_op(*p_s.add(i + 3));
                        *p_d.add(i + 4) = f32_op(*p_s.add(i + 4));
                        *p_d.add(i + 5) = f32_op(*p_s.add(i + 5));
                        *p_d.add(i + 6) = f32_op(*p_s.add(i + 6));
                        *p_d.add(i + 7) = f32_op(*p_s.add(i + 7));
                    }
                    i += 8;
                }
                while i < n {
                    unsafe {
                        *p_d.add(i) = f32_op(*p_s.add(i));
                    }
                    i += 1;
                }
            }
            Self::from_flat_f32(out, self.shape.clone())
        } else {
            let contig_storage;
            let sd = if self.is_contiguous() {
                self.data()
            } else {
                contig_storage = self.to_contiguous();
                contig_storage.data()
            };
            let n = sd.len();
            let mut out: Vec<f64> = Vec::with_capacity(n);
            unsafe { out.set_len(n); }
            if n >= crate::vector::kernels::PAR_THRESHOLD {
                let chunk_size = (n / (rayon::current_num_threads() * 4)).max(4096);
                out.par_chunks_mut(chunk_size)
                    .zip(sd.par_chunks(chunk_size))
                    .for_each(|(o_c, s_c)| {
                        let len = o_c.len();
                        let p_d = o_c.as_mut_ptr();
                        let p_s = s_c.as_ptr();
                        let mut i = 0;
                        while i + 8 <= len {
                            unsafe {
                                *p_d.add(i) = f64_op(*p_s.add(i));
                                *p_d.add(i + 1) = f64_op(*p_s.add(i + 1));
                                *p_d.add(i + 2) = f64_op(*p_s.add(i + 2));
                                *p_d.add(i + 3) = f64_op(*p_s.add(i + 3));
                                *p_d.add(i + 4) = f64_op(*p_s.add(i + 4));
                                *p_d.add(i + 5) = f64_op(*p_s.add(i + 5));
                                *p_d.add(i + 6) = f64_op(*p_s.add(i + 6));
                                *p_d.add(i + 7) = f64_op(*p_s.add(i + 7));
                            }
                            i += 8;
                        }
                        while i < len {
                            unsafe {
                                *p_d.add(i) = f64_op(*p_s.add(i));
                            }
                            i += 1;
                        }
                    });
            } else {
                let p_d = out.as_mut_ptr();
                let p_s = sd.as_ptr();
                let mut i = 0;
                while i + 8 <= n {
                    unsafe {
                        *p_d.add(i) = f64_op(*p_s.add(i));
                        *p_d.add(i + 1) = f64_op(*p_s.add(i + 1));
                        *p_d.add(i + 2) = f64_op(*p_s.add(i + 2));
                        *p_d.add(i + 3) = f64_op(*p_s.add(i + 3));
                        *p_d.add(i + 4) = f64_op(*p_s.add(i + 4));
                        *p_d.add(i + 5) = f64_op(*p_s.add(i + 5));
                        *p_d.add(i + 6) = f64_op(*p_s.add(i + 6));
                        *p_d.add(i + 7) = f64_op(*p_s.add(i + 7));
                    }
                    i += 8;
                }
                while i < n {
                    unsafe {
                        *p_d.add(i) = f64_op(*p_s.add(i));
                    }
                    i += 1;
                }
            }
            Self::from_flat(out, self.shape.clone())
        }
    }

    /// Transpose the array (Zero-Copy View).
    pub fn transpose_internal(&self) -> Self {
        let nd = self.ndim();
        if nd < 2 {
            return self.clone();
        }

        let mut new_shape = self.shape.clone();
        let mut new_strides = self.strides.clone();

        new_shape.swap(nd - 2, nd - 1);
        new_strides.swap(nd - 2, nd - 1);

        Array {
            storage: self.storage.clone(),
            shape: new_shape,
            strides: new_strides,
            offset: self.offset,
            dtype: self.dtype.clone(),
        }
    }

    /// Swap two axes (negative indices count from the end). Zero-copy view.
    pub fn swapaxes_internal(&self, axis1: isize, axis2: isize) -> PyResult<Self> {
        let nd = self.ndim() as isize;
        let norm = |a: isize| -> PyResult<usize> {
            let v = if a < 0 { a + nd } else { a };
            if v < 0 || v >= nd {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "axis {} is out of bounds for an array with {} dimension(s)", a, nd
                )));
            }
            Ok(v as usize)
        };
        let (i, j) = (norm(axis1)?, norm(axis2)?);
        let mut new_shape = self.shape.clone();
        let mut new_strides = self.strides.clone();
        new_shape.swap(i, j);
        new_strides.swap(i, j);
        Ok(Array {
            storage: self.storage.clone(),
            shape: new_shape,
            strides: new_strides,
            offset: self.offset,
            dtype: self.dtype.clone(),
        })
    }

    /// Full transpose: reverse ALL axes (numpy `.T` rule). Zero-copy view.
    pub fn transpose_full_internal(&self) -> Self {
        let nd = self.ndim();
        if nd < 2 {
            return self.clone();
        }

        let mut new_shape = self.shape.clone();
        let mut new_strides = self.strides.clone();
        new_shape.reverse();
        new_strides.reverse();

        Array {
            storage: self.storage.clone(),
            shape: new_shape,
            strides: new_strides,
            offset: self.offset,
            dtype: self.dtype.clone(),
        }
    }

    /// Check if the array is stored contiguously in row-major order.
    /// The view picked by integers and forward, non-empty slices. `None` for
    /// any other key, including one that picks a single element.
    fn strided_view(&self, items: &[Bound<'_, PyAny>]) -> PyResult<Option<Array>> {
        let mut shape = Vec::with_capacity(self.ndim());
        let mut strides = Vec::with_capacity(self.ndim());
        let mut offset = self.offset as isize;
        for (axis, (&dim, &stride)) in self.shape.iter().zip(&self.strides).enumerate() {
            let Some(item) = items.get(axis) else {
                if dim == 0 {
                    return Ok(None);
                }
                shape.push(dim);
                strides.push(stride);
                continue;
            };
            if let Ok(slice) = item.downcast::<PySlice>() {
                let picked = slice.indices(dim as isize)?;
                if picked.step < 1 || picked.slicelength == 0 {
                    return Ok(None);
                }
                offset += picked.start * stride;
                shape.push(picked.slicelength as usize);
                strides.push(stride * picked.step);
            } else if item.downcast::<pyo3::types::PyBool>().is_ok() {
                return Ok(None);
            } else if let Ok(mut i) = item.extract::<isize>() {
                if i < 0 {
                    i += dim as isize;
                }
                if i < 0 || i >= dim as isize {
                    return Ok(None); // the general path raises the error
                }
                offset += i * stride;
            } else {
                return Ok(None);
            }
        }
        Ok((!shape.is_empty()).then(|| Array {
            storage: self.storage.clone(),
            shape,
            strides,
            offset: offset as usize,
            dtype: self.dtype.clone(),
        }))
    }

    pub fn is_contiguous(&self) -> bool {
        let expected = Self::compute_strides(&self.shape);
        self.strides == expected
    }

/// Copy a strided N-D view into row-major storage using 32-row tiles.
/// The leading dimensions select independent 2-D batches.
fn copy_strided_tiled<T: Copy + Send + Sync>(
    src: &[T], dst: &mut [T], shape: &[usize], strides: &[isize], offset: usize, parallel: bool,
) {
    const TILE: usize = 32;
    let ndim = shape.len();
    let rows = shape[ndim - 2];
    let cols = shape[ndim - 1];
    let batch_count: usize = shape[..ndim - 2].iter().product();
    let tile_rows = rows.div_ceil(TILE);

    for batch in 0..batch_count {
        let mut remainder = batch;
        let mut source_base = offset as isize;
        for d in (0..ndim - 2).rev() {
            let coordinate = remainder % shape[d];
            remainder /= shape[d];
            source_base += coordinate as isize * strides[d];
        }
        let batch_start = batch * rows * cols;
        let batch_end = batch_start + rows * cols;
        let batch_dst = &mut dst[batch_start..batch_end];
        let tile_len = TILE * cols;
        let copy_tile_row = |tile_row: usize, chunk: &mut [T]| {
            let first_row = tile_row * TILE;
            let row_count = (rows - first_row).min(TILE);
            for local_row in 0..row_count {
                let row = first_row + local_row;
                let source_row = source_base + row as isize * strides[ndim - 2];
                let output_row = local_row * cols;
                for col_start in (0..cols).step_by(TILE) {
                    let col_end = (col_start + TILE).min(cols);
                    for col in col_start..col_end {
                        let source_index = (source_row + col as isize * strides[ndim - 1]) as usize;
                        chunk[output_row + col] = src[source_index];
                    }
                }
            }
        };
        if parallel && tile_rows > 1 {
            batch_dst.par_chunks_mut(tile_len).enumerate()
                .for_each(|(tile_row, chunk)| copy_tile_row(tile_row, chunk));
        } else {
            batch_dst.chunks_mut(tile_len).enumerate()
                .for_each(|(tile_row, chunk)| copy_tile_row(tile_row, chunk));
        }
    }
}

    /// Ensure the array is contiguous, copying if necessary.
    pub fn to_contiguous(&self) -> Self {
        if self.is_contiguous() {
            if self.offset == 0 {
                let matches_len = match &self.storage {
                    ArrayStorage::Inline(_, n) => *n == self.len(),
                    ArrayStorage::Heap(v) => v.len() == self.len(),
                    ArrayStorage::InlineF32(_, n) => *n == self.len(),
                    ArrayStorage::HeapF32(v) => v.len() == self.len(),
                };
                if matches_len { return self.clone(); }
            }
            if self.is_f32() {
                return Self::from_flat_f32(self.data_f32().to_vec(), self.shape.clone());
            }
            return Self::from_flat(self.data().to_vec(), self.shape.clone());
        }

        let n = self.len();
        let parallel = n >= PAR_THRESHOLD;
        if self.is_f32() {
            let mut data = vec![0.0_f32; n];
            if n > 0 && self.ndim() >= 2 {
                let slice = match &self.storage {
                    ArrayStorage::InlineF32(d, len) => &d[..*len],
                    ArrayStorage::HeapF32(v) => v.as_slice(),
                    _ => unreachable!(),
                };
                Self::copy_strided_tiled(slice, &mut data, &self.shape, &self.strides, self.offset, parallel);
            } else if n > 0 {
                let mut idx = vec![0; self.ndim()];
                for value in &mut data {
                    *value = self.get_f32(&idx);
                    for d in (0..self.ndim()).rev() {
                        idx[d] += 1;
                        if idx[d] < self.shape[d] { break; }
                        idx[d] = 0;
                    }
                }
            }
            Self::from_flat_f32(data, self.shape.clone())
        } else {
            let mut data = vec![0.0_f64; n];
            if n > 0 && self.ndim() >= 2 {
                let slice = match &self.storage {
                    ArrayStorage::Inline(d, len) => &d[..*len],
                    ArrayStorage::Heap(v) => v.as_slice(),
                    _ => unreachable!(),
                };
                Self::copy_strided_tiled(slice, &mut data, &self.shape, &self.strides, self.offset, parallel);
            } else if n > 0 && self.ndim() == 1 {
                // A column view: one stride, so no index arithmetic per element.
                let (src, offset, stride) =
                    (self.storage.as_slice(), self.offset as isize, self.strides[0]);
                data.par_chunks_mut(16_384).enumerate().for_each(|(chunk, out)| {
                    let first = offset + (chunk * 16_384) as isize * stride;
                    for (i, value) in out.iter_mut().enumerate() {
                        *value = src[(first + i as isize * stride) as usize];
                    }
                });
            } else if n > 0 {
                let mut idx = vec![0; self.ndim()];
                for value in &mut data {
                    *value = self.get(&idx);
                    for d in (0..self.ndim()).rev() {
                        idx[d] += 1;
                        if idx[d] < self.shape[d] { break; }
                        idx[d] = 0;
                    }
                }
            }
            Self::from_flat(data, self.shape.clone())
        }
    }

    // ── Internal Rust Builders ───────────────────────────────────────────

    pub fn zeros_internal(shape: &[usize]) -> Self {
        let n: usize = shape.iter().product();
        Self::from_flat(vec![0.0; n], shape.to_vec())
    }

    pub fn zeros_internal_f32(shape: &[usize]) -> Self {
        let n: usize = shape.iter().product();
        Self::from_flat_f32(vec![0.0_f32; n], shape.to_vec())
    }

    pub fn ones_internal(shape: &[usize]) -> Self {
        let n: usize = shape.iter().product();
        Self::from_flat(vec![1.0; n], shape.to_vec())
    }

    pub fn ones_internal_f32(shape: &[usize]) -> Self {
        let n: usize = shape.iter().product();
        Self::from_flat_f32(vec![1.0_f32; n], shape.to_vec())
    }

    pub fn full_internal(shape: &[usize], val: f64) -> Self {
        let n: usize = shape.iter().product();
        Self::from_flat(vec![val; n], shape.to_vec())
    }

    pub fn full_internal_f32(shape: &[usize], val: f32) -> Self {
        let n: usize = shape.iter().product();
        Self::from_flat_f32(vec![val; n], shape.to_vec())
    }

    // Internal helper for dtype routing
    pub fn apply_dtype(self, dtype: Option<&str>) -> PyResult<Self> {
        if let Some(dt) = dtype {
            self.cast_numeric(dt)
        } else {
            Ok(self)
        }
    }

    /// Numeric dtype cast ("float32" / "float64"). The Python-facing
    /// `astype()` in the pymethods block wraps this and adds the "bool"
    /// target (which returns an ArrayBool mask).
    pub fn cast_numeric(&self, dtype: &str) -> PyResult<Self> {
        let contig = self.to_contiguous();
        match dtype {
            "float64" | "f64" | "float" | "double" => {
                if contig.dtype == "float64" && !contig.storage.is_f32() {
                    Ok(contig)
                } else {
                    let data = contig.to_vec_f64();
                    Ok(Self::from_flat(data, contig.shape.clone()))
                }
            }
            "float32" | "f32" | "single" => {
                if contig.dtype == "float32" && contig.storage.is_f32() {
                    Ok(contig)
                } else {
                    let data = contig.to_vec_f32();
                    Ok(Self::from_flat_f32(data, contig.shape.clone()))
                }
            }
            _ => Err(pyo3::exceptions::PyValueError::new_err(if dtype == "bool" {
                "Array cannot hold dtype 'bool'; use ArrayBool(...) or .astype('bool') to build a mask"
                    .to_string()
            } else {
                format!(
                    "Unsupported dtype: '{}'. Supported dtypes: 'float32', 'float64'",
                    dtype
                )
            })),
        }
    }

    /// Internal helper: select rows by index array, returning a new contiguous Array.
    fn take_rows(&self, indices: &[usize]) -> Array {
        let nrows = indices.len();
        // Values per row: 1 for a 1-D array.
        let ncols: usize = self.shape[1..].iter().product();
        let mut shape = self.shape.clone();
        shape[0] = nrows;
        fn gather<T: Copy + Default + Send + Sync>(src: &[T], indices: &[usize], ncols: usize) -> Vec<T> {
            let mut data = vec![T::default(); indices.len() * ncols];
            let copy = |(row, &i): (&mut [T], &usize)| {
                row.copy_from_slice(&src[i * ncols..(i + 1) * ncols])
            };
            if ncols == 0 {
            } else if data.len() >= PAR_THRESHOLD {
                data.par_chunks_mut(ncols).zip(indices.par_iter()).with_min_len(1024).for_each(copy);
            } else {
                data.chunks_mut(ncols).zip(indices).for_each(copy);
            }
            data
        }
        let contig = self.to_contiguous();
        if self.is_f32() {
            Array::from_flat_f32(gather(contig.data_f32(), indices, ncols), shape)
        } else {
            Array::from_flat(gather(contig.data(), indices, ncols), shape)
        }
    }

    /// NumPy basic-indexing assignment: ints, slices and tuples of them, with a
    /// scalar or a value broadcastable to the selected shape.
    fn assign_basic(&mut self, key: &Bound<'_, PyAny>, val: &Bound<'_, PyAny>) -> PyResult<()> {
        let unsupported = || {
            pyo3::exceptions::PyTypeError::new_err(format!(
                "Unsupported __setitem__ key type: {}",
                key.get_type().name().map(|s| s.to_string()).unwrap_or_else(|_| "unknown".to_string())
            ))
        };
        let items: Vec<Bound<'_, PyAny>> = match key.downcast::<pyo3::types::PyTuple>() {
            Ok(t) => t.iter().collect(),
            Err(_) => vec![key.clone()],
        };
        if items.len() > self.ndim() {
            return Err(pyo3::exceptions::PyIndexError::new_err("Too many indices"));
        }

        // Positions picked along each axis, and the shape a value must fit.
        let mut picks: Vec<Vec<usize>> = Vec::with_capacity(self.ndim());
        let mut target: Vec<usize> = Vec::new();
        for (axis, &dim) in self.shape.iter().enumerate() {
            let positions: Vec<usize> = match items.get(axis) {
                None => (0..dim).collect(),
                Some(item) => {
                    if let Ok(slice) = item.downcast::<pyo3::types::PySlice>() {
                        slice_positions(&slice.indices(dim as isize)?)
                    } else if item.downcast::<pyo3::types::PyBool>().is_ok() {
                        return Err(unsupported());
                    } else if let Ok(i) = item.extract::<isize>() {
                        let idx = if i < 0 { i + dim as isize } else { i };
                        if idx < 0 || idx >= dim as isize {
                            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                                "Index {} out of bounds for axis {} with size {}",
                                i, axis, dim
                            )));
                        }
                        picks.push(vec![idx as usize]);
                        continue; // an integer drops the axis
                    } else {
                        return Err(unsupported());
                    }
                }
            };
            target.push(positions.len());
            picks.push(positions);
        }

        let count: usize = picks.iter().map(Vec::len).product();
        let values: Vec<f64> = if let Ok(v) = val.extract::<f64>() {
            vec![v; count]
        } else {
            let array = match val.extract::<PyRef<Array>>() {
                Ok(a) => a.clone(),
                Err(_) => val.py().get_type::<Array>().call1((val,))?.extract::<Array>()?,
            };
            array.broadcast_to(target)?.to_vec_f64()
        };
        if count == 0 {
            return Ok(());
        }

        self.make_owned();
        let mut cursor = vec![0usize; picks.len()];
        for value in values {
            let index: Vec<usize> = cursor.iter().zip(&picks).map(|(&c, p)| p[c]).collect();
            let flat = self.flat_index(&index);
            self.set_element_flat(flat, value);
            // Advance the row-major odometer.
            for axis in (0..cursor.len()).rev() {
                cursor[axis] += 1;
                if cursor[axis] < picks[axis].len() {
                    break;
                }
                cursor[axis] = 0;
            }
        }
        Ok(())
    }
}

// ── Python API ───────────────────────────────────────────────────────────────

#[pymethods]
impl Array {
    /// Cast this Array to another dtype. Float targets return an Array;
    /// "bool" returns an ArrayBool mask (nonzero -> True, NaN -> True).
    ///
    /// Examples:
    ///     >>> a = ra.ones(3, 3)
    ///     >>> a32 = a.astype("float32")
    ///     >>> a32.dtype
    ///     'float32'
    ///     >>> m = ra.Array([0.0, 2.5]).astype("bool")
    ///     >>> m.dtype
    ///     'bool'
    pub fn astype(&self, py: Python<'_>, dtype: &str) -> PyResult<PyObject> {
        if dtype == "bool" {
            let contig = self.to_contiguous();
            let data = contig.to_vec_f64();
            let bits: Vec<bool> = data.iter().map(|v| *v != 0.0).collect();
            let mask = ArrayBool::from_bools(&bits, contig.shape.clone());
            return Ok(mask.into_pyobject(py)?.into_any().unbind());
        }
        let out = self.cast_numeric(dtype).map_err(|_| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "Unsupported dtype: '{}'. Supported dtypes: 'bool', 'float32', 'float64'",
                dtype
            ))
        })?;
        Ok(out.into_pyobject(py)?.into_any().unbind())
    }

    /// Convert array to 64-bit double precision.
    pub fn to_f64(&self) -> PyResult<Self> {
        self.cast_numeric("float64")
    }

    /// Convert array to 32-bit single precision.
    pub fn to_f32(&self) -> PyResult<Self> {
        self.cast_numeric("float32")
    }

    /// Unified Constructor: Detects shape automatically from nested Sequences.
    ///
    /// Examples:
    ///     >>> ra.Array([1, 2, 3])          # 1D array, shape [3]
    ///     >>> ra.Array([[1, 2], [3, 4]])    # 2D array, shape [2, 2]
    ///     >>> ra.Array(rm.Vector([1, 2]))   # From Vector
    #[new]
    #[pyo3(signature = (data, **kwargs))]
    pub fn new(
        data: Bound<'_, PyAny>,
        kwargs: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> PyResult<Self> {
        // Tuples are accepted anywhere lists are (numpy-style constructors).
        if let Ok(tup) = data.downcast::<pyo3::types::PyTuple>() {
            let list = pyo3::types::PyList::new(data.py(), tup.iter())?;
            return Self::new(list.into_any(), kwargs);
        }

        // Handshake: If passing a Vector, convert instantly
        if let Ok(v) = data.extract::<PyRef<Vector>>() {
            let d = v.with_slice(|s| s.to_vec());
            let mut out = Self::from_flat(d, vec![v.len_internal()]);
            if let Some(kw) = kwargs {
                if let Ok(Some(dt)) = kw.get_item("dtype") {
                    if let Ok(dt_str) = dt.extract::<String>() {
                        out = out.apply_dtype(Some(&dt_str))?;
                    }
                }
            }
            return Ok(out);
        }

        // Handshake: If passing a Vector32, convert instantly to f32 Array
        if let Ok(v32) = data.extract::<PyRef<crate::vector::Vector32>>() {
            let d = v32.with_slice(|s| s.to_vec());
            let mut out = Self::from_flat_f32(d, vec![v32.len_internal()]);
            if let Some(kw) = kwargs {
                if let Ok(Some(dt)) = kw.get_item("dtype") {
                    if let Ok(dt_str) = dt.extract::<String>() {
                        out = out.apply_dtype(Some(&dt_str))?;
                    }
                }
            }
            return Ok(out);
        }

        // Handshake: If passing another Array, clone (with optional dtype cast)
        if let Ok(a) = data.extract::<PyRef<Array>>() {
            let mut out = a.clone();
            if let Some(kw) = kwargs {
                if let Ok(Some(dt)) = kw.get_item("dtype") {
                    if let Ok(dt_str) = dt.extract::<String>() {
                        out = out.apply_dtype(Some(&dt_str))?;
                    }
                }
            }
            return Ok(out);
        }

        // Fast path: NumPy ndarray (or anything with __array_interface__ / __array__)
        if data.hasattr("__array_interface__").unwrap_or(false)
            || data.hasattr("__array__").unwrap_or(false)
            || data.hasattr("dtype").unwrap_or(false)
        {
            if let Ok(mut arr) = Self::from_numpy(&data) {
                if let Some(kw) = kwargs {
                    if let Ok(Some(dt)) = kw.get_item("dtype") {
                        if let Ok(dt_str) = dt.extract::<String>() {
                            arr = arr.apply_dtype(Some(&dt_str))?;
                        }
                    }
                }
                return Ok(arr);
            }
        }

        // Handle empty case: distinguish [] from [[]]
        if let Ok(list) = data.downcast::<pyo3::types::PyList>() {
            if list.is_empty() {
                let mut out = Self::from_flat(vec![], vec![0, 0]);
                if let Some(kw) = kwargs {
                    if let Ok(Some(dt)) = kw.get_item("dtype") {
                        if let Ok(dt_str) = dt.extract::<String>() {
                            out = out.apply_dtype(Some(&dt_str))?;
                        }
                    }
                }
                return Ok(out);
            }

            // Fast-path: 2D list-of-lists
            if let Ok(first_item) = list.get_item(0) {
                if let Ok(first_row) = first_item.downcast::<pyo3::types::PyList>() {
                    let n_rows = list.len();
                    let n_cols = first_row.len();
                    let mut flat = Vec::with_capacity(n_rows * n_cols);
                    let mut consistent = true;

                    for i in 0..n_rows {
                        if let Ok(row_item) = list.get_item(i) {
                            if let Ok(row) = row_item.downcast::<pyo3::types::PyList>() {
                                if row.len() != n_cols {
                                    consistent = false;
                                    break;
                                }
                                for j in 0..n_cols {
                                    if let Ok(val_item) = row.get_item(j) {
                                        if let Ok(val) = val_item.extract::<f64>() {
                                            flat.push(val);
                                        } else {
                                            consistent = false;
                                            break;
                                        }
                                    } else {
                                        consistent = false;
                                        break;
                                    }
                                }
                            } else {
                                consistent = false;
                                break;
                            }
                        } else {
                            consistent = false;
                            break;
                        }
                    }

                    if consistent {
                        let mut out = Self::from_flat(flat, vec![n_rows, n_cols]);
                        if let Some(kw) = kwargs {
                            if let Ok(Some(dt)) = kw.get_item("dtype") {
                                out = out.apply_dtype(Some(&dt.extract::<String>()?))?;
                            }
                        }
                        return Ok(out);
                    }
                }
            }
        }

        // Generic Recursive Fallback for N-D
        let mut flat_data = Vec::new();
        let mut shape = Vec::new();

        fn walk(
            obj: &Bound<'_, PyAny>,
            flat: &mut Vec<f64>,
            shape: &mut Vec<usize>,
            depth: usize,
        ) -> PyResult<()> {
            if let Ok(list) = obj.downcast::<pyo3::types::PyList>() {
                let len = list.len();
                if shape.len() <= depth {
                    shape.push(len);
                } else if shape[depth] != len {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "Inhomogeneous shape in nested list",
                    ));
                }
                for i in 0..len {
                    walk(&list.get_item(i)?, flat, shape, depth + 1)?;
                }
            } else {
                flat.push(obj.extract::<f64>()?);
            }
            Ok(())
        }

        walk(&data, &mut flat_data, &mut shape, 0)?;
        let mut out = Self::from_flat(flat_data, shape);
        if let Some(kw) = kwargs {
            if let Ok(Some(dt)) = kw.get_item("dtype") {
                out = out.apply_dtype(Some(&dt.extract::<String>()?))?;
            }
        }
        Ok(out)
    }

    // ── Static constructors ───────────────────────────────────────────────

    #[staticmethod]
    #[pyo3(name = "zeros", signature = (*shape, **kwargs))]
    pub fn zeros_py(
        shape: Vec<usize>,
        kwargs: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> PyResult<Self> {
        crate::alloc::checked_len(&shape)?;
        let mut arr = Self::zeros_internal(&shape);
        if let Some(kw) = kwargs {
            if let Ok(Some(dt)) = kw.get_item("dtype") {
                arr = arr.apply_dtype(Some(&dt.extract::<String>()?))?;
            }
        }
        Ok(arr)
    }

    /// Create a new N-dimensional Array filled with ones.
    #[staticmethod]
    #[pyo3(name = "ones", signature = (*shape, **kwargs))]
    pub fn ones_py(
        shape: Vec<usize>,
        kwargs: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> PyResult<Self> {
        crate::alloc::checked_len(&shape)?;
        let mut arr = Self::ones_internal(&shape);
        if let Some(kw) = kwargs {
            if let Ok(Some(dt)) = kw.get_item("dtype") {
                arr = arr.apply_dtype(Some(&dt.extract::<String>()?))?;
            }
        }
        Ok(arr)
    }

    /// Create a new N-dimensional Array filled with a scalar value.
    ///
    /// Syntax: `Array.full(dim1, dim2, ..., val)`
    #[staticmethod]
    #[pyo3(signature = (*args))]
    pub fn full(args: &Bound<'_, pyo3::types::PyTuple>) -> PyResult<Self> {
        let n_args = args.len();
        if n_args < 2 {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "full() requires at least 1 dimension and a value",
            ));
        }
        let val = args.get_item(n_args - 1)?.extract::<f64>()?;
        let mut shape = Vec::with_capacity(n_args - 1);
        for i in 0..n_args - 1 {
            shape.push(args.get_item(i)?.extract::<usize>()?);
        }
        crate::alloc::checked_len(&shape)?;
        Ok(Self::full_internal(&shape, val))
    }

    /// Create a 2D identity matrix of size N x N.
    ///
    /// Examples:
    ///     >>> ra.Array.eye(3)
    ///     Array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    #[staticmethod]
    pub fn eye(n: usize) -> PyResult<Self> {
        crate::alloc::checked_len(&[n, n])?;
        Ok({
        let mut data = vec![0.0; n * n];
        for i in 0..n {
            data[i * n + i] = 1.0;
        }
        Self::from_flat(data, vec![n, n])
        })
    }

    #[staticmethod]
    #[pyo3(signature = (*shape, seed = None))]
    pub fn randn(shape: Vec<usize>, seed: Option<u64>) -> PyResult<Self> {
        crate::alloc::checked_len(&shape)?;
        Ok({
        let n: usize = shape.iter().product();
        let seed = seed.or_else(crate::rng::next_global_seed);
        Self::from_flat(crate::rng::fill_f64(n, &crate::rng::Dist::Normal01, seed), shape)
        })
    }

    #[staticmethod]
    #[pyo3(signature = (*shape, seed = None))]
    pub fn rand_uniform(shape: Vec<usize>, seed: Option<u64>) -> PyResult<Self> {
        crate::alloc::checked_len(&shape)?;
        Ok({
        let n: usize = shape.iter().product();
        let seed = seed.or_else(crate::rng::next_global_seed);
        Self::from_flat(crate::rng::fill_f64(n, &crate::rng::Dist::Uniform01, seed), shape)
        })
    }

    #[staticmethod]
    #[pyo3(name = "rand", signature = (*shape, seed = None))]
    pub fn rand_alias(shape: Vec<usize>, seed: Option<u64>) -> PyResult<Self> {
        Self::rand_uniform(shape, seed)
    }

    /// Seeded uniform — reproducible AND parallel (chunk-subseed engine).
    #[staticmethod]
    pub fn rand_seeded(shape: Vec<usize>, seed: u64) -> PyResult<Self> {
        crate::alloc::checked_len(&shape)?;
        Ok({
        let n: usize = shape.iter().product();
        Self::from_flat(crate::rng::fill_f64(n, &crate::rng::Dist::Uniform01, Some(seed)), shape)
        })
    }

    /// Seeded standard-normal — reproducible AND parallel (chunk-subseed engine).
    #[staticmethod]
    pub fn randn_seeded(shape: Vec<usize>, seed: u64) -> PyResult<Self> {
        crate::alloc::checked_len(&shape)?;
        Ok({
        let n: usize = shape.iter().product();
        Self::from_flat(crate::rng::fill_f64(n, &crate::rng::Dist::Normal01, Some(seed)), shape)
        })
    }

    #[staticmethod]
    #[pyo3(signature = (low, high, *shape, seed = None))]
    pub fn uniform(low: f64, high: f64, shape: Vec<usize>, seed: Option<u64>) -> PyResult<Self> {
        crate::rng::check_uniform(low, high)?;
        crate::alloc::checked_len(&shape)?;
        Ok({
        let n: usize = shape.iter().product();
        let seed = seed.or_else(crate::rng::next_global_seed);
        Self::from_flat(crate::rng::fill_f64(n, &crate::rng::Dist::UniformRange(low, high), seed), shape)
        })
    }

    #[staticmethod]
    #[pyo3(signature = (loc, scale, *shape, seed = None))]
    pub fn normal(loc: f64, scale: f64, shape: Vec<usize>, seed: Option<u64>) -> PyResult<Self> {
        crate::rng::check_normal(loc, scale)?;
        crate::alloc::checked_len(&shape)?;
        Ok({
        let n: usize = shape.iter().product();
        let seed = seed.or_else(crate::rng::next_global_seed);
        Self::from_flat(crate::rng::fill_f64(n, &crate::rng::Dist::NormalLocScale(loc, scale), seed), shape)
        })
    }

    /// Create a 1D Array with a range of values.
    ///
    /// The values are generated in the interval `[start, stop)` with a step of `step`.
    #[staticmethod]
    pub fn arange(start: f64, stop: f64, step: f64) -> PyResult<Self> {
        if step == 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err("step=0"));
        }
        let n = ((stop - start) / step).ceil().max(0.0) as usize;
        crate::alloc::check_fits::<f64>(n)?;
        let data: Vec<f64> = (0..n).map(|i| start + i as f64 * step).collect();
        Ok(Self::from_flat(data, vec![n]))
    }

    #[staticmethod]
    #[pyo3(name = "range")]
    pub fn range_py(start: f64, stop: f64, step: f64) -> PyResult<Self> {
        Self::arange(start, stop, step)
    }

    #[staticmethod]
    pub fn linspace(start: f64, stop: f64, n: usize) -> PyResult<Self> {
        crate::alloc::check_fits::<f64>(n)?;
        Ok({
        if n == 0 {
            return Ok(Self::from_flat(vec![], vec![0]));
        }
        if n == 1 {
            return Ok(Self::from_flat(vec![start], vec![1]));
        }
        let step = (stop - start) / (n - 1) as f64;
        let data: Vec<f64> = (0..n).map(|i| start + i as f64 * step).collect();
        Self::from_flat(data, vec![n])
        })
    }

    /// N-D zeros: shape as list e.g. [2,3,4]
    #[staticmethod]
    pub fn zeros_nd(shape: Vec<usize>) -> PyResult<Self> {
        crate::alloc::checked_len(&shape)?;
        Ok({
        let n: usize = shape.iter().product();
        Self::from_flat(vec![0.0; n], shape)
        })
    }

    #[staticmethod]
    pub fn ones_nd(shape: Vec<usize>) -> PyResult<Self> {
        crate::alloc::checked_len(&shape)?;
        Ok({
        let n: usize = shape.iter().product();
        Self::from_flat(vec![1.0; n], shape)
        })
    }

    // ── Shape / metadata ─────────────────────────────────────────────────

    #[getter]
    pub fn shape<'py>(&self, py: Python<'py>) -> Bound<'py, PyTuple> {
        PyTuple::new(py, &self.shape).unwrap()
    }

    pub fn shape_ref(&self) -> &[usize] {
        &self.shape
    }

    #[getter]
    #[pyo3(name = "ndim")]
    pub fn ndim_py(&self) -> usize {
        self.ndim()
    }

    #[getter]
    pub fn size(&self) -> usize {
        self.len()
    }
    pub fn nrows(&self) -> usize {
        if self.shape.is_empty() {
            0
        } else {
            self.shape[0]
        }
    }
    pub fn ncols(&self) -> usize {
        if self.shape.len() < 2 {
            1
        } else {
            self.shape[1]
        }
    }

    /// Reshape the array to a new shape.
    ///
    /// The total number of elements must remain the same.
    pub fn reshape(&self, new_shape_raw: Vec<isize>) -> PyResult<Self> {
        let total = self.len();
        let mut new_shape: Vec<usize> = Vec::with_capacity(new_shape_raw.len());
        let mut infer_idx: Option<usize> = None;
        let mut known_product: usize = 1;

        for (i, &dim) in new_shape_raw.iter().enumerate() {
            if dim == -1 {
                if infer_idx.is_some() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "Can only infer one dimension (-1)",
                    ));
                }
                infer_idx = Some(i);
                new_shape.push(0); // placeholder
            } else if dim == 0 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "reshape dimension cannot be 0",
                ));
            } else if dim < 0 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    format!("Invalid dimension {} in reshape", dim),
                ));
            } else {
                let d = dim as usize;
                known_product *= d;
                new_shape.push(d);
            }
        }

        if let Some(idx) = infer_idx {
            if known_product == 0 || total % known_product != 0 {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Cannot reshape size {} into {:?}",
                    total, new_shape_raw
                )));
            }
            new_shape[idx] = total / known_product;
        } else {
            let new_n: usize = new_shape.iter().product();
            if new_n != total {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Cannot reshape size {} into {:?}",
                    total, new_shape
                )));
            }
        }

        if self.is_contiguous() {
            let strides = Self::compute_strides(&new_shape);
            Ok(Array {
                storage: self.storage.clone(),
                shape: new_shape,
                strides,
                offset: self.offset,
                dtype: self.dtype.clone(),
            })
        } else {
            self.to_contiguous().reshape(new_shape.iter().map(|&x| x as isize).collect())
        }
    }

    /// Return a flattened 1D view of the array (row-major order).
    ///
    /// Zero-copy when the array is contiguous: the result shares storage with
    /// the original. Non-contiguous input is copied first.
    /// Mutations on either side do not propagate (copy-on-write).
    pub fn flatten(&self) -> Self {
        let n = self.len();
        if self.is_contiguous() {
            Self {
                storage: self.storage.clone(),
                shape: vec![n],
                strides: vec![1],
                offset: self.offset,
                dtype: self.dtype.clone(),
            }
        } else {
            self.to_contiguous().flatten()
        }
    }

    /// Remove single-dimensional entries from the shape of an array.
    pub fn squeeze(&self) -> Self {
        let new_shape: Vec<usize> = self.shape.iter().cloned().filter(|&s| s != 1).collect();
        let new_shape = if new_shape.is_empty() {
            vec![1]
        } else {
            new_shape
        };
        let strides = Self::compute_strides(&new_shape);
        Array {
            storage: self.storage.clone(),
            shape: new_shape,
            strides,
            offset: self.offset,
            dtype: self.dtype.clone(),
        }
    }

    /// Insert a new axis at the specified position.
    pub fn expand_dims(&self, axis: usize) -> PyResult<Self> {
        if axis > self.ndim() {
            return Err(pyo3::exceptions::PyValueError::new_err("axis out of range"));
        }
        let mut new_shape = self.shape.clone();
        new_shape.insert(axis, 1);
        let strides = Self::compute_strides(&new_shape);
        Ok(Array {
            storage: self.storage.clone(),
            shape: new_shape,
            strides,
            offset: self.offset,
            dtype: self.dtype.clone(),
        })
    }

    // ── Indexing ──────────────────────────────────────────────────────────

    pub fn __getitem__(&self, py: Python<'_>, key: Bound<'_, PyAny>) -> PyResult<PyObject> {
        // ====== New patterns (checked before existing logic) ======

        // A 1-D mask with one entry per row keeps those rows of a matrix.
        if self.ndim() == 2 {
            let rows = if let Ok(m) = key.extract::<PyRef<ArrayBool>>() {
                (m.shape.len() == 1 && m.len() == self.shape[0]).then(|| m.true_indices())
            } else if let Ok(m) = key.extract::<PyRef<VectorBool>>() {
                let mask = ArrayBool::from_words(m.words().to_vec(), vec![m.__len__()]);
                if mask.len() != self.shape[0] {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "Boolean mask length {} != number of rows {}",
                        mask.len(),
                        self.shape[0]
                    )));
                }
                Some(mask.true_indices())
            } else {
                None
            };
            if let Some(rows) = rows {
                let selected = py.allow_threads(|| self.take_rows(&rows));
                return Ok(selected.into_pyobject(py)?.into_any().unbind());
            }
        } else if let Ok(m) = key.extract::<PyRef<VectorBool>>() {
            let mask = ArrayBool::from_words(m.words().to_vec(), vec![m.__len__()]);
            if mask.len() != self.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Boolean mask length {} != array size {}",
                    mask.len(),
                    self.len()
                )));
            }
            let selected = ArrayBool::compact_array_by_mask(self, &mask);
            return Ok(selected.into_pyobject(py)?.into_any().unbind());
        }

        // Pattern F — ArrayBool mask: X[mask] → 1D array of selected elements.
        // Word-driven compaction: walks only set bits, borrows the source
        // slice — no full to_vec_f64() copy of the array.
        if let Ok(m) = key.extract::<PyRef<ArrayBool>>() {
            if m.len() != self.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Boolean mask length {} != array size {}",
                    m.len(),
                    self.len()
                )));
            }
            let sel = ArrayBool::compact_array_by_mask(self, &m);
            return Ok(sel
                .into_pyobject(py)?
                .into_any()
                .unbind());
        }

        // Pattern E — Ellipsis: X[...]
        let ellipsis = py.Ellipsis();
        if key.is(&ellipsis) {
            return Ok(self.clone().into_pyobject(py)?.into_any().unbind());
        }

        // ── List indexing selects along the first axis (1-D and 2-D) ──
        if self.ndim() == 1 || self.ndim() == 2 {

        // Pattern A — Boolean mask: X[mask]
        if let Ok(list) = key.downcast::<pyo3::types::PyList>() {
            if !list.is_empty() {
                if let Ok(mask) = list
                    .iter()
                    .map(|item| item.extract::<bool>())
                    .collect::<PyResult<Vec<bool>>>()
                {
                    if mask.len() != self.shape[0] {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Boolean mask length {} != number of rows {}",
                            mask.len(),
                            self.shape[0]
                        )));
                    }
                    let indices: Vec<usize> = mask
                        .iter()
                        .enumerate()
                        .filter(|(_, &b)| b)
                        .map(|(i, _)| i)
                        .collect();
                    return Ok(self.take_rows(&indices).into_pyobject(py)?.into_any().unbind());
                }
            }
        }

        // Pattern B — Integer array / fancy row indexing: X[[1, 3, 5]]
        if let Ok(list) = key.downcast::<pyo3::types::PyList>() {
            if !list.is_empty() {
                if let Ok(raw) = list
                    .iter()
                    .map(|item| item.extract::<isize>())
                    .collect::<PyResult<Vec<isize>>>()
                {
                    let nrows = self.shape[0] as isize;
                    let mut indices = Vec::with_capacity(raw.len());
                    for &i in &raw {
                        let idx = if i < 0 { i + nrows } else { i };
                        if idx < 0 || idx >= nrows {
                            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                                "Index {} out of bounds for rows {}",
                                i,
                                self.shape[0]
                            )));
                        }
                        indices.push(idx as usize);
                    }
                    return Ok(self.take_rows(&indices).into_pyobject(py)?.into_any().unbind());
                }
            }
        }
        }

        // ── 2D-specific patterns (guarded) ──
        if self.ndim() == 2 {

        // Pattern C — NumPy ndarray key: X[np.array([...])]
        if let Ok(flat) = key.call_method0("flatten") {
            if let Ok(py_list) = flat.call_method0("tolist") {
                if let Ok(list) = py_list.downcast::<pyo3::types::PyList>() {
                    if !list.is_empty() {
                        // Try bools first (Pattern A)
                        if let Ok(mask) = list
                            .iter()
                            .map(|item| item.extract::<bool>())
                            .collect::<PyResult<Vec<bool>>>()
                        {
                            if mask.len() != self.nrows() {
                                return Err(pyo3::exceptions::PyValueError::new_err(
                                    format!(
                                        "Boolean mask length {} != number of rows {}",
                                        mask.len(),
                                        self.nrows()
                                    ),
                                ));
                            }
                            let indices: Vec<usize> = mask
                                .iter()
                                .enumerate()
                                .filter(|(_, &b)| b)
                                .map(|(i, _)| i)
                                .collect();
                            return Ok(
                                self.take_rows(&indices).into_pyobject(py)?.into_any().unbind()
                            );
                        }
                        // Try integers (Pattern B)
                        if let Ok(raw) = list
                            .iter()
                            .map(|item| item.extract::<isize>())
                            .collect::<PyResult<Vec<isize>>>()
                        {
                            let nrows = self.nrows() as isize;
                            let mut indices = Vec::with_capacity(raw.len());
                            for &i in &raw {
                                let idx = if i < 0 { i + nrows } else { i };
                                if idx < 0 || idx >= nrows {
                                    return Err(pyo3::exceptions::PyIndexError::new_err(
                                        format!(
                                            "Index {} out of bounds for rows {}",
                                            i,
                                            self.nrows()
                                        ),
                                    ));
                                }
                                indices.push(idx as usize);
                            }
                            return Ok(
                                self.take_rows(&indices).into_pyobject(py)?.into_any().unbind()
                            );
                        }
                    }
                }
            }
        }

        // Pattern D — Fancy indexing with tuple keys
        if let Ok(tuple) = key.downcast::<PyTuple>() {
            if tuple.len() == 2 {
                let first = tuple.get_item(0)?;
                let second = tuple.get_item(1)?;
                let second_is_ellipsis = second.is(&ellipsis);
                let first_is_ellipsis = first.is(&ellipsis);

                // D1: (ndarray/list, ...) — fancy row indexing for sklearn
                if second_is_ellipsis {
                    // D1a: (int, ...) — single row access with ellipsis (m[1, ...] == m[1])
                    if let Ok(row_idx) = first.extract::<isize>() {
                        let nrows = self.nrows() as isize;
                        let idx = if row_idx < 0 { row_idx + nrows } else { row_idx };
                        if idx < 0 || idx >= nrows {
                            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                                "Index {} out of bounds for rows {}",
                                row_idx,
                                self.nrows()
                            )));
                        }
                        return Ok(self.take_rows(&[idx as usize]).into_pyobject(py)?.into_any().unbind());
                    }
                    // D1b: (list, ...) — fancy row indexing
                    if let Ok(list) = first.downcast::<pyo3::types::PyList>() {
                        if !list.is_empty() {
                            if let Ok(raw) = list
                                .iter()
                                .map(|item| item.extract::<isize>())
                                .collect::<PyResult<Vec<isize>>>()
                            {
                                let nrows = self.nrows() as isize;
                                let mut indices = Vec::with_capacity(raw.len());
                                for &i in &raw {
                                    let idx = if i < 0 { i + nrows } else { i };
                                    if idx < 0 || idx >= nrows {
                                        return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                                            "Index {} out of bounds for rows {}",
                                            i,
                                            self.nrows()
                                        )));
                                    }
                                    indices.push(idx as usize);
                                }
                                return Ok(self.take_rows(&indices).into_pyobject(py)?.into_any().unbind());
                            }
                        }
                    }
                    // D1c: Try numpy array via flatten + tolist
                    if let Ok(flat) = first.call_method0("flatten") {
                        if let Ok(py_list) = flat.call_method0("tolist") {
                            if let Ok(list) = py_list.downcast::<pyo3::types::PyList>() {
                                if !list.is_empty() {
                                    if let Ok(raw) = list
                                        .iter()
                                        .map(|item| item.extract::<isize>())
                                        .collect::<PyResult<Vec<isize>>>()
                                    {
                                        let nrows = self.nrows() as isize;
                                        let mut indices = Vec::with_capacity(raw.len());
                                        for &i in &raw {
                                            let idx = if i < 0 { i + nrows } else { i };
                                            if idx < 0 || idx >= nrows {
                                                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                                                    "Index {} out of bounds for rows {}",
                                                    i,
                                                    self.nrows()
                                                )));
                                            }
                                            indices.push(idx as usize);
                                        }
                                        return Ok(self.take_rows(&indices).into_pyobject(py)?.into_any().unbind());
                                    }
                                }
                            }
                        }
                    }
                    // D1d: (slice, ...) — row slicing with ellipsis (m[1:3, ...] == m[1:3])
                    if let Ok(row_slice) = first.downcast::<PySlice>() {
                        let si = row_slice.indices(self.nrows() as isize)?;
                        let picked = slice_positions(&si);

                        let nrows_out = picked.len();

                        let mut data = Vec::with_capacity(nrows_out * self.ncols());
                        for &i in &picked {
                            for j in 0..self.ncols() {
                                data.push(self.get(&[i, j]));
                            }
                        }
                        return Ok(Array::from_flat(data, vec![nrows_out, self.ncols()]).into_pyobject(py)?.into_any().unbind());
                    }
                }

                // D2: (slice/..., list/array) — column fancy indexing
                let is_row_slice = first.downcast::<PySlice>().is_ok() || first_is_ellipsis;
                if is_row_slice && !second_is_ellipsis {
                    // Resolve row range
                    let row_range = || -> PyResult<Vec<usize>> {
                        if let Ok(slice) = first.downcast::<PySlice>() {
                            let si = slice.indices(self.nrows() as isize)?;
                            Ok(slice_positions(&si))
                        } else {
                            Ok((0..self.nrows()).collect())
                        }
                    };

                    // D2a: (slice/..., list) — column list (bools or ints)
                    if let Ok(col_list) = second.downcast::<pyo3::types::PyList>() {
                        // Try boolean mask first
                        if let Ok(mask) = col_list
                            .iter()
                            .map(|item| item.extract::<bool>())
                            .collect::<PyResult<Vec<bool>>>()
                        {
                            if mask.len() != self.ncols() {
                                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                    "Boolean mask length {} != number of cols {}",
                                    mask.len(),
                                    self.ncols()
                                )));
                            }
                            let col_indices: Vec<usize> = mask.iter()
                                .enumerate()
                                .filter(|(_, &b)| b)
                                .map(|(i, _)| i)
                                .collect();
                            let rows = row_range()?;
                            let nrows_out = rows.len();
                            let ncols_out = col_indices.len();
                            let mut data = Vec::with_capacity(nrows_out * ncols_out);
                            for &i in &rows {
                                for &j in &col_indices {
                                    data.push(self.get(&[i, j]));
                                }
                            }
                            return Ok(Array::from_flat(data, vec![nrows_out, ncols_out]).into_pyobject(py)?.into_any().unbind());
                        }
                        // Then try integer fancy indexing
                        if let Ok(col_indices) = col_list
                            .iter()
                            .map(|item| item.extract::<usize>())
                            .collect::<PyResult<Vec<usize>>>()
                        {
                            let ncols = self.ncols();
                            for &j in &col_indices {
                                if j >= ncols {
                                    return Err(pyo3::exceptions::PyIndexError::new_err(
                                        format!("Column index {} out of bounds for cols {}", j, ncols),
                                    ));
                                }
                            }
                            let rows = row_range()?;
                            let nrows_out = rows.len();
                            let ncols_out = col_indices.len();
                            let mut data = Vec::with_capacity(nrows_out * ncols_out);
                            for &i in &rows {
                                for &j in &col_indices {
                                    data.push(self.get(&[i, j]));
                                }
                            }
                            let result = Array::from_flat(data, vec![nrows_out, ncols_out]);
                            return Ok(result.into_pyobject(py)?.into_any().unbind());
                        }
                    }

                    // D2b: (slice/..., rm.Array) — column mask via rm.Array
                    if let Ok(col_arr) = second.extract::<PyRef<Array>>() {
                        let n = col_arr.len();
                        if n == self.ncols() {
                            let data = col_arr.to_vec_f64();
                            if data.iter().all(|&x| x == 0.0 || x == 1.0) {
                                let col_indices: Vec<usize> = data.iter()
                                    .enumerate()
                                    .filter(|(_, &v)| v == 1.0)
                                    .map(|(i, _)| i)
                                    .collect();
                                let rows = row_range()?;
                                let nrows_out = rows.len();
                                let ncols_out = col_indices.len();
                                let mut data_out = Vec::with_capacity(nrows_out * ncols_out);
                                for &i in &rows {
                                    for &j in &col_indices {
                                        data_out.push(self.get(&[i, j]));
                                    }
                                }
                                return Ok(Array::from_flat(data_out, vec![nrows_out, ncols_out]).into_pyobject(py)?.into_any().unbind());
                            }
                            let ncols = self.ncols() as isize;
                            let col_indices: Vec<usize> = data.iter()
                                .map(|&v| {
                                    let i = v.round() as isize;
                                    let idx = if i < 0 { i + ncols } else { i };
                                    if idx < 0 || idx >= ncols {
                                        Err(pyo3::exceptions::PyIndexError::new_err(
                                            format!("Column index {} out of bounds for cols {}", i, self.ncols())
                                        ))
                                    } else {
                                        Ok(idx as usize)
                                    }
                                })
                                .collect::<PyResult<Vec<usize>>>()?;
                            let rows = row_range()?;
                            let nrows_out = rows.len();
                            let ncols_out = col_indices.len();
                            let mut data_out = Vec::with_capacity(nrows_out * ncols_out);
                            for &i in &rows {
                                for &j in &col_indices {
                                    data_out.push(self.get(&[i, j]));
                                }
                            }
                            return Ok(Array::from_flat(data_out, vec![nrows_out, ncols_out]).into_pyobject(py)?.into_any().unbind());
                        }
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Array length {} != number of cols {}", n, self.ncols()
                        )));
                    }
                }

                // D3: (..., int) — single column access with ellipsis
                if first_is_ellipsis && second_is_ellipsis == false {
                    if let Ok(col_idx) = second.extract::<isize>() {
                        let ncols = self.ncols() as isize;
                        let j = if col_idx < 0 { col_idx + ncols } else { col_idx };
                        if j < 0 || j >= ncols {
                            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                                "Column index {} out of bounds for cols {}",
                                col_idx,
                                self.ncols()
                            )));
                        }
                        // Extract column j from all rows
                        let mut data = Vec::with_capacity(self.nrows());
                        for i in 0..self.nrows() {
                            data.push(self.get(&[i, j as usize]));
                        }
                        return Ok(Array::from_flat(data, vec![self.nrows()]).into_pyobject(py)?.into_any().unbind());
                    }
                }

                // D4: (..., slice) — column slice with ellipsis
                if first_is_ellipsis {
                    if let Ok(col_slice) = second.downcast::<PySlice>() {
                        let si = col_slice.indices(self.ncols() as isize)?;
                        let picked = slice_positions(&si);
                        
                        let ncols_out = picked.len();
                        
                        let mut data = Vec::with_capacity(self.nrows() * ncols_out);
                        for i in 0..self.nrows() {
                            for &j in &picked {
                                data.push(self.get(&[i, j]));
                            }
                        }
                        return Ok(Array::from_flat(data, vec![self.nrows(), ncols_out]).into_pyobject(py)?.into_any().unbind());
                    }
                }

                // D5: (list, list) — element-wise fancy indexing (m[[0,2], [1,3]] → [m[0,1], m[2,3]])
                if !first_is_ellipsis && !second_is_ellipsis {
                    if let Ok(row_list) = first.downcast::<pyo3::types::PyList>() {
                        if let Ok(col_list) = second.downcast::<pyo3::types::PyList>() {
                            if !row_list.is_empty() && row_list.len() == col_list.len() {
                                let nrows = self.nrows() as isize;
                                let ncols = self.ncols() as isize;
                                let mut rows = Vec::with_capacity(row_list.len());
                                for item in row_list.iter() {
                                    let raw = item.extract::<isize>()?;
                                    let idx = if raw < 0 { raw + nrows } else { raw };
                                    if idx < 0 || idx >= nrows {
                                        return Err(pyo3::exceptions::PyIndexError::new_err(
                                            format!("Row index {} out of bounds for rows {}", raw, self.nrows())
                                        ));
                                    }
                                    rows.push(idx as usize);
                                }
                                let mut cols = Vec::with_capacity(col_list.len());
                                for item in col_list.iter() {
                                    let raw = item.extract::<isize>()?;
                                    let idx = if raw < 0 { raw + ncols } else { raw };
                                    if idx < 0 || idx >= ncols {
                                        return Err(pyo3::exceptions::PyIndexError::new_err(
                                            format!("Column index {} out of bounds for cols {}", raw, self.ncols())
                                        ));
                                    }
                                    cols.push(idx as usize);
                                }
                                let mut data = Vec::with_capacity(rows.len());
                                for (&r, &c) in rows.iter().zip(cols.iter()) {
                                    data.push(self.get(&[r, c]));
                                }
                                return Ok(Array::from_flat(data, vec![rows.len()]).into_pyobject(py)?.into_any().unbind());
                            }
                        }
                    }
                }
            }
        }

        // Pattern F — rm.Array key (boolean mask or fancy indexing)
        if let Ok(arr) = key.extract::<PyRef<Array>>() {
                let data = arr.to_vec_f64();
            // If all values are 0.0 or 1.0 and length matches rows → boolean mask
            if data.len() == self.nrows() && data.iter().all(|&x| x == 0.0 || x == 1.0) {
                let indices: Vec<usize> = data.iter()
                    .enumerate()
                    .filter(|(_, &v)| v == 1.0)
                    .map(|(i, _)| i)
                    .collect();
                return Ok(self.take_rows(&indices).into_pyobject(py)?.into_any().unbind());
            }
            // Otherwise treat as integer fancy indices
            let nrows = self.nrows() as isize;
            let mut indices = Vec::with_capacity(data.len());
            for &v in &data {
                let i = v.round() as isize;
                let idx = if i < 0 { i + nrows } else { i };
                if idx < 0 || idx >= nrows {
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                        "Index {} out of bounds for rows {}", i, self.nrows()
                    )));
                }
                indices.push(idx as usize);
            }
            return Ok(self.take_rows(&indices).into_pyobject(py)?.into_any().unbind());
        }

        // Pattern G — 3-element tuple with ellipsis expansion
        if let Ok(tuple) = key.downcast::<PyTuple>() {
            if tuple.len() == 3 {
                let first = tuple.get_item(0)?;
                let second = tuple.get_item(1)?;
                let third = tuple.get_item(2)?;
                if second.is(&ellipsis) {
                    // G1: (slice, ..., int) — m[1:3, ..., -1]
                    if let Ok(row_slice) = first.downcast::<PySlice>() {
                        if let Ok(col_idx) = third.extract::<isize>() {
                            let si = row_slice.indices(self.nrows() as isize)?;
                            let picked = slice_positions(&si);
                            let ncols = self.ncols() as isize;
                            let j = if col_idx < 0 { col_idx + ncols } else { col_idx };
                            if j < 0 || j >= ncols {
                                return Err(pyo3::exceptions::PyIndexError::new_err("Column index out of bounds"));
                            }
                            let j = j as usize;
                            let nrows_out = picked.len();
                            let mut data = Vec::with_capacity(nrows_out);
                            for &i in &picked {
                                data.push(self.get(&[i, j]));
                            }
                            return Ok(Array::from_flat(data, vec![nrows_out]).into_pyobject(py)?.into_any().unbind());
                        }
                    }
                    // G2: (int, ..., int) — m[0, ..., -1]
                    if let Ok(row_idx) = first.extract::<isize>() {
                        if let Ok(col_idx) = third.extract::<isize>() {
                            let nrows = self.nrows() as isize;
                            let r = if row_idx < 0 { row_idx + nrows } else { row_idx };
                            let ncols = self.ncols() as isize;
                            let c = if col_idx < 0 { col_idx + ncols } else { col_idx };
                            if r < 0 || r >= nrows {
                                return Err(pyo3::exceptions::PyIndexError::new_err("Row index out of bounds"));
                            }
                            if c < 0 || c >= ncols {
                                return Err(pyo3::exceptions::PyIndexError::new_err("Column index out of bounds"));
                            }
                            return Ok(self.get(&[r as usize, c as usize]).into_pyobject(py)?.into_any().unbind());
                        }
                    }
                }
                // G5: (slice, ..., list) — m[0:2, ..., [True,False]] or m[0:2, ..., [1,3]]
                if let Ok(row_slice) = first.downcast::<PySlice>() {
                    if let Ok(col_list) = third.downcast::<pyo3::types::PyList>() {
                        // Try boolean mask
                        if let Ok(mask) = col_list
                            .iter()
                            .map(|item| item.extract::<bool>())
                            .collect::<PyResult<Vec<bool>>>()
                        {
                            if mask.len() != self.ncols() {
                                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                    "Boolean mask length {} != number of cols {}", mask.len(), self.ncols()
                                )));
                            }
                            let col_indices: Vec<usize> = mask.iter()
                                .enumerate().filter(|(_, &b)| b).map(|(i, _)| i).collect();
                            let si = row_slice.indices(self.nrows() as isize)?;
                            let picked = slice_positions(&si);
                            let nrows_out = picked.len();
                            let mut data = Vec::with_capacity(nrows_out * col_indices.len());
                            for &i in &picked {
                                for &j in &col_indices { data.push(self.get(&[i, j])); }
                            }
                            return Ok(Array::from_flat(data, vec![nrows_out, col_indices.len()]).into_pyobject(py)?.into_any().unbind());
                        }
                        // Try integer list
                        if let Ok(col_indices) = col_list.iter().map(|item| item.extract::<usize>()).collect::<PyResult<Vec<usize>>>() {
                            for &j in &col_indices {
                                if j >= self.ncols() {
                                    return Err(pyo3::exceptions::PyIndexError::new_err(format!("Column index {} out of bounds", j)));
                                }
                            }
                            let si = row_slice.indices(self.nrows() as isize)?;
                            let picked = slice_positions(&si);
                            let nrows_out = picked.len();
                            let mut data = Vec::with_capacity(nrows_out * col_indices.len());
                            for &i in &picked {
                                for &j in &col_indices { data.push(self.get(&[i, j])); }
                            }
                            return Ok(Array::from_flat(data, vec![nrows_out, col_indices.len()]).into_pyobject(py)?.into_any().unbind());
                        }
                    }
                }
                // G6: (int, ..., list) — m[0, ..., [1,3]] or m[0, ..., [True,False]]
                if let Ok(row_idx) = first.extract::<isize>() {
                    if let Ok(col_list) = third.downcast::<pyo3::types::PyList>() {
                        let nrows = self.nrows() as isize;
                        let r = if row_idx < 0 { row_idx + nrows } else { row_idx } as usize;
                        if r >= self.nrows() {
                            return Err(pyo3::exceptions::PyIndexError::new_err("Row index out of bounds"));
                        }
                        // Try boolean mask
                        if let Ok(mask) = col_list.iter().map(|item| item.extract::<bool>()).collect::<PyResult<Vec<bool>>>() {
                            if mask.len() != self.ncols() {
                                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                    "Boolean mask length {} != number of cols {}", mask.len(), self.ncols()
                                )));
                            }
                            let col_indices: Vec<usize> = mask.iter().enumerate().filter(|(_, &b)| b).map(|(i, _)| i).collect();
                            let mut data = Vec::with_capacity(col_indices.len());
                            for &j in &col_indices { data.push(self.get(&[r, j])); }
                            return Ok(Array::from_flat(data, vec![col_indices.len()]).into_pyobject(py)?.into_any().unbind());
                        }
                        // Try integer list
                        if let Ok(col_indices) = col_list.iter().map(|item| item.extract::<usize>()).collect::<PyResult<Vec<usize>>>() {
                            for &j in &col_indices {
                                if j >= self.ncols() {
                                    return Err(pyo3::exceptions::PyIndexError::new_err(format!("Column index {} out of bounds", j)));
                                }
                            }
                            let mut data = Vec::with_capacity(col_indices.len());
                            for &j in &col_indices { data.push(self.get(&[r, j])); }
                            return Ok(Array::from_flat(data, vec![col_indices.len()]).into_pyobject(py)?.into_any().unbind());
                        }
                    }
                }
            }
        }

        } // ← end of 2D-specific patterns

        // ====== General ND indexing (fall through) ======

        // Step 1: Parse key into raw_indices with ellipsis expansion
        let raw_indices: Vec<Bound<'_, PyAny>> = if let Ok(tuple) = key.downcast::<PyTuple>() {
            let mut non_ellipsis = 0usize;
            let mut has_ellipsis = false;
            for i in 0..tuple.len() {
                if tuple.get_item(i)?.is(&ellipsis) {
                    has_ellipsis = true;
                } else {
                    non_ellipsis += 1;
                }
            }
            if has_ellipsis {
                if non_ellipsis > self.ndim() {
                    return Err(pyo3::exceptions::PyIndexError::new_err("Too many indices for array"));
                }
                let fill = self.ndim() - non_ellipsis;
                let code = std::ffi::CString::new("slice(None)").unwrap();
                let full_slice = py.eval(&code, None, None)?;
                let mut items = Vec::with_capacity(self.ndim());
                for i in 0..tuple.len() {
                    let item = tuple.get_item(i)?;
                    if item.is(&ellipsis) {
                        for _ in 0..fill {
                            items.push(full_slice.clone());
                        }
                    } else {
                        items.push(item);
                    }
                }
                items
            } else {
                tuple.iter().collect()
            }
        } else if let Ok(list) = key.downcast::<pyo3::types::PyList>() {
            list.iter().collect()
        } else {
            vec![key.clone()]
        };

        if raw_indices.len() > self.ndim() {
            return Err(pyo3::exceptions::PyIndexError::new_err("Too many indices"));
        }

        // Integers and forward slices only need new strides and an offset.
        // Building the list of positions below would cost 8 bytes per row.
        if let Some(view) = self.strided_view(&raw_indices)? {
            return Ok(view.into_pyobject(py)?.into_any().unbind());
        }

        // Step 2: Scan for fancy/boolean indexers
        let mut fancy_axis: Option<usize> = None;
        let mut fancy_indices: Vec<usize> = Vec::new();

        for (i, item) in raw_indices.iter().enumerate() {
            // Try list of ints or bools
            if let Ok(list) = item.downcast::<pyo3::types::PyList>() {
                if !list.is_empty() {
                    // Try bool mask first
                    if let Ok(mask) = list.iter().map(|x| x.extract::<bool>()).collect::<PyResult<Vec<bool>>>() {
                        if mask.len() == self.shape[i] {
                            fancy_axis = Some(i);
                            fancy_indices = mask.iter().enumerate().filter(|(_, &b)| b).map(|(j, _)| j).collect();
                            break;
                        }
                    }
                    // Try int list
                    if let Ok(ints) = list.iter().map(|x| x.extract::<isize>()).collect::<PyResult<Vec<isize>>>() {
                        let dim = self.shape[i] as isize;
                        fancy_indices = ints.iter().map(|&idx| {
                            let r = if idx < 0 { idx + dim } else { idx };
                            r as usize
                        }).collect();
                        if fancy_indices.iter().all(|&j| j < self.shape[i]) {
                            fancy_axis = Some(i);
                            break;
                        }
                    }
                }
            }
            // Try numpy array or rm.Array
            if let Ok(arr) = item.extract::<PyRef<Array>>() {
            let data = arr.to_vec_f64();
                if data.len() == self.shape[i] && data.iter().all(|&x| x == 0.0 || x == 1.0) {
                    fancy_indices = data.iter().enumerate().filter(|(_, &v)| v == 1.0).map(|(j, _)| j).collect();
                } else {
                    let dim = self.shape[i] as isize;
                    fancy_indices = data.iter().map(|&v| {
                        let r = v.round() as isize;
                        (if r < 0 { r + dim } else { r }) as usize
                    }).collect();
                }
                if fancy_indices.iter().all(|&j| j < self.shape[i]) {
                    fancy_axis = Some(i);
                    break;
                }
            }
            // Try numpy array via flatten+tolist
            if let Ok(flat) = item.call_method0("flatten") {
                if let Ok(py_list) = flat.call_method0("tolist") {
                    if let Ok(list) = py_list.downcast::<pyo3::types::PyList>() {
                        if !list.is_empty() {
                            if let Ok(mask) = list.iter().map(|x| x.extract::<bool>()).collect::<PyResult<Vec<bool>>>() {
                                if mask.len() == self.shape[i] {
                                    fancy_indices = mask.iter().enumerate().filter(|(_, &b)| b).map(|(j, _)| j).collect();
                                    fancy_axis = Some(i);
                                    break;
                                }
                            }
                            if let Ok(ints) = list.iter().map(|x| x.extract::<isize>()).collect::<PyResult<Vec<isize>>>() {
                                let dim = self.shape[i] as isize;
                                fancy_indices = ints.iter().map(|&idx| {
                                    let r = if idx < 0 { idx + dim } else { idx };
                                    r as usize
                                }).collect();
                                if fancy_indices.iter().all(|&j| j < self.shape[i]) {
                                    fancy_axis = Some(i);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Step 3: Resolve all axes into selected index lists
        let mut resolved: Vec<Vec<usize>> = Vec::with_capacity(self.ndim());
        let mut is_int_dim = vec![false; self.ndim()];

        for (i, item) in raw_indices.iter().enumerate() {
            let dim_size = self.shape[i];
            if fancy_axis == Some(i) {
                resolved.push(fancy_indices.clone());
            } else if let Ok(slice) = item.downcast::<PySlice>() {
                let s = slice.indices(dim_size as isize)?;
                resolved.push(slice_positions(&s));
            } else {
                let mut idx_val = item.extract::<isize>().map_err(|_| {
                    let ty = item.get_type().name().map(|s| s.to_string()).unwrap_or_default();
                    pyo3::exceptions::PyTypeError::new_err(format!("Expected integer, slice, or list, got {}", ty))
                })?;
                if idx_val < 0 { idx_val += dim_size as isize; }
                if idx_val < 0 || idx_val >= dim_size as isize {
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!("Index {} out of bounds", idx_val)));
                }
                resolved.push(vec![idx_val as usize]);
                is_int_dim[i] = true;
            }
        }

        for i in raw_indices.len()..self.ndim() {
            resolved.push((0..self.shape[i]).collect());
        }

        let out_shape: Vec<usize> = resolved.iter().map(|v| v.len()).collect();
        let has_any_fancy = fancy_axis.is_some();
        let all_int = is_int_dim.iter().all(|&b| b) && raw_indices.len() == self.ndim();

        if all_int && !has_any_fancy {
            let final_indices: Vec<usize> = resolved.iter().map(|v| v[0]).collect();
            return Ok(self.get(&final_indices).into_pyobject(py)?.into_any().unbind());
        }

        // Reversed and empty selections are copied; the rest are views.
        let reversed = !has_any_fancy && resolved.iter().any(|v| v.windows(2).any(|w| w[1] < w[0]));
        if !has_any_fancy && !reversed && out_shape.iter().all(|&n| n > 0) {
            // Pure int/slice → view-based with int squeeze
            let mut new_shape = Vec::new();
            let mut new_strides = Vec::new();
            let mut new_offset = self.offset as isize;

            for i in 0..self.ndim() {
                let dim_idx = &resolved[i];
                let start = dim_idx[0];
                let step = if dim_idx.len() > 1 { dim_idx[1].wrapping_sub(start) } else { 1 };
                new_offset += (start as isize) * self.strides[i];
                if is_int_dim[i] {
                    continue;
                }
                new_shape.push(dim_idx.len());
                new_strides.push(self.strides[i] * step as isize);
            }

            return Ok(Array {
                storage: self.storage.clone(),
                shape: new_shape,
                strides: new_strides,
                offset: new_offset as usize,
                dtype: self.dtype.clone(),
            }.into_pyobject(py)?.into_any().unbind());
        }

        // Copy-based Cartesian product, squeeze int dims
        let out_size: usize = out_shape.iter().product();
        if self.is_f32() {
            let mut data = Vec::with_capacity(out_size);
            let mut nd_idx = vec![0usize; self.ndim()];
            for flat in 0..out_size {
                let mut remaining = flat;
                for d in (0..self.ndim()).rev() {
                    nd_idx[d] = remaining % out_shape[d];
                    remaining /= out_shape[d];
                }
                nd_idx = resolved.iter().enumerate().map(|(d, idxs)| idxs[nd_idx[d]]).collect();
                data.push(self.get_f32(&nd_idx));
            }
            let squeezed: Vec<usize> = (0..self.ndim())
                .filter(|&i| !is_int_dim[i])
                .map(|i| out_shape[i])
                .collect();
            Ok(Array::from_flat_f32(data, squeezed).into_pyobject(py)?.into_any().unbind())
        } else {
            let mut data = Vec::with_capacity(out_size);
            let mut nd_idx = vec![0usize; self.ndim()];
            for flat in 0..out_size {
                let mut remaining = flat;
                for d in (0..self.ndim()).rev() {
                    nd_idx[d] = remaining % out_shape[d];
                    remaining /= out_shape[d];
                }
                nd_idx = resolved.iter().enumerate().map(|(d, idxs)| idxs[nd_idx[d]]).collect();
                data.push(self.get(&nd_idx));
            }
            let squeezed: Vec<usize> = (0..self.ndim())
                .filter(|&i| !is_int_dim[i])
                .map(|i| out_shape[i])
                .collect();
            Ok(Array::from_flat(data, squeezed).into_pyobject(py)?.into_any().unbind())
        }
    }

    #[inline]
    pub fn set_element_flat(&mut self, fi: usize, val: f64) {
        match &mut self.storage {
            ArrayStorage::Inline(d, _) => d[fi] = val,
            ArrayStorage::Heap(arc) => {
                std::sync::Arc::get_mut(arc).unwrap()[fi] = val;
            }
            ArrayStorage::InlineF32(d, _) => d[fi] = val as f32,
            ArrayStorage::HeapF32(arc) => {
                std::sync::Arc::get_mut(arc).unwrap()[fi] = val as f32;
            }
        }
    }

    pub fn __setitem__(&mut self, key: Bound<'_, PyAny>, val: Bound<'_, PyAny>) -> PyResult<()> {
        // Step 0: ArrayBool mask — arr[mask] = scalar (element-wise scatter)
        if let Ok(m) = key.extract::<PyRef<ArrayBool>>() {
            if m.len() != self.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Boolean mask length {} != array size {}",
                    m.len(),
                    self.len()
                )));
            }
            if let Ok(scalar) = val.extract::<f64>() {
                self.make_owned();
                for i in 0..self.len() {
                    if m.get_bit(i) {
                        self.set_element_flat(i, scalar);
                    }
                }
                return Ok(());
            }
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "Expected scalar for value with ArrayBool mask",
            ));
        }

        // Step 1: Fancy indexing via list (checked BEFORE scalar path)
        if let Ok(list) = key.downcast::<pyo3::types::PyList>() {
            if !list.is_empty() {
                // 1a: Boolean mask — key list of bools
                if let Ok(mask) = list
                    .iter()
                    .map(|item| item.extract::<bool>())
                    .collect::<PyResult<Vec<bool>>>()
                {
                    if mask.len() != self.nrows() {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Boolean mask length {} != number of rows {}",
                            mask.len(),
                            self.nrows()
                        )));
                    }
                    let row_indices: Vec<usize> = mask
                        .iter()
                        .enumerate()
                        .filter(|(_, &b)| b)
                        .map(|(i, _)| i)
                        .collect();

                    if let Ok(scalar) = val.extract::<f64>() {
                        self.make_owned();
                        for &r in &row_indices {
                            for j in 0..self.ncols() {
                                let fi = self.flat_index(&[r, j]);
                                self.set_element_flat(fi, scalar);
                            }
                        }
                        return Ok(());
                    }
                    if let Ok(arr_val) = val.extract::<PyRef<Array>>() {
                        if arr_val.nrows() != row_indices.len() {
                            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                "Value rows {} != selected rows {}",
                                arr_val.nrows(),
                                row_indices.len()
                            )));
                        }
                        self.make_owned();
                        for (k, &r) in row_indices.iter().enumerate() {
                            for j in 0..self.ncols() {
                                let fi = self.flat_index(&[r, j]);
                                let v = arr_val.get(&[k, j]);
                                self.set_element_flat(fi, v);
                            }
                        }
                        return Ok(());
                    }
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Expected scalar or Array for value with boolean mask",
                    ));
                }

                // 1b: Integer list — fancy row assignment
                if let Ok(raw) = list
                    .iter()
                    .map(|item| item.extract::<isize>())
                    .collect::<PyResult<Vec<isize>>>()
                {
                    let nrows = self.nrows() as isize;
                    let mut row_indices = Vec::with_capacity(raw.len());
                    for &i in &raw {
                        let idx = if i < 0 { i + nrows } else { i };
                        if idx < 0 || idx >= nrows {
                            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                                "Index {} out of bounds for rows {}",
                                i,
                                self.nrows()
                            )));
                        }
                        row_indices.push(idx as usize);
                    }

                    if let Ok(scalar) = val.extract::<f64>() {
                        self.make_owned();
                        for &r in &row_indices {
                            for j in 0..self.ncols() {
                                let fi = self.flat_index(&[r, j]);
                                self.set_element_flat(fi, scalar);
                            }
                        }
                        return Ok(());
                    }
                    if let Ok(arr_val) = val.extract::<PyRef<Array>>() {
                        if arr_val.nrows() != row_indices.len() {
                            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                "Value rows {} != selected rows {}",
                                arr_val.nrows(),
                                row_indices.len()
                            )));
                        }
                        self.make_owned();
                        for (k, &r) in row_indices.iter().enumerate() {
                            for j in 0..self.ncols() {
                                let fi = self.flat_index(&[r, j]);
                                let v = arr_val.get(&[k, j]);
                                self.set_element_flat(fi, v);
                            }
                        }
                        return Ok(());
                    }
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Expected scalar or Array for value with fancy index",
                    ));
                }
            }
        }

        // Step 2: basic indexing — ints, slices and tuples of them
        self.assign_basic(&key, &val)
    }

    /// Public take() method — mirrors np.take / ndarray.take
    #[pyo3(signature = (key, axis=None))]
    pub fn take(&self, key: Bound<'_, PyAny>, axis: Option<isize>) -> PyResult<Self> {
        // Selection works on the first axis, so bring the requested one there.
        if let Some(axis) = axis {
            let ax = self.split_at_axis(axis)?.0 as isize;
            if ax != 0 {
                let moved = self.swapaxes_internal(0, ax)?;
                return moved.take(key, None)?.swapaxes_internal(0, ax);
            }
        }
        // Try Python list of ints
        if let Ok(list) = key.downcast::<pyo3::types::PyList>() {
            if let Ok(raw) = list
                .iter()
                .map(|item| item.extract::<isize>())
                .collect::<PyResult<Vec<isize>>>()
            {
                let nrows = self.nrows() as isize;
                let mut indices = Vec::with_capacity(raw.len());
                for &i in &raw {
                    let idx = if i < 0 { i + nrows } else { i };
                    if idx < 0 || idx >= nrows {
                        return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                            "Index {} out of bounds for rows {}",
                            i,
                            self.nrows()
                        )));
                    }
                    indices.push(idx as usize);
                }
                return Ok(self.take_rows(&indices));
            }
        }
        // Try numpy array via flatten + tolist
        if let Ok(flat) = key.call_method0("flatten") {
            if let Ok(py_list) = flat.call_method0("tolist") {
                if let Ok(list) = py_list.downcast::<pyo3::types::PyList>() {
                    if let Ok(raw) = list
                        .iter()
                        .map(|item| item.extract::<isize>())
                        .collect::<PyResult<Vec<isize>>>()
                    {
                        let nrows = self.nrows() as isize;
                        let mut indices = Vec::with_capacity(raw.len());
                        for &i in &raw {
                            let idx = if i < 0 { i + nrows } else { i };
                            if idx < 0 || idx >= nrows {
                                return Err(pyo3::exceptions::PyIndexError::new_err(
                                    format!(
                                        "Index {} out of bounds for rows {}",
                                        i,
                                        self.nrows()
                                    ),
                                ));
                            }
                            indices.push(idx as usize);
                        }
                        return Ok(self.take_rows(&indices));
                    }
                }
            }
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "Expected a list or numpy array of integers",
        ))
    }

    pub fn get_row(&self, i: usize) -> PyResult<Vec<f64>> {
        if self.ndim() < 2 {
            return Err(pyo3::exceptions::PyValueError::new_err("Not 2-D"));
        }
        if i >= self.nrows() {
            return Err(pyo3::exceptions::PyIndexError::new_err("Row out of bounds"));
        }
        let c = self.ncols();
        Ok((0..c).map(|j| self.get(&[i, j])).collect())
    }

    pub fn get_col(&self, j: usize) -> PyResult<Vec<f64>> {
        if self.ndim() < 2 {
            return Err(pyo3::exceptions::PyValueError::new_err("Not 2-D"));
        }
        if j >= self.ncols() {
            return Err(pyo3::exceptions::PyIndexError::new_err("Col out of bounds"));
        }
        let r = self.nrows();
        Ok((0..r).map(|i| self.get(&[i, j])).collect())
    }

    pub fn slice_rows(&self, start: usize, end: usize) -> PyResult<Self> {
        if self.ndim() < 2 {
            return Err(pyo3::exceptions::PyValueError::new_err("Not 2-D"));
        }
        let end = end.min(self.nrows());
        if start >= end {
            return Err(pyo3::exceptions::PyValueError::new_err("start >= end"));
        }
        let new_offset = self.offset + start * self.strides[0] as usize;
        let mut new_shape = self.shape.clone();
        new_shape[0] = end - start;
        Ok(Array {
            storage: self.storage.clone(),
            shape: new_shape,
            strides: self.strides.clone(),
            offset: new_offset,
            dtype: self.dtype.clone(),
        })
    }

    // ── Conversion ────────────────────────────────────────────────────────

    /// Convert to Python lists, matching NumPy's `ndarray.tolist()`.
    ///
    /// A 1-D array yields a **flat** list; 2-D and above yield nested lists.
    /// `tolist()` is a thin alias of this.
    pub fn to_list(&self, py: Python<'_>) -> PyResult<PyObject> {
        if self.ndim() <= 1 {
            let flat = self.to_vec_f64();
            Ok(PyList::new(py, flat)?.into_any().unbind())
        } else if self.ndim() == 2 {
            let (r, c) = (self.nrows(), self.ncols());
            let d = self.to_vec_f64();
            let rows: Vec<Vec<f64>> = (0..r)
                .into_par_iter()
                .map(|i| d[i * c..(i + 1) * c].to_vec())
                .collect();
            Ok(PyList::new(py, rows)?.into_any().unbind())
        } else {
            let d = self.to_vec_f64();
            Ok(nest_f64(py, &d, &self.shape)?.into_any().unbind())
        }
    }

    /// Check if a 2D array is symmetric (A = A^T).
    pub fn is_symmetric(&self) -> bool {
        if self.ndim() != 2 || self.nrows() != self.ncols() {
            return false;
        }
        let n = self.nrows();
        let d = self.to_vec_f64();
        for i in 0..n {
            for j in 0..i {
                if (d[i * n + j] - d[j * n + i]).abs() > 1e-10 {
                    return false;
                }
            }
        }
        true
    }

    /// Check if a 2D array is positive definite via Cholesky decomposition.
    pub fn is_positive_definite(&self) -> bool {
        self.cholesky_internal().is_ok()
    }

    pub fn normalize(&self, mean: &Bound<'_, PyAny>, std: &Bound<'_, PyAny>) -> PyResult<Self> {
        let centered = self.sub(mean)?;
        centered.div(std)
    }

    pub fn is_prime(&self) -> ArrayBool {
        // Primality is defined for nonnegative integral finite values.
        let bits: Vec<bool> = self.to_vec_f64()
            .iter()
            .map(|&x| crate::scalar::functions::is_prime_f64(x))
            .collect();
        ArrayBool::from_bools(&bits, self.shape.clone())
    }

    /// Alias of [`Array::to_list`], provided to match NumPy's naming.
    pub fn tolist(&self, py: Python<'_>) -> PyResult<PyObject> {
        self.to_list(py)
    }

    pub fn to_flat_list(&self) -> Vec<f64> {
        self.to_vec_f64()
    }

    /// From flat list + shape
    #[staticmethod]
    pub fn from_list(data: Vec<f64>, shape: Vec<usize>) -> PyResult<Self> {
        let n: usize = shape.iter().product();
        if n != data.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "data len {} != shape product {}",
                data.len(),
                n
            )));
        }
        Ok(Self::from_flat(data, shape))
    }

    /// Create a deep copy of the array.
    pub fn copy(&self) -> Self {
        // Gathering a view already makes a new buffer; do not copy that again.
        if !self.is_contiguous() {
            return self.to_contiguous();
        }
        if self.is_f32() {
            let data = self.to_vec_f32();
            Self::from_flat_f32(data, self.shape.clone())
        } else {
            let data = self.to_vec_f64();
            Self::from_flat(data, self.shape.clone())
        }
    }

    /// Zero-copy conversion to Vector.
    ///
    /// If the array is the sole owner of its Heap storage, the data buffer
    /// is moved directly without copying. The array becomes empty after the call.
    /// Falls back to a copy when the buffer is shared or storage is Inline.
    pub fn into_vector(&mut self) -> PyResult<Vector> {
        if self.ndim() > 2 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Cannot convert N-D array to Vector",
            ));
        }
        // Ensure contiguous layout
        if !self.is_contiguous() {
            let contig = self.to_contiguous();
            *self = contig;
        }
        // Zero-copy path: Heap with sole ownership
        if matches!(self.storage, ArrayStorage::Heap(_)) {
            let empty = Self::from_flat(vec![], vec![0, 0]);
            let taken = std::mem::replace(self, empty);
            let n = taken.len();
            if let ArrayStorage::Heap(arc) = taken.storage {
                match std::sync::Arc::try_unwrap(arc) {
                    Ok(v) => return Ok(Vector::new(v)),
                    Err(shared) => {
                        // Shared buffer — one copy, then return
                        return Ok(Vector::new(shared[..n].to_vec()));
                    }
                }
            }
        }
        // Inline or non-Heap fallback
        Ok(Vector::new(self.to_vec_f64()))
    }

    /// Conversion to Vector32 (float32).
    pub fn into_vector32(&mut self) -> PyResult<crate::vector::Vector32> {
        if self.ndim() > 2 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Cannot convert N-D array to Vector32",
            ));
        }
        if !self.is_contiguous() {
            let contig = self.to_contiguous();
            *self = contig;
        }
        if matches!(self.storage, ArrayStorage::HeapF32(_)) {
            let empty = Self::from_flat_f32(vec![], vec![0, 0]);
            let taken = std::mem::replace(self, empty);
            let n = taken.len();
            if let ArrayStorage::HeapF32(arc) = taken.storage {
                match std::sync::Arc::try_unwrap(arc) {
                    Ok(v) => return Ok(crate::vector::Vector32::new(v)),
                    Err(shared) => {
                        return Ok(crate::vector::Vector32::new(shared[..n].to_vec()));
                    }
                }
            }
        }
        Ok(crate::vector::Vector32::new(self.to_vec_f32()))
    }

    // ── Display ───────────────────────────────────────────────────────────

    pub fn __repr__(&self) -> String {
        let contig = self.to_contiguous();
        let d = contig.to_vec_f64();
        let shape = &self.shape;
        let is_f32 = self.is_f32();
        let dtype_suffix = if is_f32 { ", dtype=float32" } else { ", dtype=float64" };

        // NumPy-style format: adaptive precision with scientific notation
        fn fmt_val(v: f64) -> String {
            if v.is_nan() { return "NaN".to_string(); }
            if v.is_infinite() {
                return if v > 0.0 { "inf".to_string() } else { "-inf".to_string() };
            }
            let abs_v = v.abs();
            // Use scientific notation for very small or very large
            if abs_v != 0.0 && (abs_v < 1e-4 || abs_v >= 1e6) {
                format!("{:e}", v)
            } else if abs_v == v && v == v.floor() && abs_v < 1e15 {
                // Integer-looking float: show as "1." not "1.0000"
                format!("{:.1}", v)
            } else {
                // Adaptive: strip trailing zeros, keep at least 1 decimal
                let s = format!("{:.6}", v);
                let s = s.trim_end_matches('0');
                let s = s.trim_end_matches('.');
                if s.contains('.') { s.to_string() } else { format!("{}.", s) }
            }
        }

        if d.is_empty() {
            return format!("Array([]{})", dtype_suffix);
        }

        if shape.is_empty() {
            return format!("Array({}{})", fmt_val(*d.first().unwrap_or(&0.0)), dtype_suffix);
        }

        if shape.len() == 1 {
            let n = shape[0];
            if n <= 10 {
                let formatted_vals: Vec<String> = d.iter().map(|v| fmt_val(*v)).collect();
                return format!("Array([{}]{})", formatted_vals.join(", "), dtype_suffix);
            } else {
                // Truncated: always show decimal to indicate float type
                return format!(
                    "Array([{}, {}, ..., {}, {}], len={}{})",
                    fmt_val(d[0]),
                    fmt_val(d[1]),
                    fmt_val(d[n - 2]),
                    fmt_val(d[n - 1]),
                    n,
                    dtype_suffix
                );
            }
        }

        if shape.len() == 2 {
            let rows = shape[0];
            let cols = shape[1];

            let row_limit = if rows > 6 { 3 } else { rows };
            let col_limit = if cols > 6 { 3 } else { cols };

            let mut s = String::from("Array([\n");

            let format_row = |r: usize| -> String {
                let mut row_vals = Vec::new();
                for c in 0..col_limit {
                    row_vals.push(fmt_val(d[r * cols + c]));
                }
                if cols > 6 {
                    row_vals.push("...".to_string());
                    for c in cols - 3..cols {
                        row_vals.push(fmt_val(d[r * cols + c]));
                    }
                }
                format!("       [{}]", row_vals.join(", "))
            };

            for r in 0..row_limit {
                s.push_str(&format_row(r));
                if r < row_limit - 1 || rows > 6 {
                    s.push_str(",\n");
                }
            }

            if rows > 6 {
                s.push_str("       ...,\n");
                for r in rows - 3..rows {
                    s.push_str(&format_row(r));
                    if r < rows - 1 {
                        s.push_str(",\n");
                    }
                }
            }
            s.push(']');
            s.push_str(dtype_suffix);
            s.push(')');
            return s;
        }

        // 3D+ recursive repr
        fn fmt_nd(d: &[f64], shape: &[usize], indent: usize, fmt_val: &dyn Fn(f64) -> String) -> String {
            if shape.len() == 1 {
                let vals: Vec<String> = d.iter().map(|v| fmt_val(*v)).collect();
                if d.len() <= 10 {
                    return format!("[{}]", vals.join(", "));
                }
                return format!("[{}, {}, ..., {}, {}]", vals[0], vals[1], vals[d.len()-2], vals[d.len()-1]);
            }
            let dim = shape[0];
            let inner_size: usize = shape[1..].iter().product();
            let pad = " ".repeat(indent);
            let mut parts = Vec::new();
            let limit = if dim > 6 { 3 } else { dim };
            for i in 0..limit {
                let sub = &d[i * inner_size..(i + 1) * inner_size];
                parts.push(format!("{}{}", pad, fmt_nd(sub, &shape[1..], indent + 1, fmt_val)));
            }
            if dim > 6 {
                parts.push(format!("{}...", pad));
                for i in dim - 3..dim {
                    let sub = &d[i * inner_size..(i + 1) * inner_size];
                    parts.push(format!("{}{}", pad, fmt_nd(sub, &shape[1..], indent + 1, fmt_val)));
                }
            }
            let bracket_pad = " ".repeat(indent - 1);
            format!("[\n{},\n{}]", parts.join(&format!(",\n")), bracket_pad)
        }
        let body = fmt_nd(&d, &shape, 1, &fmt_val);
        if is_f32 {
            format!("Array({}, dtype=float32)", body)
        } else {
            format!("Array({})", body)
        }
    }

    pub fn __len__(&self) -> usize {
        self.nrows()
    }

    /// The truth of a one-element array. Any other size, empty included,
    /// raises, as it does for a mask.
    pub fn __bool__(&self) -> PyResult<bool> {
        if self.len() == 1 {
            Ok(self.get(&vec![0; self.shape.len()]) != 0.0)
        } else {
            Err(pyo3::exceptions::PyValueError::new_err(format!(
                "The truth value of an Array with {} element(s) is ambiguous; use len() or .size to test for emptiness, or (a != 0).all() / .any()",
                self.len()
            )))
        }
    }
}

/// Recursively nest a flat buffer into Python lists following `shape`.
///
/// Needed for ndim > 2: chunking by `nrows()`/`ncols()` only ever reads the
/// first two dimensions and silently discards every element past them.
fn nest_f64<'py>(
    py: Python<'py>,
    data: &[f64],
    shape: &[usize],
) -> PyResult<Bound<'py, PyList>> {
    if shape.len() <= 1 {
        return PyList::new(py, data);
    }
    let inner: usize = shape[1..].iter().product();
    let mut out = Vec::with_capacity(shape[0]);
    for chunk in data.chunks(inner) {
        out.push(nest_f64(py, chunk, &shape[1..])?);
    }
    PyList::new(py, out)
}
