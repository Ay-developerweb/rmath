//! ArrayBool — bit-packed boolean N-dim array (1 bit per element).
//!
//! Storage is a flat `Vec<u64>` word array over the row-major element order:
//! N bools cost N/8 bytes (8× less than an f64 mask array) and every logical
//! op runs O(N/64) word-parallel. Array comparison dunders return this type
//! instead of an f64 0.0/1.0 array.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use pyo3::types::{PyBool, PyList, PySlice, PyTuple};
use crate::slicing::slice_positions;

use crate::array::core::array::Array;
use crate::vector::core::bool_vector::{
    pack_f32_scalar, pack_f32_zip, pack_f64_scalar, pack_f64_zip, Cmp,
};
use crate::vector::{Vector, Vector32, VectorInt};

#[pyclass(module = "rmath.array", subclass)]
#[derive(Clone, Debug)]
pub struct ArrayBool {
    pub words: Vec<u64>,
    pub shape: Vec<usize>,
}

/// Bit words for `n` values of a predicate, on all threads for large inputs.
fn pack_words(n: usize, value: impl Fn(usize) -> bool + Sync) -> Vec<u64> {
    const PARALLEL_FROM: usize = 250_000;
    let word = |w: usize| {
        let base = w << 6;
        (base..(base + 64).min(n))
            .enumerate()
            .fold(0u64, |bits, (k, i)| bits | ((value(i) as u64) << k))
    };
    let words = n.div_ceil(64);
    if n >= PARALLEL_FROM {
        (0..words).into_par_iter().with_min_len(1024).map(word).collect()
    } else {
        (0..words).map(word).collect()
    }
}

// ── core word-level operations (pure Rust) ──────────────────────────────────

impl ArrayBool {
    #[inline]
    pub fn tail_mask(len: usize) -> u64 {
        let r = len & 63;
        if r == 0 {
            u64::MAX
        } else {
            (1u64 << r) - 1
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn from_words(words: Vec<u64>, shape: Vec<usize>) -> Self {
        Self { words, shape }
    }

    pub fn from_bools(bits: &[bool], shape: Vec<usize>) -> Self {
        let n = bits.len();
        let mut words = vec![0u64; n.div_ceil(64)];
        for (i, &b) in bits.iter().enumerate() {
            if b {
                words[i >> 6] |= 1u64 << (i & 63);
            }
        }
        Self { words, shape }
    }

    /// Pack a numeric array's nonzero elements into bits in a single pass,
    /// reading the native f64/f32 slice directly (no Vec<bool> intermediate,
    /// no f32→f64 upcast). Used by the broadcast comparison fallback.
    pub(crate) fn from_nonzero_array(arr: &Array) -> Self {
        let shape = arr.shape.clone();
        let n = arr.len();
        let mut words = vec![0u64; n.div_ceil(64)];
        if arr.is_f32() && arr.is_contiguous() {
            for (i, &x) in arr.data_f32().iter().enumerate() {
                if x != 0.0 {
                    words[i >> 6] |= 1u64 << (i & 63);
                }
            }
        } else if arr.is_contiguous() {
            for (i, &x) in arr.data().iter().enumerate() {
                if x != 0.0 {
                    words[i >> 6] |= 1u64 << (i & 63);
                }
            }
        } else {
            // Non-contiguous view: borrow via the flat f64 accessor (single
            // gather pass, still no Vec<bool> intermediate).
            let flat = arr.flat_f64();
            for (i, &x) in flat.iter().enumerate() {
                if x != 0.0 {
                    words[i >> 6] |= 1u64 << (i & 63);
                }
            }
        }
        Self { words, shape }
    }

    /// Build an ArrayBool of the same shape by selecting elements of a numeric
    /// array where the corresponding mask bit is set (compaction to 1D).
    pub(crate) fn compact_array_by_mask(arr: &Array, mask: &Self) -> Array {
        debug_assert_eq!(arr.len(), mask.len());
        let cnt = mask.count_ones();
        let mut out: Vec<f64> = Vec::with_capacity(cnt);
        if arr.is_f32() && arr.is_contiguous() {
            let src = arr.data_f32();
            for (wi, &w) in mask.words.iter().enumerate() {
                if w == 0 {
                    continue;
                }
                let base = wi << 6;
                let mut m = w;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    out.push(src[base + b] as f64);
                }
            }
        } else {
            arr.with_slice_f64(|src| {
                for (wi, &w) in mask.words.iter().enumerate() {
                    if w == 0 {
                        continue;
                    }
                    let base = wi << 6;
                    let mut m = w;
                    while m != 0 {
                        let b = m.trailing_zeros() as usize;
                        m &= m - 1;
                        out.push(src[base + b]);
                    }
                }
            });
        }
        if arr.is_f32() {
            // Exact: these values were widened from f32 above.
            return Array::from_flat_f32(out.iter().map(|&v| v as f32).collect(), vec![cnt]);
        }
        Array::from_flat(out, vec![cnt])
    }

    /// `any` (`find` = true) or `all` (`find` = false): the whole mask, or
    /// along one axis of a 2-D mask.
    fn reduce(&self, py: Python<'_>, axis: Option<isize>, find: bool) -> PyResult<PyObject> {
        let Some(axis) = axis else {
            let result = if find { self.any_words() } else { self.all_bits() };
            return Ok(result.into_pyobject(py)?.to_owned().into_any().unbind());
        };
        if self.shape.len() != 2 || !(-2..2).contains(&axis) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "any/all with an axis need a 2-D mask and axis 0, 1, -1 or -2",
            ));
        }
        let (rows, cols) = (self.shape[0], self.shape[1]);
        let bits: Vec<bool> = if axis == 1 || axis == -1 {
            (0..rows)
                .into_par_iter()
                .with_min_len(4096)
                .map(|r| (0..cols).any(|c| self.get_bit(r * cols + c) == find) == find)
                .collect()
        } else {
            (0..cols)
                .into_par_iter()
                .map(|c| (0..rows).any(|r| self.get_bit(r * cols + c) == find) == find)
                .collect()
        };
        let len = bits.len();
        let result = Self::from_bools(&bits, vec![len]);
        Ok(result.into_pyobject(py)?.into_any().unbind())
    }

    /// Indexing of a 2-D or higher mask along its axes, as NumPy does it.
    /// `None` for a 1-D mask or a boolean-mask key.
    fn get_axes(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Option<PyObject>> {
        if self.shape.len() < 2 {
            return Ok(None);
        }
        let items: Vec<Bound<'_, PyAny>> = match key.downcast::<PyTuple>() {
            Ok(t) => t.iter().collect(),
            Err(_) if key.downcast::<PySlice>().is_ok() || key.extract::<isize>().is_ok() => {
                vec![key.clone()]
            }
            Err(_) => return Ok(None),
        };
        if items.len() > self.shape.len() {
            return Err(PyIndexError::new_err("Too many indices"));
        }
        // A run of whole rows is one run of bits.
        if let [item] = items.as_slice() {
            let rows = self.shape[0];
            let width: usize = self.shape[1..].iter().product();
            let run = if let Ok(slice) = item.downcast::<PySlice>() {
                let s = slice.indices(rows as isize)?;
                (s.step == 1 && s.slicelength > 0)
                    .then(|| (s.start as usize, Some(s.slicelength as usize)))
            } else {
                let i: isize = item.extract()?;
                let i = if i < 0 { i + rows as isize } else { i };
                (i >= 0 && i < rows as isize).then_some((i as usize, None))
            };
            if let Some((first, count)) = run {
                let mut shape = self.shape[1..].to_vec();
                if let Some(count) = count {
                    shape.insert(0, count);
                }
                let len = width * count.unwrap_or(1);
                let words = crate::slicing::bit_range(&self.words, first * width, len);
                let picked = Self::from_words(words, shape);
                return Ok(Some(picked.into_pyobject(py)?.into_any().unbind()));
            }
        }

        // Positions picked along each axis; integers drop their axis.
        let mut picks: Vec<Vec<usize>> = Vec::with_capacity(self.shape.len());
        let mut shape = Vec::new();
        for (axis, &dim) in self.shape.iter().enumerate() {
            let Some(item) = items.get(axis) else {
                picks.push((0..dim).collect());
                shape.push(dim);
                continue;
            };
            if let Ok(slice) = item.downcast::<PySlice>() {
                let positions = slice_positions(&slice.indices(dim as isize)?);
                shape.push(positions.len());
                picks.push(positions);
            } else {
                let i: isize = item
                    .extract()
                    .map_err(|_| PyTypeError::new_err("Expected integers or slices"))?;
                let i = if i < 0 { i + dim as isize } else { i };
                if i < 0 || i >= dim as isize {
                    return Err(PyIndexError::new_err("index out of range"));
                }
                picks.push(vec![i as usize]);
            }
        }
        let mut flat = vec![0usize];
        for (positions, &dim) in picks.iter().zip(&self.shape) {
            flat = flat
                .iter()
                .flat_map(|&base| positions.iter().map(move |&p| base * dim + p))
                .collect();
        }
        if shape.is_empty() {
            let value = self.get_bit(flat[0]);
            return Ok(Some(PyBool::new(py, value).to_owned().into_any().unbind()));
        }
        let bits: Vec<bool> = flat.iter().map(|&i| self.get_bit(i)).collect();
        let picked = Self::from_bools(&bits, shape);
        Ok(Some(picked.into_pyobject(py)?.into_any().unbind()))
    }

    pub fn zeros(shape: Vec<usize>) -> Self {
        let n: usize = shape.iter().product();
        Self {
            words: vec![0u64; n.div_ceil(64)],
            shape,
        }
    }

    pub fn full(shape: Vec<usize>, v: bool) -> Self {
        let n: usize = shape.iter().product();
        let w = if v { u64::MAX } else { 0u64 };
        let mut words = vec![w; n.div_ceil(64)];
        if let Some(l) = words.last_mut() {
            *l &= Self::tail_mask(n);
        }
        Self { words, shape }
    }

    #[inline]
    pub fn get_bit(&self, i: usize) -> bool {
        (self.words[i >> 6] >> (i & 63)) & 1 == 1
    }

    #[inline]
    pub fn set_bit(&mut self, i: usize, v: bool) {
        let w = &mut self.words[i >> 6];
        let m = 1u64 << (i & 63);
        if v {
            *w |= m;
        } else {
            *w &= !m;
        }
    }

    pub fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn any_words(&self) -> bool {
        self.words.iter().any(|&w| w != 0)
    }

    pub fn all_bits(&self) -> bool {
        let nwords = self.words.len();
        let len = self.len();
        for (i, &w) in self.words.iter().enumerate() {
            let m = if i == nwords - 1 {
                Self::tail_mask(len)
            } else {
                u64::MAX
            };
            if w & m != m {
                return false;
            }
        }
        true
    }

    pub fn not_owned(&self) -> Self {
        let mut words: Vec<u64> = self.words.iter().map(|w| !w).collect();
        if let Some(l) = words.last_mut() {
            *l &= Self::tail_mask(self.len());
        }
        Self {
            words,
            shape: self.shape.clone(),
        }
    }

    pub fn and_owned(&self, o: &Self) -> Self {
        Self {
            words: self.words.iter().zip(&o.words).map(|(a, b)| a & b).collect(),
            shape: self.shape.clone(),
        }
    }

    pub fn or_owned(&self, o: &Self) -> Self {
        Self {
            words: self.words.iter().zip(&o.words).map(|(a, b)| a | b).collect(),
            shape: self.shape.clone(),
        }
    }

    pub fn xor_owned(&self, o: &Self) -> Self {
        Self {
            words: self.words.iter().zip(&o.words).map(|(a, b)| a ^ b).collect(),
            shape: self.shape.clone(),
        }
    }

    /// Compact: keep bits of `self` where `mask` is set (same length).
    /// Word-driven count-then-fill: no per-element unpack, no Vec<bool>.
    pub(crate) fn compact_by_mask(&self, mask: &Self) -> Self {
        debug_assert_eq!(self.len(), mask.len());
        let cnt: usize = mask.words.iter().map(|w| w.count_ones() as usize).sum();
        let mut out_words = vec![0u64; cnt.div_ceil(64)];
        let mut pos = 0usize;
        for (wi, &mw) in mask.words.iter().enumerate() {
            if mw == 0 {
                continue;
            }
            let sw = self.words.get(wi).copied().unwrap_or(0);
            let mut m = mw;
            while m != 0 {
                let b = m.trailing_zeros() as u32;
                m &= m - 1;
                if (sw >> b) & 1 == 1 {
                    out_words[pos >> 6] |= 1u64 << (pos & 63);
                }
                pos += 1;
            }
        }
        Self {
            words: out_words,
            shape: vec![pos],
        }
    }

    pub fn to_bool_vec(&self) -> Vec<bool> {
        let n = self.len();
        let mut out = Vec::with_capacity(n);
        for (i, &w) in self.words.iter().enumerate() {
            for b in 0..64usize {
                let p = i * 64 + b;
                if p >= n {
                    break;
                }
                out.push((w >> b) & 1 == 1);
            }
        }
        out
    }
}

// ── Array comparison entry points (bit-packed output) ──────────────────────

impl Array {
    /// Scalar comparison → ArrayBool. Delegates to VectorBool's proven AVX2
    /// pack kernels (their 250k parallel crossover is empirically correct on
    /// this class of CPU; a lower threshold regresses mid-size by ~19x).
    pub(crate) fn cmp_scalar_bool(&self, s: f64, op: Cmp) -> ArrayBool {
        let shape = self.shape.clone();
        if self.is_f32() && self.is_contiguous() {
            let vb = pack_f32_scalar(self.data_f32(), op, s);
            ArrayBool::from_words(vb.into_words(), shape)
        } else if !self.is_f32() && self.ndim() == 1 && !self.is_contiguous() {
            self.pack_pred_bool(|x| op.f64(x, s))
        } else {
            let vb = self.with_slice_f64(|d| pack_f64_scalar(d, op, s));
            ArrayBool::from_words(vb.into_words(), shape)
        }
    }

    /// Array vs Array comparison → ArrayBool. Identical-shape contiguous
    /// same-dtype uses the VectorBool AVX2 zip kernel; otherwise broadcasts.
    pub(crate) fn cmp_array_bool(&self, other: &Array, op: Cmp) -> PyResult<ArrayBool> {
        let res_shape = Array::broadcast_shapes(&self.shape, &other.shape)?;

        // Fast path: identical shapes, both contiguous, both same dtype class.
        if self.shape == other.shape {
            if self.is_f32() && other.is_f32() && self.is_contiguous() && other.is_contiguous() {
                let vb = pack_f32_zip(self.data_f32(), other.data_f32(), op);
                return Ok(ArrayBool::from_words(vb.into_words(), res_shape));
            }
            if !self.is_f32() && !other.is_f32() && self.is_contiguous() && other.is_contiguous() {
                let vb = pack_f64_zip(self.data(), other.data(), op);
                return Ok(ArrayBool::from_words(vb.into_words(), res_shape));
            }
        }

        // General path: reuse the tested broadcast machinery to get a numeric
        // 0.0/1.0 array at the broadcast shape, then pack nonzero→bits in a
        // single pass (correctness first — identical semantics to the
        // historical f64 comparison, but no Vec<bool> intermediate).
        let f: fn(f64, f64) -> bool = match op {
            Cmp::Eq => |a, b| a == b,
            Cmp::Ne => |a, b| a != b,
            Cmp::Lt => |a, b| a < b,
            Cmp::Le => |a, b| a <= b,
            Cmp::Gt => |a, b| a > b,
            Cmp::Ge => |a, b| a >= b,
        };
        let f64_arr = self.broadcast_cmp(other, f, "")?;
        Ok(ArrayBool::from_nonzero_array(&f64_arr))
    }

    /// Dispatch a comparison against any supported rhs to an ArrayBool.
    pub(crate) fn cmp_any_bool(&self, rhs: &Bound<'_, PyAny>, op: Cmp) -> PyResult<ArrayBool> {
        if let Ok(s) = rhs.extract::<f64>() {
            return Ok(self.cmp_scalar_bool(s, op));
        }
        if let Ok(s) = rhs.extract::<i64>() {
            return Ok(self.cmp_scalar_bool(s as f64, op));
        }
        if let Ok(other) = rhs.extract::<PyRef<Array>>() {
            return self.cmp_array_bool(&other, op);
        }
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            let arr = Array::from_flat(v.copy_to_vec(), vec![v.len_internal()]);
            return self.cmp_array_bool(&arr, op);
        }
        if let Ok(v32) = rhs.extract::<PyRef<Vector32>>() {
            let vf = v32.to_f64();
            let arr = Array::from_flat(vf.copy_to_vec(), vec![vf.len_internal()]);
            return self.cmp_array_bool(&arr, op);
        }
        if let Ok(vi) = rhs.extract::<PyRef<VectorInt>>() {
            let vf = vi.to_f64();
            let arr = Array::from_flat(vf.copy_to_vec(), vec![vf.len_internal()]);
            return self.cmp_array_bool(&arr, op);
        }
        Err(PyTypeError::new_err("Invalid type for comparison"))
    }

    /// Pack a per-element f64 predicate into an ArrayBool, word-parallel
    /// (one u64 accumulator per 64 elements). No `Vec<bool>`, no Python list —
    /// the predicate writes straight into bit words like the compare kernels.
    pub(crate) fn pack_pred_bool(&self, pred: impl Fn(f64) -> bool + Sync) -> ArrayBool {
        let shape = self.shape.clone();
        let n = self.len();
        let words = if self.is_f32() && self.is_contiguous() {
            let src = self.data_f32();
            pack_words(n, |i| pred(src[i] as f64))
        } else if !self.is_f32() && self.ndim() == 1 && !self.is_contiguous() {
            // Read a column view in place rather than copying it first.
            let (src, offset, stride) =
                (self.storage.as_slice(), self.offset as isize, self.strides[0]);
            pack_words(n, |i| pred(src[(offset + i as isize * stride) as usize]))
        } else {
            self.with_slice_f64(|src| pack_words(n, |i| pred(src[i])))
        };
        ArrayBool::from_words(words, shape)
    }

    pub(crate) fn isnan_bool(&self) -> ArrayBool {
        self.pack_pred_bool(|x| x.is_nan())
    }

    pub(crate) fn isfinite_bool(&self) -> ArrayBool {
        self.pack_pred_bool(|x| x.is_finite())
    }

    pub(crate) fn isinf_bool(&self) -> ArrayBool {
        self.pack_pred_bool(|x| x.is_infinite())
    }
}

// ── Python surface ─────────────────────────────────────────────────────────

#[pymethods]
impl ArrayBool {
    #[new]
    #[pyo3(signature = (data=None))]
    pub fn py_new(data: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        match data {
            None => Ok(Self::zeros(vec![0])),
            Some(d) => {
                if let Ok(v) = d.extract::<PyRef<ArrayBool>>() {
                    return Ok(v.clone());
                }
                if let Ok(npb) = crate::np_guard::extract_np::<PyReadonlyArrayDyn<bool>>(&d) {
                    let shape: Vec<usize> = npb.shape().to_vec();
                    let bits: Vec<bool> = npb.as_array().iter().copied().collect();
                    return Ok(Self::from_bools(&bits, shape));
                }
                if let Ok(bits) = d.extract::<Vec<bool>>() {
                    return Ok(Self::from_bools(&bits, vec![bits.len()]));
                }
                Err(PyTypeError::new_err(
                    "ArrayBool() expects a bool sequence or numpy boolean array",
                ))
            }
        }
    }

    /// A tuple, like `Array.shape`.
    #[getter]
    pub fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.shape)
    }

    #[getter]
    pub fn dtype(&self) -> &'static str {
        "bool"
    }

    #[getter]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    #[getter]
    pub fn size(&self) -> usize {
        self.len()
    }

    /// Number of rows, like `len(Array)`; `size` counts the values.
    pub fn __len__(&self) -> usize {
        self.shape.first().copied().unwrap_or(0)
    }

    /// Yields what `m[i]` returns: bools for a 1-D mask, rows otherwise.
    pub fn __iter__(slf: PyRef<'_, Self>) -> ArrayBoolIter {
        ArrayBoolIter {
            mask: slf.into(),
            index: 0,
        }
    }

    /// `np.asarray(mask)` gives a bool array of the same shape.
    #[pyo3(signature = (dtype=None, copy=None))]
    pub fn __array__(
        &self,
        py: Python<'_>,
        dtype: Option<&Bound<'_, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<PyObject> {
        if copy == Some(false) {
            return Err(PyValueError::new_err(
                "ArrayBool is bit-packed, so NumPy needs a copy",
            ));
        }
        let arr = self.to_numpy(py)?;
        match dtype {
            Some(d) => Ok(arr.bind(py).call_method1("astype", (d,))?.unbind()),
            None => Ok(arr),
        }
    }

    pub fn __contains__(&self, val: bool) -> bool {
        if val {
            self.any_words()
        } else {
            !self.all_bits()
        }
    }

    /// Python truthiness. Only single-element masks convert (spec/numpy
    /// semantics); anything else must use .any() / .all().
    pub fn __bool__(&self) -> PyResult<bool> {
        if self.len() == 1 {
            Ok(self.get_bit(0))
        } else {
            Err(pyo3::exceptions::PyValueError::new_err(format!(
                "The truth value of an ArrayBool with {} element(s) is ambiguous; use .any() or .all()",
                self.len()
            )))
        }
    }

    /// NumPy-style repr: inline for n <= 10, truncated with len= above.
    pub fn __repr__(&self) -> String {
        fn fb(b: bool) -> &'static str {
            if b { "True" } else { "False" }
        }
        let bits = self.to_bool_vec();
        let n = bits.len();
        if self.shape.is_empty() {
            return format!("ArrayBool({}, dtype=bool)", fb(bits.first().copied().unwrap_or(false)));
        }
        if n == 0 {
            return "ArrayBool([], dtype=bool)".to_string();
        }
        if n <= 10 {
            let vals: Vec<&str> = bits.iter().map(|&b| fb(b)).collect();
            format!("ArrayBool([{}], dtype=bool)", vals.join(", "))
        } else {
            format!(
                "ArrayBool([{}, {}, ..., {}, {}], len={}, dtype=bool)",
                fb(bits[0]),
                fb(bits[1]),
                fb(bits[n - 2]),
                fb(bits[n - 1]),
                n
            )
        }
    }

    /// int → bool; slice → ArrayBool; ArrayBool / bool-list / bool-np mask
    /// (equal len) → compacted ArrayBool.
    pub fn __getitem__(&self, index: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            // On a matrix, integers, slices and tuples pick rows and columns.
            if let Some(picked) = self.get_axes(py, index)? {
                return Ok(picked);
            }
            if let Ok(i) = index.extract::<isize>() {
                let len = self.len() as isize;
                let idx = if i < 0 { i + len } else { i };
                if idx < 0 || idx >= len {
                    return Err(PyIndexError::new_err("index out of range"));
                }
                return Ok(PyBool::new(py, self.get_bit(idx as usize))
                    .to_owned()
                    .into_any()
                    .unbind());
            }
            if let Ok(sl) = index.downcast::<PySlice>() {
                let idx = sl.indices(self.len() as isize)?;
                if idx.step == 1 && idx.slicelength > 0 {
                    let len = idx.slicelength as usize;
                    let words = crate::slicing::bit_range(&self.words, idx.start as usize, len);
                    return Ok(ArrayBool::from_words(words, vec![len])
                        .into_pyobject(py)?
                        .into_any()
                        .unbind());
                }
                let (mut i, stop, step) = (idx.start, idx.stop, idx.step);
                let mut bits = Vec::new();
                if step > 0 {
                    while i < stop {
                        bits.push(self.get_bit(i as usize));
                        i += step;
                    }
                } else {
                    while i > stop {
                        if i >= 0 {
                            bits.push(self.get_bit(i as usize));
                        }
                        i += step;
                    }
                }
                return Ok(ArrayBool::from_bools(&bits, vec![bits.len()])
                    .into_pyobject(py)?
                    .into_any()
                    .unbind());
            }
            if let Ok(m) = index.extract::<PyRef<ArrayBool>>() {
                if m.len() != self.len() {
                    return Err(PyValueError::new_err("length mismatch"));
                }
                return Ok(self
                    .compact_by_mask(&m)
                    .into_pyobject(py)?
                    .into_any()
                    .unbind());
            }
            if let Ok(npb) = crate::np_guard::extract_np::<PyReadonlyArrayDyn<bool>>(&index) {
                if let Ok(slice) = npb.as_slice() {
                    if slice.len() != self.len() {
                        return Err(PyValueError::new_err("length mismatch"));
                    }
                    let mw = ArrayBool::from_bools(slice, self.shape.clone());
                    return Ok(self
                        .compact_by_mask(&mw)
                        .into_pyobject(py)?
                        .into_any()
                        .unbind());
                }
            }
            if let Ok(mask) = index.extract::<Vec<bool>>() {
                if mask.len() != self.len() {
                    return Err(PyValueError::new_err("length mismatch"));
                }
                let mw = ArrayBool::from_bools(&mask, self.shape.clone());
                return Ok(self
                    .compact_by_mask(&mw)
                    .into_pyobject(py)?
                    .into_any()
                    .unbind());
            }
            Err(PyTypeError::new_err(
                "__getitem__ requires int, slice or boolean mask",
            ))
        })
    }

    /// Set one element or scatter a scalar over a boolean mask.
    pub fn __setitem__(&mut self, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let len = self.len() as isize;
        let val = value
            .extract::<bool>()
            .map_err(|_| PyTypeError::new_err("Expected bool"))?;

        if let (true, Ok(row)) = (self.shape.len() >= 2, key.extract::<isize>()) {
            let rows = self.shape[0] as isize;
            let row = if row < 0 { row + rows } else { row };
            if row < 0 || row >= rows {
                return Err(PyIndexError::new_err("index out of range"));
            }
            let width: usize = self.shape[1..].iter().product();
            for bit in row as usize * width..(row as usize + 1) * width {
                if val {
                    self.words[bit >> 6] |= 1u64 << (bit & 63);
                } else {
                    self.words[bit >> 6] &= !(1u64 << (bit & 63));
                }
            }
            return Ok(());
        }

        if let Ok(idx) = key.extract::<isize>() {
            let actual = if idx < 0 { idx + len } else { idx };
            if actual < 0 || actual >= len {
                return Err(PyIndexError::new_err("index out of range"));
            }
            self.set_bit(actual as usize, val);
            return Ok(());
        }
        if let Ok(vb) = key.extract::<PyRef<ArrayBool>>() {
            if vb.len() as isize != len {
                return Err(PyValueError::new_err("mask length must match"));
            }
            for i in 0..self.len() {
                if vb.get_bit(i) {
                    self.set_bit(i, val);
                }
            }
            return Ok(());
        }
        if let Ok(mb) = key.extract::<Vec<bool>>() {
            if mb.len() as isize != len {
                return Err(PyValueError::new_err("mask length must match"));
            }
            for (i, &b) in mb.iter().enumerate() {
                if b {
                    self.set_bit(i, val);
                }
            }
            return Ok(());
        }
        Err(PyTypeError::new_err(
            "Index must be int or mask (ArrayBool, list of bool)",
        ))
    }

    pub fn __invert__(&self) -> Self {
        self.not_owned()
    }

    pub fn __and__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Ok(o) = rhs.extract::<PyRef<ArrayBool>>() {
            if o.len() != self.len() {
                return Err(PyValueError::new_err("length mismatch"));
            }
            return Ok(self.and_owned(&o).into_pyobject(py)?.into_any().into());
        }
        if let Ok(s) = rhs.extract::<bool>() {
            return Ok(if s {
                self.clone()
            } else {
                ArrayBool::zeros(self.shape.clone())
            }
            .into_pyobject(py)?
            .into_any()
            .into());
        }
        Err(PyTypeError::new_err("Invalid type for &"))
    }

    pub fn __or__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Ok(o) = rhs.extract::<PyRef<ArrayBool>>() {
            if o.len() != self.len() {
                return Err(PyValueError::new_err("length mismatch"));
            }
            return Ok(self.or_owned(&o).into_pyobject(py)?.into_any().into());
        }
        if let Ok(s) = rhs.extract::<bool>() {
            return Ok(if s {
                ArrayBool::full(self.shape.clone(), true)
            } else {
                self.clone()
            }
            .into_pyobject(py)?
            .into_any()
            .into());
        }
        Err(PyTypeError::new_err("Invalid type for |"))
    }

    pub fn __xor__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Ok(o) = rhs.extract::<PyRef<ArrayBool>>() {
            if o.len() != self.len() {
                return Err(PyValueError::new_err("length mismatch"));
            }
            return Ok(self.xor_owned(&o).into_pyobject(py)?.into_any().into());
        }
        if let Ok(s) = rhs.extract::<bool>() {
            return Ok(if s {
                self.not_owned()
            } else {
                self.clone()
            }
            .into_pyobject(py)?
            .into_any()
            .into());
        }
        Err(PyTypeError::new_err("Invalid type for ^"))
    }

    // All richcmp dunders in ONE block (PyO3 hard rule).
    pub fn __eq__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        self.cmp_py(rhs, Cmp::Eq)
    }
    pub fn __ne__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        self.cmp_py(rhs, Cmp::Ne)
    }
    pub fn __lt__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        self.cmp_py(rhs, Cmp::Lt)
    }
    pub fn __le__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        self.cmp_py(rhs, Cmp::Le)
    }
    pub fn __gt__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        self.cmp_py(rhs, Cmp::Gt)
    }
    pub fn __ge__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        self.cmp_py(rhs, Cmp::Ge)
    }

    pub fn count(&self, value: Option<bool>) -> usize {
        let t = self.count_ones();
        match value {
            None | Some(true) => t,
            Some(false) => self.len() - t,
        }
    }

    /// True if any entry is True. On a 2-D mask, `axis=1` gives one answer
    /// per row and `axis=0` one per column.
    #[pyo3(signature = (axis = None))]
    pub fn any(&self, py: Python<'_>, axis: Option<isize>) -> PyResult<PyObject> {
        self.reduce(py, axis, true)
    }

    /// True if every entry is True. Takes `axis` like `any`.
    #[pyo3(signature = (axis = None))]
    pub fn all(&self, py: Python<'_>, axis: Option<isize>) -> PyResult<PyObject> {
        self.reduce(py, axis, false)
    }

    /// Number of True bits (alias of count(), mirrors VectorBool.sum()).
    pub fn sum(&self) -> usize {
        self.count_ones()
    }

    /// Convert to Python lists of bools, matching NumPy's `ndarray.tolist()`.
    ///
    /// A 1-D array yields a flat list; 2-D and above yield nested lists.
    pub fn tolist(&self, py: Python<'_>) -> PyResult<PyObject> {
        let bits = self.to_bool_vec();
        if self.ndim() <= 1 {
            Ok(PyList::new(py, bits)?.into_any().unbind())
        } else {
            let cols = self.shape.get(1).copied().unwrap_or(1).max(1);
            let rows: Vec<Vec<bool>> = bits.chunks(cols).map(<[bool]>::to_vec).collect();
            Ok(PyList::new(py, rows)?.into_any().unbind())
        }
    }

    pub fn to_numpy(&self, py: Python<'_>) -> PyResult<PyObject> {
        crate::np_guard::require_numpy(py)?;
        let bits = self.to_bool_vec();
        let arr = PyArray1::from_vec(py, bits);
        let reshaped = arr.reshape(numpy::ndarray::IxDyn(&self.shape))?;
        Ok(reshaped.into_any().unbind())
    }

    /// Cast to a numeric Array of 0.0/1.0 (float64 / float32).
    /// Expands the packed words directly into the numeric buffer — no
    /// intermediate Vec<bool> (which would allocate a full n bytes first).
    pub fn astype(&self, dtype: &str) -> PyResult<Array> {
        match dtype {
            "float64" | "f64" | "double" | "float" => {
                let n = self.len();
                let mut data: Vec<f64> = Vec::with_capacity(n);
                for (wi, &w) in self.words.iter().enumerate() {
                    let base = wi << 6;
                    let end = (base + 64).min(n);
                    for p in base..end {
                        data.push(if (w >> (p - base)) & 1 == 1 { 1.0 } else { 0.0 });
                    }
                }
                Ok(Array::from_flat(data, self.shape.clone()))
            }
            "float32" | "f32" | "single" => {
                let n = self.len();
                let mut data: Vec<f32> = Vec::with_capacity(n);
                for (wi, &w) in self.words.iter().enumerate() {
                    let base = wi << 6;
                    let end = (base + 64).min(n);
                    for p in base..end {
                        data.push(if (w >> (p - base)) & 1 == 1 { 1.0 } else { 0.0 });
                    }
                }
                Ok(Array::from_flat_f32(data, self.shape.clone()))
            }
            _ => Err(PyTypeError::new_err(format!(
                "Unsupported dtype '{}' for ArrayBool.astype",
                dtype
            ))),
        }
    }

    /// Flat indices of the true elements (like `numpy.flatnonzero`), as a `VectorInt`.
    pub fn nonzero(&self) -> VectorInt {
        VectorInt::new(self.true_indices().into_iter().map(|i| i as i64).collect())
    }
}

impl ArrayBool {
    /// Flat indices of the true elements, for use inside the crate.
    pub(crate) fn true_indices(&self) -> Vec<usize> {
        let n = self.len();
        let mut out = Vec::with_capacity(self.words.iter().map(|w| w.count_ones() as usize).sum());
        for (wi, &word) in self.words.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let p = (wi << 6) + bits.trailing_zeros() as usize;
                if p >= n {
                    break;
                }
                out.push(p);
                bits &= bits - 1;
            }
        }
        out
    }
}

impl ArrayBool {
    /// Comparison against scalar / ArrayBool / Array / Vector operands.
    fn cmp_py(&self, rhs: &Bound<'_, PyAny>, op: Cmp) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Ok(o) = rhs.extract::<PyRef<ArrayBool>>() {
            if o.len() != self.len() {
                return Err(PyValueError::new_err("length mismatch"));
            }
            let words: Vec<u64> = self
                .words
                .iter()
                .zip(o.words.iter())
                .map(|(&a, &b)| match op {
                    Cmp::Eq => !(a ^ b),
                    Cmp::Ne => a ^ b,
                    Cmp::Lt => !a & b,
                    Cmp::Le => !a | b,
                    Cmp::Gt => a & !b,
                    Cmp::Ge => a | !b,
                })
                .collect();
            let mut out = ArrayBool::from_words(words, self.shape.clone());
            if let Some(l) = out.words.last_mut() {
                *l &= ArrayBool::tail_mask(self.len());
            }
            return Ok(out.into_pyobject(py)?.into_any().into());
        }
        // Numeric scalar / Array / Vector: mask bit compares as 1.0/0.0.
        let f: fn(f64, f64) -> bool = match op {
            Cmp::Eq => |a, b| a == b,
            Cmp::Ne => |a, b| a != b,
            Cmp::Lt => |a, b| a < b,
            Cmp::Le => |a, b| a <= b,
            Cmp::Gt => |a, b| a > b,
            Cmp::Ge => |a, b| a >= b,
        };
        if let Ok(s) = rhs.extract::<f64>() {
            let words = self.mask_cmp_scalar_words(f, s);
            return Ok(ArrayBool::from_words(words, self.shape.clone())
                .into_pyobject(py)?
                .into_any()
                .into());
        }
        if let Ok(s) = rhs.extract::<i64>() {
            let words = self.mask_cmp_scalar_words(f, s as f64);
            return Ok(ArrayBool::from_words(words, self.shape.clone())
                .into_pyobject(py)?
                .into_any()
                .into());
        }
        if let Ok(a) = rhs.extract::<PyRef<Array>>() {
            let flat = a.flat_f64();
            if flat.len() != self.len() {
                return Err(PyValueError::new_err("length mismatch"));
            }
            let xs: Vec<f64> = flat.to_vec();
            let words = self.mask_cmp_slice_words(&xs, f);
            return Ok(ArrayBool::from_words(words, self.shape.clone())
                .into_pyobject(py)?
                .into_any()
                .into());
        }
        Err(PyTypeError::new_err("Expected ArrayBool, number, or Array"))
    }

    /// Compare each mask bit (as 1.0/0.0) against scalar `s`, word-packed.
    fn mask_cmp_scalar_words(&self, f: fn(f64, f64) -> bool, s: f64) -> Vec<u64> {
        let f0 = f(0.0, s);
        let f1 = f(1.0, s);
        let n = self.len();
        let nwords = n.div_ceil(64);
        let mut words = vec![0u64; nwords];
        for wi in 0..nwords {
            let w = self.words[wi];
            let mut acc = 0u64;
            for b in 0..64usize {
                let p = (wi << 6) + b;
                if p >= n {
                    break;
                }
                let bit = (w >> b) & 1 == 1;
                if if bit { f1 } else { f0 } {
                    acc |= 1u64 << b;
                }
            }
            words[wi] = acc;
        }
        words
    }

    /// Compare each mask bit (as 1.0/0.0) against slice `xs`, word-packed.
    fn mask_cmp_slice_words(&self, xs: &[f64], f: fn(f64, f64) -> bool) -> Vec<u64> {
        let n = self.len();
        let nwords = n.div_ceil(64);
        let mut words = vec![0u64; nwords];
        for wi in 0..nwords {
            let w = self.words[wi];
            let base = wi << 6;
            let mut acc = 0u64;
            for b in 0..64usize {
                let p = base + b;
                if p >= n {
                    break;
                }
                let bit = (w >> b) & 1 == 1;
                let bv = if bit { 1.0 } else { 0.0 };
                if f(bv, xs[p]) {
                    acc |= 1u64 << b;
                }
            }
            words[wi] = acc;
        }
        words
    }
}

/// Iterator over the first axis of an ArrayBool.
#[pyclass]
pub struct ArrayBoolIter {
    mask: Py<ArrayBool>,
    index: usize,
}

#[pymethods]
impl ArrayBoolIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<PyObject>> {
        let mask = self.mask.borrow(py);
        let i = self.index;
        if i >= mask.__len__() {
            return Ok(None);
        }
        self.index += 1;
        if mask.shape.len() == 1 {
            let value = PyBool::new(py, mask.get_bit(i));
            return Ok(Some(value.to_owned().into_any().unbind()));
        }
        let width: usize = mask.shape[1..].iter().product();
        let words = crate::slicing::bit_range(&mask.words, i * width, width);
        let row = ArrayBool::from_words(words, mask.shape[1..].to_vec());
        Ok(Some(row.into_pyobject(py)?.into_any().unbind()))
    }
}
