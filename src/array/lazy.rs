use pyo3::prelude::*;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use super::core::Array;
use rayon::prelude::*;
use crate::vector::simd_trig::{cos_batch, exp_batch, sigmoid_batch, sin_batch, tanh_batch};
use crate::array::conversion::npy::NpyKind;

// ─── Ops for Fusion ──────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug)]
pub enum FusedOp {
    Sin, Cos, Exp, Tanh, Abs, Sigmoid,
    AddScalar(f64),
    MulScalar(f64),
    PowScalar(f64),
}

/// Values a fused pipeline handles at a time: small enough to stay in cache, and
/// below the size where the batch kernels start threads of their own.
const FUSE_BLOCK: usize = 2048;

// ─── LazyArray ───────────────────────────────────────────────────────────────

#[derive(Clone, Debug)]
pub enum LazySource {
    File { path: String, format: LazyFormat },
    Memory(Array),
}

#[derive(Clone, Debug)]
pub enum LazyFormat {
    RMath, Csv, Bin,
}

/// A deferred execution pipeline for array operations.
///
/// `LazyArray` records operations (sin, exp, arithmetic) and executes them 
/// in a single parallel pass to maximize cache locality and minimize memory overhead.
///
/// Examples:
///     >>> a = ra.randn(1000, 1000)
///     >>> # Record operations (fused into a single pass)
///     >>> lazy = a.lazy().sin().add(1.0).exp()
///     >>> # Execute the pipeline
///     >>> result = lazy.execute()
#[pyclass(module = "rmath.array")]
#[derive(Clone)]
pub struct LazyArray {
    pub source: LazySource,
    pub recipe: Vec<FusedOp>,
    pub shape:  Option<Vec<usize>>,
}

impl LazyArray {
    pub fn new_from_array(arr: Array) -> Self {
        let shape = Some(arr.shape.clone());
        LazyArray {
            source: LazySource::Memory(arr),
            recipe: Vec::new(),
            shape,
        }
    }

    /// Run every step over one block of at most `FUSE_BLOCK` values.
    /// One pass per step over the block, so each step can use the same SIMD
    /// kernel as the eager method.
    fn apply_block(&self, block: &mut [f64]) {
        let mut scratch = [0.0f64; FUSE_BLOCK];
        let input = &mut scratch[..block.len()];
        for op in &self.recipe {
            match *op {
                FusedOp::Sin => { input.copy_from_slice(block); sin_batch(input, block); }
                FusedOp::Cos => { input.copy_from_slice(block); cos_batch(input, block); }
                FusedOp::Exp => { input.copy_from_slice(block); exp_batch(input, block); }
                FusedOp::Tanh => { input.copy_from_slice(block); tanh_batch(input, block); }
                FusedOp::Sigmoid => { input.copy_from_slice(block); sigmoid_batch(input, block); }
                FusedOp::Abs => block.iter_mut().for_each(|v| *v = v.abs()),
                FusedOp::AddScalar(s) => block.iter_mut().for_each(|v| *v += s),
                FusedOp::MulScalar(s) => block.iter_mut().for_each(|v| *v *= s),
                FusedOp::PowScalar(s) => block.iter_mut().for_each(|v| *v = v.powf(s)),
            }
        }
    }

    fn apply_in_place(&self, data: &mut [f64]) {
        if self.recipe.is_empty() {
            return;
        }
        if data.len() >= crate::array::core::PAR_THRESHOLD {
            data.par_chunks_mut(FUSE_BLOCK).for_each(|block| self.apply_block(block));
        } else {
            data.chunks_mut(FUSE_BLOCK).for_each(|block| self.apply_block(block));
        }
    }
}

#[pymethods]
impl LazyArray {
    #[staticmethod]
    pub fn open(path: String) -> PyResult<Self> {
        let fmt = if path.ends_with(".rmath")     { LazyFormat::RMath }
                  else if path.ends_with(".csv")  { LazyFormat::Csv }
                  else if path.ends_with(".bin")  { LazyFormat::Bin }
                  else {
                      return Err(pyo3::exceptions::PyValueError::new_err(
                          "Unsupported format. Use .rmath / .csv / .bin"));
                  };
        Ok(LazyArray { 
            source: LazySource::File { path, format: fmt }, 
            recipe: Vec::new(),
            shape: None,
        })
    }

    #[staticmethod]
    pub fn open_bin(path: String, rows: usize, cols: usize) -> Self {
        LazyArray {
            source: LazySource::File { path, format: LazyFormat::Bin },
            recipe: Vec::new(),
            shape: Some(vec![rows, cols]),
        }
    }

    pub fn peek(&mut self) -> PyResult<Vec<usize>> {
        if let Some(s) = &self.shape { return Ok(s.clone()); }
        
        match &self.source {
            LazySource::Memory(arr) => {
                let s = arr.shape.clone();
                self.shape = Some(s.clone());
                Ok(s)
            }
            LazySource::File { path, format } => {
                let shape = match format {
                    LazyFormat::RMath => rmath_read_header(path)?,
                    LazyFormat::Csv => {
                        let (r, c) = csv_count_shape(path)?;
                        vec![r, c]
                    }
                    LazyFormat::Bin => return Err(pyo3::exceptions::PyValueError::new_err(
                        ".bin files need explicit shape — use LazyArray.open_bin(path, rows, cols)")),
                };
                self.shape = Some(shape.clone());
                Ok(shape)
            }
        }
    }

    /// Chained Operations (Fused)
    pub fn sin(&self) -> Self {
        let mut new = self.clone();
        new.recipe.push(FusedOp::Sin);
        new
    }
    pub fn cos(&self) -> Self {
        let mut new = self.clone();
        new.recipe.push(FusedOp::Cos);
        new
    }
    pub fn exp(&self) -> Self {
        let mut new = self.clone();
        new.recipe.push(FusedOp::Exp);
        new
    }
    pub fn sigmoid(&self) -> Self {
        let mut new = self.clone();
        new.recipe.push(FusedOp::Sigmoid);
        new
    }
    pub fn add(&self, val: f64) -> Self {
        let mut new = self.clone();
        new.recipe.push(FusedOp::AddScalar(val));
        new
    }
    pub fn mul(&self, val: f64) -> Self {
        let mut new = self.clone();
        new.recipe.push(FusedOp::MulScalar(val));
        new
    }
    pub fn abs(&self) -> Self {
        let mut new = self.clone();
        new.recipe.push(FusedOp::Abs);
        new
    }
    pub fn pow(&self, val: f64) -> Self {
        let mut new = self.clone();
        new.recipe.push(FusedOp::PowScalar(val));
        new
    }

    /// `np.asarray(x)` gives the values, not an object array.
    #[pyo3(signature = (dtype=None, copy=None))]
    pub fn __array__(
        &self,
        py: Python<'_>,
        dtype: Option<&Bound<'_, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<PyObject> {
        let source = self.load()?.into_pyobject(py)?.into_any().unbind();
        crate::np_guard::export(py, source, dtype, copy)
    }

    /// Execution
    pub fn load(&self) -> PyResult<Array> {
        let base_arr = match &self.source {
            LazySource::Memory(arr) => arr.clone(),
            LazySource::File { path, format } => match format {
                LazyFormat::RMath => rmath_load(path)?,
                LazyFormat::Csv   => csv_load(path)?,
                LazyFormat::Bin   => {
                    let s = self.shape.clone().ok_or_else(|| PyErr::new::<pyo3::exceptions::PyValueError, _>("No shape"))?;
                    bin_load(path, s)?
                }
            }
        };

        if self.recipe.is_empty() {
            return Ok(base_arr);
        }

        // Apply fusion — preserve dtype. The steps run in f64 for both.
        let mut data = base_arr.to_vec_f64();
        self.apply_in_place(&mut data);
        if base_arr.is_f32() {
            let out: Vec<f32> = data.into_iter().map(|x| x as f32).collect();
            Ok(Array::from_flat_f32(out, base_arr.shape.clone()))
        } else {
            Ok(Array::from_flat(data, base_arr.shape.clone()))
        }
    }

    /// Execute the fused pipeline and return the result as an Array.
    ///
    /// Example:
    ///     >>> lazy = ra.ones(10, 10).lazy().mul(5).abs()
    ///     >>> arr = lazy.execute()
    pub fn execute(&self) -> PyResult<Array> { self.load() }

    pub fn load_rows(&self, start: usize, end: usize) -> PyResult<Array> {
        match &self.source {
            LazySource::File { path, format } => {
                let mut arr = match format {
                    LazyFormat::Csv   => csv_load_rows(path, start, end)?,
                    LazyFormat::RMath => rmath_load_rows(path, start, end)?,
                    LazyFormat::Bin   => {
                        let shape = self.shape.clone().ok_or_else(|| PyErr::new::<pyo3::exceptions::PyValueError, _>("No shape"))?;
                        bin_load_rows(path, &shape, start, end)?
                    }
                };
                if !self.recipe.is_empty() {
                    let mut data = arr.to_vec_f64();
                    self.apply_in_place(&mut data);
                    arr = Array::from_flat(data, arr.shape.clone());
                }
                Ok(arr)
            }
            LazySource::Memory(arr) => {
                let r = arr.nrows();
                let end = end.min(r);
                if start >= end { return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>("Bounds error")); }
                
                let contig = arr.to_contiguous();
                let c = arr.ncols();
                if contig.is_f32() {
                    let mut data: Vec<f64> = contig.data_f32()[start*c..end*c].iter().map(|&x| x as f64).collect();
                    self.apply_in_place(&mut data);
                    let out: Vec<f32> = data.into_iter().map(|x| x as f32).collect();
                    return Ok(Array::from_flat_f32(out, vec![end-start, c]));
                }
                let mut out_data = contig.data()[start*c..end*c].to_vec();
                self.apply_in_place(&mut out_data);
                Ok(Array::from_flat(out_data, vec![end-start, c]))
            }
        }
    }

    pub fn chunks<'py>(&self, py: Python<'py>, chunk_size: usize) -> PyResult<Bound<'py, PyAny>> {
        let path = match &self.source {
            LazySource::File { path, .. } => path.clone(),
            _ => return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>("Chunking only for files")),
        };
        let fmt = match &self.source {
            LazySource::File { format, .. } => format.clone(),
            _ => unreachable!(),
        };
        let iterator = ChunkIterator {
            path, format: fmt, shape: self.shape.clone(),
            chunk_size, current: 0, total_rows: None,
            recipe: self.recipe.clone(), csv_byte: 0,
        };
        Ok(iterator.into_pyobject(py)?.into_any())
    }

    pub fn sum(&self) -> PyResult<f64> {
        let base_arr = match &self.source {
            LazySource::Memory(arr) => arr.clone(),
            LazySource::File { .. } => self.load()?, // For files, we still load for now
        };

        // Borrow a contiguous f64 array; copy a strided view or a float32 one.
        let data: std::borrow::Cow<'_, [f64]> = if !base_arr.is_f32() && base_arr.is_contiguous() {
            std::borrow::Cow::Borrowed(base_arr.data())
        } else {
            std::borrow::Cow::Owned(base_arr.to_vec_f64())
        };
        let block_sum = |chunk: &[f64]| -> f64 {
            let mut buf = [0.0f64; FUSE_BLOCK];
            let block = &mut buf[..chunk.len()];
            block.copy_from_slice(chunk);
            self.apply_block(block);
            block.iter().sum()
        };

        let total: f64 = if data.len() >= crate::array::core::PAR_THRESHOLD {
            data.par_chunks(FUSE_BLOCK).map(block_sum).sum()
        } else {
            data.chunks(FUSE_BLOCK).map(block_sum).sum()
        };
        Ok(total)
    }

    pub fn __repr__(&self) -> String {
        format!("LazyArray(source={:?}, steps={})", self.source, self.recipe.len())
    }
}

// ─── Iterators ───────────────────────────────────────────────────────────

/// An iterator over chunks of a large dataset.
#[pyclass(module = "rmath.array")]
pub struct ChunkIterator {
    path: String, format: LazyFormat, shape: Option<Vec<usize>>,
    chunk_size: usize, current: usize, total_rows: Option<usize>,
    recipe: Vec<FusedOp>,
    /// Resume byte offset for CSV chunk scanning (avoids O(n^2) re-scans).
    csv_byte: u64,
}

#[pymethods]
impl ChunkIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> { slf }
    fn __next__(&mut self) -> PyResult<Option<Array>> {
        if self.total_rows.is_none() {
            self.total_rows = Some(match self.format {
                LazyFormat::Csv => csv_count_shape(&self.path)?.0,
                LazyFormat::RMath => rmath_read_header(&self.path)?[0],
                LazyFormat::Bin => self.shape.as_ref().unwrap()[0],
            });
        }
        let total = self.total_rows.unwrap();
        if self.current >= total { return Ok(None); }
        let end = (self.current + self.chunk_size).min(total);
        let start = self.current; self.current = end;
        
        let mut chunk = match self.format {
            LazyFormat::Csv => {
                let (arr, next) = csv_load_rows_from(&self.path, start, end, self.csv_byte)?;
                self.csv_byte = next;
                arr
            }
            LazyFormat::RMath => rmath_load_rows(&self.path, start, end)?,
            LazyFormat::Bin => bin_load_rows(&self.path, self.shape.as_ref().unwrap(), start, end)?,
        };
        if !self.recipe.is_empty() {
            let out: Vec<f64> = chunk.data().iter().map(|&x| {
                let mut val = x;
                for op in &self.recipe {
                    match op {
                        FusedOp::Sin => val = val.sin(),
                        FusedOp::Cos => val = val.cos(),
                        FusedOp::Exp => val = val.exp(),
                FusedOp::Tanh => val = fast_tanh(val),
                        FusedOp::Abs => val = val.abs(),
                        FusedOp::Sigmoid => val = 1.0 / (1.0 + (-val).exp()),
                        FusedOp::AddScalar(s) => val += s,
                        FusedOp::MulScalar(s) => val *= s,
                        FusedOp::PowScalar(s) => val = val.powf(*s),
                    }
                }
                val
            }).collect();
            chunk = Array::from_flat(out, chunk.shape.clone());
        }
        Ok(Some(chunk))
    }
}

// Rest of IO... (I will use the original implementation for these to be safe)

/// Memory-mapped array for large out-of-core datasets.
///
/// Reads f64 or f32 data from `.bin` (raw), `.rmath` (v1/v2) and `.npy`
/// files — `open()` reads shape/dtype straight from the header.
#[pyclass(module = "rmath.array")]
pub struct MmapArray {
    pub path: String, pub rows: usize, pub cols: usize,
    shape: Vec<usize>,
    f32_storage: bool,
    data_offset: usize,
    mmap: Option<memmap2::Mmap>,
}

/// Bounds-checked bulk read from a mapped file; byte-level decode keeps any
/// data offset alignment-safe.
fn read_mmap_slice(
    mmap: &memmap2::Mmap, data_offset: usize, start: usize, n: usize,
    f32s: bool, shape: Vec<usize>,
) -> PyResult<Array> {
    let (esize, total) = if f32s { (4usize, n * 4) } else { (8usize, n * 8) };
    let begin = data_offset + start * esize;
    if begin + total > mmap.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyIOError, _>(
            "File truncated: mapped region smaller than header promised"));
    }
    let bytes = unsafe { std::slice::from_raw_parts(mmap.as_ptr().add(begin), total) };
    let data: Vec<f64> = if f32s {
        bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect()
    } else {
        bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
    };
    Ok(Array::from_flat(data, shape))
}

#[pymethods]
impl MmapArray {
    /// Map a raw `.bin` file (no header) with explicit rows/cols.
    #[staticmethod]
    pub fn mmap(path: String, rows: usize, cols: usize) -> PyResult<Self> {
        let file = File::open(&path).map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(e.to_string()))?;
        let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(e.to_string()))?;
        Ok(MmapArray { path, rows, cols, shape: vec![rows, cols], f32_storage: false, data_offset: 0, mmap: Some(mmap) })
    }

    /// Open a `.rmath` or `.npy` file with memory mapping — shape and dtype
    /// come from the file header (no rows/cols needed). Raw `.bin` files
    /// still need `MmapArray.mmap(path, rows, cols)`.
    #[staticmethod]
    pub fn open(path: String) -> PyResult<Self> {
        use std::io::Read as _;
        let err = |m: String| PyErr::new::<pyo3::exceptions::PyIOError, _>(m);
        let mut probe = vec![0u8; 16];
        let (shape, f32_storage, data_offset) = {
            let mut f = File::open(&path).map_err(|e| err(e.to_string()))?;
            let n = f.read(&mut probe).map_err(|e| err(e.to_string()))?;
            probe.truncate(n);
            if probe.starts_with(b"\x93NUMPY") {
                let h = crate::array::conversion::npy::npy_parse_header_prefix(&path)
                    .map_err(|e| err(e))?;
                let f32s = match h.kind {
                    NpyKind::F64 => false,
                    NpyKind::F32 => true,
                    _ => return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                        "mmap supports float32/float64 .npy — use Array.load_npy() for integer/bool files")),
                };
                if h.fortran {
                    return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                        "fortran_order .npy cannot be mmap'd as a flat view"));
                }
                (h.shape, f32s, h.data_start as usize)
            } else if probe.starts_with(b"RMTH") {
                let meta = rmath_read_meta(&path)?;
                (meta.shape, meta.f32, meta.header_len)
            } else {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "Unrecognized file format — for raw .bin use MmapArray.mmap(path, rows, cols)"));
            }
        };
        if shape.is_empty() {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>("0-d arrays not supported"));
        }
        let cols = *shape.last().unwrap();
        let rows: usize = shape.iter().product();
        let rows = if cols == 0 { 0 } else { rows / cols };
        let file = File::open(&path).map_err(|e| err(e.to_string()))?;
        let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| err(e.to_string()))?;
        Ok(MmapArray { path, rows, cols, shape, f32_storage, data_offset, mmap: Some(mmap) })
    }

    /// True file shape (from header, or [rows, cols] for raw .bin).
    #[getter]
    pub fn shape(&self) -> Vec<usize> { self.shape.clone() }

    /// True when the underlying file stores float32 elements.
    #[getter]
    pub fn is_f32(&self) -> bool { self.f32_storage }

    /// `np.asarray(x)` gives the values, not an object array.
    #[pyo3(signature = (dtype=None, copy=None))]
    pub fn __array__(
        &self,
        py: Python<'_>,
        dtype: Option<&Bound<'_, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<PyObject> {
        let source = self.load_all()?.into_pyobject(py)?.into_any().unbind();
        crate::np_guard::export(py, source, dtype, copy)
    }

    pub fn load_all(&self) -> PyResult<Array> {
        let n = self.rows * self.cols;
        read_mmap_slice(self.mmap.as_ref().unwrap(), self.data_offset, 0, n, self.f32_storage, self.shape.clone())
    }
    pub fn get_row(&self, i: usize) -> PyResult<Vec<f64>> {
        Ok(read_mmap_slice(self.mmap.as_ref().unwrap(), self.data_offset, i * self.cols, self.cols, self.f32_storage, vec![self.cols])?.to_vec_f64())
    }
    pub fn get_element(&self, r: usize, c: usize) -> PyResult<f64> {
        Ok(read_mmap_slice(self.mmap.as_ref().unwrap(), self.data_offset, r * self.cols + c, 1, self.f32_storage, vec![1])?.to_vec_f64()[0])
    }
    pub fn chunks<'py>(&self, py: Python<'py>, chunk_size: usize) -> PyResult<Bound<'py, PyAny>> {
        let iter = MmapChunkIterator { path: self.path.clone(), rows: self.rows, cols: self.cols, chunk_size, current: 0, f32_storage: self.f32_storage, data_offset: self.data_offset };
        Ok(iter.into_pyobject(py)?.into_any())
    }
    pub fn load_rows(&self, start: usize, end: usize) -> PyResult<Array> {
        let r = self.rows;
        let c = self.cols;
        let end = end.min(r);
        if start >= end { return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>("Bounds error")); }
        read_mmap_slice(self.mmap.as_ref().unwrap(), self.data_offset, start * c, (end - start) * c, self.f32_storage, vec![end - start, c])
    }
}

#[pyclass(module = "rmath")]
pub struct MmapChunkIterator {
    path: String, rows: usize, cols: usize, chunk_size: usize, current: usize,
    f32_storage: bool, data_offset: usize,
}
#[pymethods]
impl MmapChunkIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> { slf }
    fn __next__(&mut self) -> PyResult<Option<Array>> {
        if self.current >= self.rows { return Ok(None); }
        let end = (self.current + self.chunk_size).min(self.rows);
        let f = File::open(&self.path).map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(e.to_string()))?;
        let mmap = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(e.to_string()))?;
        let n = (end - self.current) * self.cols;
        let chunk = read_mmap_slice(&mmap, self.data_offset, self.current * self.cols, n, self.f32_storage, vec![end - self.current, self.cols])?;
        self.current = end;
        Ok(Some(chunk))
    }
}

// IO HELPERS (Complete)

/// Byte ranges of non-empty, trimmed lines in `buf`.
pub(crate) fn csv_line_ranges(buf: &[u8]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for i in 0..=buf.len() {
        if i == buf.len() || buf[i] == b'\n' {
            let mut s = start;
            let mut e = i;
            while s < e && matches!(buf[s], b' ' | b'\t' | b'\r') { s += 1; }
            while e > s && matches!(buf[e - 1], b' ' | b'\t' | b'\r') { e -= 1; }
            if e > s { out.push((s, e)); }
            start = i + 1;
        }
    }
    out
}

/// Parse one CSV line — bad or missing values become NaN (consistent across
/// every loader: eager, lazy and chunked).
pub(crate) fn csv_parse_row(line: &[u8]) -> Vec<f64> {
    line.split(|&b| b == b',').map(|tok| {
        let mut s = 0;
        let mut e = tok.len();
        while s < e && matches!(tok[s], b' ' | b'\t' | b'\r') { s += 1; }
        while e > s && matches!(tok[e - 1], b' ' | b'\t' | b'\r') { e -= 1; }
        std::str::from_utf8(&tok[s..e]).ok()
            .and_then(|t| t.parse::<f64>().ok())
            .unwrap_or(f64::NAN)
    }).collect()
}

/// Column count from the first (range) line of `buf`.
pub(crate) fn csv_cols(buf: &[u8], first: (usize, usize)) -> usize {
    buf[first.0..first.1].iter().filter(|&&b| b == b',').count() + 1
}

/// Every line must have `cols` fields; reflowing ragged rows would silently
/// move values between rows.
pub(crate) fn csv_check_widths(buf: &[u8], ranges: &[(usize, usize)], cols: usize) -> PyResult<()> {
    match ranges.iter().position(|&r| csv_cols(buf, r) != cols) {
        None => Ok(()),
        Some(i) => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "CSV data row {} has {} fields, expected {cols}",
            i + 1,
            csv_cols(buf, ranges[i])
        ))),
    }
}

/// Read a whole file into memory.
pub(crate) fn read_file_bytes(path: &str) -> PyResult<Vec<u8>> {
    let mut buf = Vec::new();
    File::open(path).map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(e.to_string()))?
        .read_to_end(&mut buf)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(e.to_string()))?;
    Ok(buf)
}

fn csv_count_shape(path: &str) -> PyResult<(usize, usize)> {
    let buf = read_file_bytes(path)?;
    let ranges = csv_line_ranges(&buf);
    if ranges.is_empty() { return Ok((0, 0)); }
    Ok((ranges.len(), csv_cols(&buf, ranges[0])))
}

/// Load rows [start, end) of a CSV — row-parallel parse over byte ranges.
fn csv_load_rows(path: &str, start: usize, end: usize) -> PyResult<Array> {
    let buf = read_file_bytes(path)?;
    let ranges = csv_line_ranges(&buf);
    let s = start.min(ranges.len());
    let e = end.min(ranges.len());
    if s >= e { return Ok(Array::from_flat(Vec::new(), vec![0, 0])); }
    let cols = csv_cols(&buf, ranges[s]);
    csv_check_widths(&buf, &ranges[s..e], cols)?;
    let data: Vec<f64> = ranges[s..e].par_iter()
        .flat_map_iter(|&(a, b)| csv_parse_row(&buf[a..b]))
        .collect();
    let rows = if cols > 0 { data.len() / cols } else { 0 };
    Ok(Array::from_flat(data, vec![rows, cols]))
}

/// Chunked CSV load resuming at byte `from` (must point at row `start`).
/// Returns (chunk, byte offset just past the last consumed line) so the next
/// chunk never re-scans earlier bytes (previously O(n^2) over a file).
fn csv_load_rows_from(path: &str, start: usize, end: usize, from: u64) -> PyResult<(Array, u64)> {
    use std::io::{Seek, SeekFrom};
    let mut f = File::open(path).map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(e.to_string()))?;
    f.seek(SeekFrom::Start(from)).map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(e.to_string()))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(e.to_string()))?;
    let ranges = csv_line_ranges(&buf);
    let take = end.saturating_sub(start).min(ranges.len());
    if take == 0 {
        return Ok((Array::from_flat(Vec::new(), vec![0, 0]), from + buf.len() as u64));
    }
    let cols = csv_cols(&buf, ranges[0]);
    csv_check_widths(&buf, &ranges[..take], cols)?;
    let data: Vec<f64> = ranges[..take].par_iter()
        .flat_map_iter(|&(a, b)| csv_parse_row(&buf[a..b]))
        .collect();
    let rows = if cols > 0 { data.len() / cols } else { 0 };
    let arr = Array::from_flat(data, vec![rows, cols]);
    // resume = just past the last consumed line's newline (or EOF)
    let mut pos = ranges[take - 1].1;
    while pos < buf.len() && buf[pos] != b'\n' { pos += 1; }
    let next = from + pos as u64 + if pos < buf.len() { 1 } else { 0 };
    Ok((arr, next))
}

/// Full header info for .rmath files (v1: f64 data; v2: f32/f64 marker byte).
pub struct RmathMeta { pub shape: Vec<usize>, pub f32: bool, pub header_len: usize }

pub fn rmath_read_meta(path: &str) -> PyResult<RmathMeta> {
    use std::io::Read;
    let ioerr = |m: String| PyErr::new::<pyo3::exceptions::PyIOError, _>(m);
    let mut f = File::open(path).map_err(|e| ioerr(e.to_string()))?;
    let mut h = [0u8; 5];
    f.read_exact(&mut h).map_err(|e| ioerr(e.to_string()))?;
    if &h[0..4] != b"RMTH" {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>("not a .rmath file (bad magic)"));
    }
    let (f32s, ndim, header_len) = match h[4] {
        1 => {
            let mut b = [0u8; 2];
            f.read_exact(&mut b).map_err(|e| ioerr(e.to_string()))?;
            (false, u16::from_le_bytes(b) as usize, 7usize)
        }
        2 => {
            let mut b = [0u8; 3];
            f.read_exact(&mut b).map_err(|e| ioerr(e.to_string()))?;
            let f32s = match b[0] {
                0 => false,
                1 => true,
                other => return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    format!("unknown .rmath v2 dtype marker {}", other))),
            };
            (f32s, u16::from_le_bytes([b[1], b[2]]) as usize, 8usize)
        }
        v => return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            format!("unsupported .rmath version {}", v))),
    };
    let header_len = header_len + ndim * 8;
    let mut s_buf = vec![0u8; ndim * 8];
    f.read_exact(&mut s_buf).map_err(|e| ioerr(e.to_string()))?;
    let shape = (0..ndim)
        .map(|i| u64::from_le_bytes(s_buf[i * 8..(i + 1) * 8].try_into().unwrap()) as usize)
        .collect();
    Ok(RmathMeta { shape, f32: f32s, header_len })
}

pub fn rmath_read_header(path: &str) -> PyResult<Vec<usize>> {
    Ok(rmath_read_meta(path)?.shape)
}

fn rmath_load_rows(path: &str, start: usize, end: usize) -> PyResult<Array> {
    use std::io::{Read, Seek, SeekFrom};
    let meta = rmath_read_meta(path)?;
    if meta.shape.len() != 2 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "chunked row access needs a 2-D .rmath file"));
    }
    let c = meta.shape[1];
    let esize = if meta.f32 { 4usize } else { 8usize };
    let offset = meta.header_len + start * c * esize;
    let ioerr = |m: String| PyErr::new::<pyo3::exceptions::PyIOError, _>(m);
    let mut f = File::open(path).map_err(|e| ioerr(e.to_string()))?;
    f.seek(SeekFrom::Start(offset as u64)).map_err(|e| ioerr(e.to_string()))?;
    let n = (end - start) * c;
    let mut buf = vec![0u8; n * esize];
    f.read_exact(&mut buf).map_err(|e| ioerr(e.to_string()))?;
    // f32 files upcast to f64 here: the lazy/chunk API is f64 by contract
    // (eager Array.load preserves the original dtype).
    let data: Vec<f64> = if meta.f32 {
        buf.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64).collect()
    } else {
        buf.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect()
    };
    Ok(Array::from_flat(data, vec![end - start, c]))
}
fn csv_load(path: &str) -> PyResult<Array> {
    let (r, _c) = csv_count_shape(path)?;
    csv_load_rows(path, 0, r)
}
fn rmath_load(path: &str) -> PyResult<Array> {
    let s = rmath_read_header(path)?;
    rmath_load_rows(path, 0, s[0])
}
fn bin_load(path: &str, s: Vec<usize>) -> PyResult<Array> {
    bin_load_rows(path, &s, 0, s[0])
}
fn bin_load_rows(path: &str, s: &[usize], start: usize, end: usize) -> PyResult<Array> {
    use std::io::{Read, Seek, SeekFrom};
    let c = s[1]; let offset = start*c*8;
    let mut f = File::open(path).map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(e.to_string()))?;
    f.seek(SeekFrom::Start(offset as u64)).unwrap();
    let n = (end - start)*c; let mut buf = vec![0u8; n*8]; f.read_exact(&mut buf).unwrap();
    let data = (0..n).map(|i| f64::from_le_bytes(buf[i*8..(i+1)*8].try_into().unwrap())).collect();
    Ok(Array::from_flat(data, vec![end-start, c]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    /// Write `bytes` to a unique temp file and return its path.
    fn temp_file(tag: &str, bytes: &[u8]) -> String {
        let mut p = std::env::temp_dir();
        p.push(format!("rmath_lazy_{}_{}.dat", tag, std::process::id()));
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(bytes).unwrap();
        drop(f);
        p.to_str().unwrap().to_string()
    }

    fn f64_bytes(vals: &[f64]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn map(path: &str) -> memmap2::Mmap {
        let f = std::fs::File::open(path).unwrap();
        unsafe { memmap2::Mmap::map(&f) }.unwrap()
    }

    // ---- byte-level mmap decode ------------------------------------------

    #[test]
    fn mmap_decode_reads_f64_values() {
        let vals = [1.5f64, -2.25, 3.0, 4.75];
        let path = temp_file("f64", &f64_bytes(&vals));
        let mm = map(&path);

        let arr = read_mmap_slice(&mm, 0, 0, 4, false, vec![2, 2]).unwrap();
        assert_eq!(arr.shape, vec![2, 2]);
        assert_eq!(arr.to_vec_f64(), vals);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn mmap_decode_is_alignment_safe_at_unaligned_offset() {
        // The f32 payload sits behind ONE stray byte, so data_offset = 1 is not
        // 4-byte aligned.  A typed slice read would be UB / mis-decoded here;
        // byte-level decode must cope.  This is the whole reason the reader
        // goes through `from_le_bytes` instead of a cast.
        let vals = [0.5f32, 1.25, -8.0, 100.0];
        let mut bytes = vec![0xAAu8];
        for v in &vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let path = temp_file("f32_unaligned", &bytes);
        let mm = map(&path);

        let arr = read_mmap_slice(&mm, 1, 0, 4, true, vec![2, 2]).unwrap();
        let got = arr.to_vec_f64();
        assert_eq!(got.len(), 4);
        for (i, v) in vals.iter().enumerate() {
            assert_eq!(got[i], *v as f64, "element {i}");
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn mmap_decode_reads_a_window_not_the_whole_file() {
        let vals: Vec<f64> = (0..10).map(|i| i as f64 * 1.5).collect();
        let path = temp_file("window", &f64_bytes(&vals));
        let mm = map(&path);

        // elements [3, 7) of a 10-element file
        let arr = read_mmap_slice(&mm, 0, 3, 4, false, vec![4]).unwrap();
        assert_eq!(arr.to_vec_f64(), vals[3..7]);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn mmap_decode_rejects_a_truncated_file() {
        // promises 4 f64s (32 bytes) but the file only holds 2
        let path = temp_file("short", &f64_bytes(&[1.0, 2.0]));
        let mm = map(&path);

        assert!(read_mmap_slice(&mm, 0, 0, 4, false, vec![4]).is_err());

        std::fs::remove_file(&path).ok();
    }

    // ---- .rmath header ---------------------------------------------------

    /// v1: `RMTH` + version(1) + u16 ndim + ndim*u64 dims  ->  7 + ndim*8
    fn rmath_v1(shape: &[usize]) -> Vec<u8> {
        let mut b = b"RMTH".to_vec();
        b.push(1u8);
        b.extend_from_slice(&(shape.len() as u16).to_le_bytes());
        for d in shape {
            b.extend_from_slice(&(*d as u64).to_le_bytes());
        }
        b
    }

    /// v2: `RMTH` + version(2) + u8 dtype marker + u16 ndim + dims
    ///                                                        ->  8 + ndim*8
    fn rmath_v2(shape: &[usize], f32s: bool) -> Vec<u8> {
        let mut b = b"RMTH".to_vec();
        b.push(2u8);
        b.push(if f32s { 1u8 } else { 0u8 });
        b.extend_from_slice(&(shape.len() as u16).to_le_bytes());
        for d in shape {
            b.extend_from_slice(&(*d as u64).to_le_bytes());
        }
        b
    }

    #[test]
    fn rmath_meta_reads_v1_as_f64() {
        let path = temp_file("v1", &rmath_v1(&[3, 4]));
        let m = rmath_read_meta(&path).unwrap();
        assert_eq!(m.shape, vec![3, 4]);
        assert!(!m.f32, "v1 has no dtype byte, must default to f64");
        assert_eq!(m.header_len, 7 + 2 * 8);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn rmath_meta_reads_v2_dtype_marker() {
        // v2 is the format that carries the dtype byte; both markers round-trip
        let p64 = temp_file("v2_64", &rmath_v2(&[2, 3], false));
        let m = rmath_read_meta(&p64).unwrap();
        assert_eq!(m.shape, vec![2, 3]);
        assert!(!m.f32);
        assert_eq!(m.header_len, 8 + 2 * 8);
        std::fs::remove_file(&p64).ok();

        let p32 = temp_file("v2_32", &rmath_v2(&[2, 3], true));
        let m = rmath_read_meta(&p32).unwrap();
        assert!(m.f32);
        std::fs::remove_file(&p32).ok();
    }

    #[test]
    fn rmath_meta_rejects_bad_files() {
        // wrong magic
        let p = temp_file("badmagic", b"XXXX\x01\x00\x00");
        assert!(rmath_read_meta(&p).is_err());
        std::fs::remove_file(&p).ok();

        // unsupported version byte
        let p = temp_file("badver", b"RMTH\x09\x00\x00");
        assert!(rmath_read_meta(&p).is_err());
        std::fs::remove_file(&p).ok();

        // v2 with an out-of-range dtype marker (7 is neither f64 nor f32)
        let mut b = b"RMTH".to_vec();
        b.push(2u8);
        b.push(7u8);
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&4u64.to_le_bytes());
        let p = temp_file("baddtype", &b);
        assert!(rmath_read_meta(&p).is_err());
        std::fs::remove_file(&p).ok();

        // truncated header (magic + version only)
        let p = temp_file("trunc", b"RMTH\x02");
        assert!(rmath_read_meta(&p).is_err());
        std::fs::remove_file(&p).ok();
    }

    // ---- CSV chunk resume ------------------------------------------------

    #[test]
    fn csv_shape_and_row_parse() {
        let mut csv = String::new();
        for r in 0..6 {
            csv.push_str(&format!("{r},{}.5\n", r));
        }
        let path = temp_file("shape", csv.as_bytes());

        let (rows, cols) = csv_count_shape(&path).unwrap();
        assert_eq!((rows, cols), (6, 2));

        let arr = csv_load_rows(&path, 1, 4).unwrap();
        assert_eq!(arr.shape, vec![3, 2]);
        assert_eq!(arr.to_vec_f64(), vec![1.0, 1.5, 2.0, 2.5, 3.0, 3.5]);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn csv_chunk_resume_walks_the_file_without_skips_or_repeats() {
        // The resume offset is the whole point: chunk k must start exactly
        // where chunk k-1 stopped, so a full pass reads every row once.
        let mut csv = String::new();
        for r in 0..10 {
            csv.push_str(&format!("{r},{}.5\n", r));
        }
        let path = temp_file("resume", csv.as_bytes());

        let mut from = 0u64;
        let mut seen: Vec<f64> = Vec::new();
        for _ in 0..8 {
            let (arr, next) = csv_load_rows_from(&path, 0, 3, from).unwrap();
            seen.extend(arr.to_vec_f64());
            if next <= from {
                break; // no progress: EOF
            }
            from = next;
        }

        let expected: Vec<f64> = (0..10)
            .flat_map(|r| vec![r as f64, r as f64 + 0.5])
            .collect();
        assert_eq!(seen, expected, "resumed chunks must tile the file exactly");

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn csv_resume_matches_the_equivalent_whole_file_slice() {
        let mut csv = String::new();
        for r in 0..10 {
            csv.push_str(&format!("{},{}\n", r, r * 2));
        }
        let path = temp_file("equiv", csv.as_bytes());

        // whole-file read of rows [4, 7)
        let direct = csv_load_rows(&path, 4, 7).unwrap();

        // same rows reached by resuming: two chunks of 3 then read [1, 4)
        let (_, off3) = csv_load_rows_from(&path, 0, 3, 0).unwrap();
        let (_, off4) = csv_load_rows_from(&path, 0, 1, off3).unwrap();
        let (resumed, _) = csv_load_rows_from(&path, 0, 3, off4).unwrap();

        assert_eq!(resumed.shape, direct.shape);
        assert_eq!(resumed.to_vec_f64(), direct.to_vec_f64());

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn csv_resume_past_end_yields_empty_and_makes_no_progress() {
        let path = temp_file("eof", b"1,2\n3,4\n");
        let (_, eof) = csv_load_rows_from(&path, 0, 2, 0).unwrap();

        let (arr, next) = csv_load_rows_from(&path, 0, 3, eof).unwrap();
        assert_eq!(arr.shape, vec![0, 0]);
        assert!(arr.to_vec_f64().is_empty());
        assert_eq!(next, eof, "a chunk at EOF must not advance the offset");

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn csv_line_ranges_tolerate_a_missing_trailing_newline() {
        // the resume scan walks forward for a '\n' and must not run off the end
        let buf = b"1.0,2.0\n3.0,4.0";
        let ranges = csv_line_ranges(buf);
        assert_eq!(ranges.len(), 2);
        assert_eq!(csv_parse_row(&buf[ranges[0].0..ranges[0].1]), vec![1.0, 2.0]);
        assert_eq!(csv_parse_row(&buf[ranges[1].0..ranges[1].1]), vec![3.0, 4.0]);
        assert_eq!(csv_cols(buf, ranges[0]), 2);
    }

    #[test]
    fn csv_empty_file_is_zero_by_zero() {
        let path = temp_file("empty", b"");
        let (rows, cols) = csv_count_shape(&path).unwrap();
        assert_eq!((rows, cols), (0, 0));
        std::fs::remove_file(&path).ok();
    }
}