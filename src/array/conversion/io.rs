use pyo3::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use crate::array::core::Array;
use crate::array::lazy::{rmath_read_meta, csv_line_ranges, csv_cols, csv_check_widths, csv_parse_row, read_file_bytes};
use rayon::prelude::*;

const MAGIC: &[u8; 4] = b"RMTH";
const VERSION: u8 = 1;
const VERSION2: u8 = 2;
const DTYPE_F64: u8 = 0;
const DTYPE_F32: u8 = 1;

#[pymethods]
impl Array {

    // ── .rmath binary format ──────────────────────────────────────────────
    // Fastest: header + raw f64 LE bytes. No reprocessing on load.

    /// Save to .rmath binary format.
    ///
    /// This is the fastest persistence format for RMath, storing the raw
    /// memory buffer with a minimal header. float64 arrays write v1 (raw
    /// f64 LE); float32 arrays write v2 with a dtype marker, so the dtype
    /// survives a save/load round-trip. v1 files still load fine.
    ///
    /// Example:
    ///     >>> a.save("data.rmath")
    pub fn save(&self, path: &str) -> PyResult<()> {
        let f = File::create(path).map_err(|e|
            pyo3::exceptions::PyIOError::new_err(format!("Cannot create {}: {}", path, e)))?;
        let mut w = BufWriter::new(f);

        // Header: magic(4) + version(1) + [v2: dtype(1)] + ndim(2) + shape(ndim*8)
        w.write_all(MAGIC).map_err(io_err)?;
        if self.is_f32() {
            w.write_all(&[VERSION2]).map_err(io_err)?;
            w.write_all(&[DTYPE_F32]).map_err(io_err)?;
        } else {
            w.write_all(&[VERSION]).map_err(io_err)?;
        }
        let ndim = self.shape.len() as u16;
        w.write_all(&ndim.to_le_bytes()).map_err(io_err)?;
        for &s in &self.shape {
            w.write_all(&(s as u64).to_le_bytes()).map_err(io_err)?;
        }

        // Data: one bulk LE write (was a per-element write_all loop)
        if self.is_f32() {
            write_f32_le_bulk(&mut w, &self.to_vec_f32()).map_err(io_err)?;
        } else {
            write_f64_le_bulk(&mut w, &self.to_vec_f64()).map_err(io_err)?;
        }
        w.flush().map_err(io_err)?;
        Ok(())
    }

    /// Load from .rmath binary format — instant, no reprocessing.
    /// float32 (v2) files keep their storage; v1 files load as float64.
    #[staticmethod]
    pub fn load(path: &str) -> PyResult<Self> {
        use std::io::{Read, Seek, SeekFrom};
        let meta = rmath_read_meta(path)?;
        let n: usize = meta.shape.iter().product();

        let mut f = File::open(path).map_err(io_err)?;
        f.seek(SeekFrom::Start(meta.header_len as u64)).map_err(io_err)?;

        if meta.f32 {
            let mut buf = vec![0u8; n * 4];
            f.read_exact(&mut buf).map_err(|e|
                pyo3::exceptions::PyIOError::new_err(format!("Read error: {}", e)))?;
            let data: Vec<f32> = buf.chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            Ok(Self::from_flat_f32(data, meta.shape))
        } else {
            let mut buf = vec![0u8; n * 8];
            f.read_exact(&mut buf).map_err(|e|
                pyo3::exceptions::PyIOError::new_err(format!("Read error: {}", e)))?;
            let data: Vec<f64> = buf.chunks_exact(8)
                .map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect();
            Ok(Self::from_flat(data, meta.shape))
        }
    }

    /// Save to raw binary (no header) — use with LazyArray.open_bin().
    /// Raw .bin has no dtype marker: f32 arrays upcast to f64 (contract of
    /// LazyArray.open_bin).
    pub fn save_bin(&self, path: &str) -> PyResult<()> {
        let f = File::create(path).map_err(|e|
            pyo3::exceptions::PyIOError::new_err(format!("Cannot create {}: {}", path, e)))?;
        let mut w = BufWriter::new(f);
        write_f64_le_bulk(&mut w, &self.to_vec_f64()).map_err(io_err)?;
        w.flush().map_err(io_err)?;
        Ok(())
    }

    // ── CSV ───────────────────────────────────────────────────────────────

    /// Save as CSV — buffered, no per-cell String allocation.
    #[pyo3(signature = (path, header=None))]
    pub fn save_csv(&self, path: &str, header: Option<Vec<String>>) -> PyResult<()> {
        if self.ndim() > 2 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "save_csv supports 1-D and 2-D arrays, got {} dimensions",
                self.ndim()
            )));
        }
        let f = File::create(path).map_err(|e|
            pyo3::exceptions::PyIOError::new_err(format!("Cannot create {}: {}", path, e)))?;
        let mut w = BufWriter::with_capacity(1 << 16, f);

        if let Some(h) = header {
            w.write_all(h.join(",").as_bytes()).map_err(io_err)?;
            w.write_all(b"\n").map_err(io_err)?;
        }

        let d = self.to_vec_f64();
        let c = self.ncols().max(1);
        for row in d.chunks(c) {
            for (j, &x) in row.iter().enumerate() {
                if j > 0 { w.write_all(b",").map_err(io_err)?; }
                write!(w, "{}", x).map_err(io_err)?;
            }
            w.write_all(b"\n").map_err(io_err)?;
        }
        w.flush().map_err(io_err)?;
        Ok(())
    }

    /// Load from CSV (no header row assumed; use load_csv_with_header for
    /// headed files). Bad or missing values become NaN. Row-parallel parse.
    #[staticmethod]
    pub fn load_csv(path: &str) -> PyResult<Self> {
        let buf = read_file_bytes(path)?;
        let ranges = csv_line_ranges(&buf);
        if ranges.is_empty() {
            return Ok(Self::from_flat(Vec::new(), vec![0, 0]));
        }
        let cols = csv_cols(&buf, ranges[0]);
        csv_check_widths(&buf, &ranges, cols)?;
        let data: Vec<f64> = ranges.par_iter()
            .flat_map_iter(|&(s, e)| csv_parse_row(&buf[s..e]))
            .collect();
        let rows = if cols > 0 { data.len() / cols } else { 0 };
        Ok(Self::from_flat(data, vec![rows, cols]))
    }

    /// Load CSV, skip first row (header), return (Array, Vec<String> column names)
    #[staticmethod]
    pub fn load_csv_with_header(path: &str) -> PyResult<(Self, Vec<String>)> {
        let buf = read_file_bytes(path)?;
        let ranges = csv_line_ranges(&buf);
        let first = *ranges.first()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Empty file"))?;
        let header: Vec<String> = std::str::from_utf8(&buf[first.0..first.1]).unwrap_or("")
            .split(',').map(|s| s.trim().to_string()).collect();
        let cols = header.len();
        let body = &ranges[1..];
        csv_check_widths(&buf, body, cols)?;
        let data: Vec<f64> = body.par_iter()
            .flat_map_iter(|&(s, e)| csv_parse_row(&buf[s..e]))
            .collect();
        let rows = if cols > 0 { data.len() / cols } else { 0 };
        Ok((Self::from_flat(data, vec![rows, cols]), header))
    }

    // ── Safetensors ───────────────────────────────────────────────────────
    // Industry standard zero-copy persistence.

    /// Save array to a safetensors file with a specific key (dtype-aware: F32 or F64)
    pub fn save_safetensors(&self, path: &str, key: &str) -> PyResult<()> {
        // `bytes` owns the data and must outlive the view until the file is written.
        let (dtype, bytes): (safetensors::Dtype, Vec<u8>) = if self.is_f32() {
            let data = self.to_vec_f32();
            (safetensors::Dtype::F32, data.iter().flat_map(|x| x.to_le_bytes()).collect())
        } else {
            let data = self.to_vec_f64();
            (safetensors::Dtype::F64, data.iter().flat_map(|x| x.to_le_bytes()).collect())
        };
        let view = safetensors::tensor::TensorView::new(dtype, self.shape.clone(), &bytes)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let mut tensors = std::collections::HashMap::new();
        tensors.insert(key.to_string(), view);
        safetensors::tensor::serialize_to_file(tensors, &None, std::path::Path::new(path))
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        Ok(())
    }

    /// Load a specific key from a safetensors file (preserves F32/F64 dtype)
    #[staticmethod]
    pub fn load_safetensors(path: &str, key: &str) -> PyResult<Self> {
        let buffer = std::fs::read(path).map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let st = safetensors::SafeTensors::deserialize(&buffer)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        
        let view = st.tensor(key).map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let shape = view.shape().to_vec();
        let data_bytes = view.data();
        
        match view.dtype() {
            safetensors::Dtype::F32 => {
                let n = data_bytes.len() / 4;
                let data: Vec<f32> = (0..n).map(|i| {
                    f32::from_le_bytes(data_bytes[i*4..(i+1)*4].try_into().unwrap())
                }).collect();
                Ok(Self::from_flat_f32(data, shape))
            }
            safetensors::Dtype::F64 => {
                let n = data_bytes.len() / 8;
                let data: Vec<f64> = (0..n).map(|i| {
                    f64::from_le_bytes(data_bytes[i*8..(i+1)*8].try_into().unwrap())
                }).collect();
                Ok(Self::from_flat(data, shape))
            }
            other => Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Unsupported safetensors dtype {:?}; only F32 and F64 can be loaded",
                other
            ))),
        }
    }

    // ── Info ──────────────────────────────────────────────────────────────

    /// File size in bytes that save() would write
    pub fn estimated_bytes(&self) -> usize {
        let bytes_per_elem = if self.is_f32() { 4 } else { 8 };
        let header = if self.is_f32() { 8 } else { 7 }; // v2 carries a dtype byte
        header + self.shape.len() * 8 + self.len() * bytes_per_elem
    }

    pub fn memory_bytes(&self) -> usize {
        let bytes_per_elem = if self.is_f32() { 4 } else { 8 };
        self.len() * bytes_per_elem
    }
}

// ── bulk LE write helpers ─────────────────────────────────────────────────

fn io_err(e: std::io::Error) -> PyErr {
    pyo3::exceptions::PyIOError::new_err(e.to_string())
}

/// One bulk write of the flat buffer on little-endian targets instead of a
/// per-element write_all loop (2-4x on multi-MB files).
fn write_f64_le_bulk(w: &mut impl Write, v: &[f64]) -> std::io::Result<()> {
    if cfg!(target_endian = "little") {
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) };
        w.write_all(bytes)
    } else {
        for x in v { w.write_all(&x.to_le_bytes())?; }
        Ok(())
    }
}

fn write_f32_le_bulk(w: &mut impl Write, v: &[f32]) -> std::io::Result<()> {
    if cfg!(target_endian = "little") {
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        w.write_all(bytes)
    } else {
        for x in v { w.write_all(&x.to_le_bytes())?; }
        Ok(())
    }
}