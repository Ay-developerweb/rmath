//! `.npy` / `.npz` interchange and raw-binary loading.
//!
//! `.npy` is NumPy's single-array format: a 6-byte magic (`\x93NUMPY`), a version
//! byte pair, a u16 header length (v1.0; v2/v3 use u32) and a Python-literal
//! header dict naming `descr`, `fortran_order` and `shape`.  We read versions
//! 1.0/2.0/3.0 little- and big-endian and write exactly version 1.0, which is
//! what every NumPy ≥ 1.0 reads.
//!
//! The buffer is *copied* on load — it is not memory-mapped (`mmap` is
//! `Array.open`).  Fortran-ordered files are converted to row-major on load
//! (`Array.open` maps the file as is, so it still rejects them).  Save
//! round-trips dtype: an `Array` backed by 32-bit storage writes `'<f4'`, so
//! `a.save("x.npy")` then `np.load` gives `float32` and no precision is lost.
//!
//! `.npz` is a plain ZIP of `name.npy` members.  We build it *stored* (no
//! compression) and read stored and DEFLATE members: zip ships the format, not
//! the compressor, so DEFLATE members cannot exist without a deflate decoder —
//! `np.savez_compressed` output gets a clear error pointing at `np.savez`.
//! Every stored member's CRC is verified.
use pyo3::exceptions::{PyIOError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::fs::File;
use std::io::{BufWriter, Read, Write};

use crate::array::core::Array;

/// The NumPy element type of a `.npy` file, from its `descr`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NpyKind {
    F64,
    F32,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    Bool,
}

impl NpyKind {
    fn itemsize(self) -> usize {
        match self {
            NpyKind::F64 | NpyKind::I64 | NpyKind::U64 => 8,
            NpyKind::F32 | NpyKind::I32 | NpyKind::U32 => 4,
            NpyKind::I16 | NpyKind::U16 => 2,
            NpyKind::I8 | NpyKind::U8 | NpyKind::Bool => 1,
        }
    }

    /// NumPy's `descr` string for this type (little-endian, plain-aligned).
    fn descr(self) -> &'static str {
        match self {
            NpyKind::F64 => "<f8",
            NpyKind::F32 => "<f4",
            NpyKind::I64 => "<i8",
            NpyKind::I32 => "<i4",
            NpyKind::I16 => "<i2",
            NpyKind::I8 => "<i1",
            NpyKind::U64 => "<u8",
            NpyKind::U32 => "<u4",
            NpyKind::U16 => "<u2",
            NpyKind::U8 => "<u1",
            NpyKind::Bool => "|b1",
        }
    }
}

/// A parsed `.npy` header: everything needed before touching the data bytes.
#[derive(Clone, Debug)]
pub struct NpyHeaderPrefix {
    pub shape: Vec<usize>,
    pub kind: NpyKind,
    pub fortran: bool,
    pub data_start: u64,
    pub itemsize: usize,
    pub little: bool,
}

/// Map a `descr` field (`f8`, `i4`, `u2`, `b1` …) to its kind and width.
fn descr_info(descr: &str) -> Option<(NpyKind, usize, bool)> {
    let b = descr.as_bytes();
    if b.is_empty() {
        return None;
    }
    // Byte-order prefix: '<' or '=' little, '|' not-applicable (bytes/bool),
    // '>' /'S' big.  No prefix means native ('=').
    let (little, rest) = match b[0] {
        b'<' | b'=' => (true, &descr[1..]),
        b'|' => (true, &descr[1..]),
        b'>' => (false, &descr[1..]),
        _ => (true, descr),
    };
    let rest = rest.trim();
    let (code, digits) = rest.split_at(1);
    let width: usize = digits.parse().ok()?;
    let kind = match (code, width) {
        ("f", 8) => NpyKind::F64,
        ("f", 4) => NpyKind::F32,
        ("i", 8) => NpyKind::I64,
        ("i", 4) => NpyKind::I32,
        ("i", 2) => NpyKind::I16,
        ("i", 1) => NpyKind::I8,
        ("u", 8) => NpyKind::U64,
        ("u", 4) => NpyKind::U32,
        ("u", 2) => NpyKind::U16,
        ("u", 1) => NpyKind::U8,
        ("b", 1) => NpyKind::Bool,
        _ => return None,
    };
    Some((kind, width, little))
}

/// Read the value of `key` out of the raw header dict text.
///
/// Handles quoted and unquoted strings, tuples/lists of ints and the literals
/// `True`/`False` — i.e. every form the dict grammar can produce for these keys.
fn dict_value(header: &str, key: &str) -> Option<String> {
    let idx = header.find(key)?;
    let mut rest = &header[idx + key.len()..];
    // Skip up to the first ':' (some headers insert whitespace).
    let colon = rest.find(':')?;
    rest = &rest[colon + 1..];
    let rest_trim = rest.trim_start();
    if let Some(stripped) = rest_trim.strip_prefix('\'') {
        let end = stripped.find('\'')?;
        return Some(stripped[..end].to_string());
    }
    if let Some(stripped) = rest_trim.strip_prefix('"') {
        let end = stripped.find('"')?;
        return Some(stripped[..end].to_string());
    }
    if rest_trim.starts_with("True") {
        return Some("True".to_string());
    }
    if rest_trim.starts_with("False") {
        return Some("False".to_string());
    }
    if rest_trim.starts_with('(') || rest_trim.starts_with('[') {
        let open = rest_trim.as_bytes()[0];
        let close = if open == b'(' { b')' } else { b']' };
        let end = rest_trim
            .as_bytes()
            .iter()
            .position(|&c| c == close)?;
        return Some(rest_trim[..=end].to_string());
    }
    // Bare scalar (e.g. an unquoted descr in hand-written headers).
    let end = rest_trim
        .find(|c: char| c == ',' || c == '}' || c.is_whitespace())
        .unwrap_or(rest_trim.len());
    let s = rest_trim[..end].trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

/// Parse the parenthesised shape tuple `(2, 3)` / `(5,)` / `()` into dims.
fn parse_shape(raw: &str) -> Option<Vec<usize>> {
    let inner = raw
        .trim()
        .trim_start_matches('(')
        .trim_start_matches('[')
        .trim_end_matches(')')
        .trim_end_matches(']')
        .trim();
    if inner.is_empty() {
        return Some(Vec::new()); // 0-d
    }
    let mut dims = Vec::new();
    for part in inner.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue; // trailing comma after the last dim
        }
        dims.push(p.parse::<usize>().ok()?);
    }
    Some(dims)
}

/// Parse an `.npy` header dict (the text *after* the 10-byte preamble) into a
/// [`NpyHeaderPrefix`].  `data_start` is the absolute file offset the payload
/// begins at, derived from `preamble + header_len`.
fn parse_npy_header_bytes(bytes: &[u8], preamble_len: usize) -> Result<NpyHeaderPrefix, String> {
    let header = std::str::from_utf8(bytes)
        .map_err(|_| "npy header is not valid UTF-8".to_string())?;
    let descr = dict_value(header, "'descr'")
        .or_else(|| dict_value(header, "\"descr\""))
        .ok_or_else(|| "npy header missing 'descr'".to_string())?;
    let fortran = matches!(
        dict_value(header, "'fortran_order'")
            .or_else(|| dict_value(header, "\"fortran_order\""))
            .as_deref(),
        Some("True")
    );
    let shape_raw = dict_value(header, "'shape'")
        .or_else(|| dict_value(header, "\"shape\""))
        .ok_or_else(|| "npy header missing 'shape'".to_string())?;
    let shape = parse_shape(&shape_raw)
        .ok_or_else(|| format!("npy header has unparseable shape: {shape_raw}"))?;
    let (kind, width, little) = descr_info(&descr)
        .ok_or_else(|| format!("unsupported npy descr {descr:?} (need f8/f4/iN/uN/b1)"))?;
    if width != kind.itemsize() {
        return Err(format!("npy descr {descr:?} has inconsistent width"));
    }
    shape
        .iter()
        .try_fold(width, |bytes, &d| bytes.checked_mul(d))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| format!("npy shape {shape:?} is too large"))?;
    Ok(NpyHeaderPrefix {
        shape,
        kind,
        fortran,
        data_start: (preamble_len + bytes.len()) as u64,
        itemsize: width,
        little,
    })
}

/// Read and parse the header of a `.npy` file, stopping right before the data.
///
/// Used by `Array.open` (mmap) so it can validate a file without copying it.
pub fn npy_parse_header_prefix(path: &str) -> Result<NpyHeaderPrefix, String> {
    let mut f = File::open(path).map_err(|e| format!("cannot open {path}: {e}"))?;
    let mut magic = [0u8; 12];
    read_exact_at(&mut f, &mut magic, 0)?;
    if &magic[..6] != b"\x93NUMPY" {
        return Err(format!("{path}: not an .npy file (bad magic)"));
    }
    let major = magic[6];
    let hlen: usize = match major {
        1 => u16::from_le_bytes([magic[8], magic[9]]) as usize,
        2 | 3 => u32::from_le_bytes([magic[8], magic[9], magic[10], magic[11]]) as usize,
        v => return Err(format!("{path}: unsupported npy version {v}.0")),
    };
    let preamble = if major == 1 { 10 } else { 12 };
    let mut header = vec![0u8; hlen];
    read_exact_at(&mut f, &mut header, preamble as u64)?;
    parse_npy_header_bytes(&header, preamble)
}

fn read_exact_at(f: &mut File, buf: &mut [u8], offset: u64) -> Result<(), String> {
    use std::io::{Seek, SeekFrom};
    f.seek(SeekFrom::Start(offset))
        .and_then(|_| f.read_exact(buf))
        .map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// Array -> npy bytes
// ---------------------------------------------------------------------------

/// Build a version-1.0 `.npy` header for `shape`/`descr`.
///
/// The payload must start on a 64-byte boundary (a NumPy requirement), so the
/// header dict is padded with spaces up to the next multiple of 64.  One-`n`
/// shapes get a trailing comma — NumPy writes `(5,)`, not `(5)`, and round-trips
/// through `eval`.
fn build_npy_header(shape: &[usize], kind: NpyKind) -> Result<Vec<u8>, String> {
    let dims: String = if shape.is_empty() {
        "()".to_string()
    } else if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        format!(
            "({})",
            shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let mut dict = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': {} }}",
        kind.descr(),
        dims
    );
    // preamble(10) + dict + newline must be a multiple of 64.
    let base = 10 + dict.len() + 1;
    let pad = (64 - (base % 64)) % 64;
    for _ in 0..pad {
        dict.push(' ');
    }
    // The declared length must cover the terminating newline — NumPy counts it.
    let hlen = dict.len() + 1;
    if hlen > u16::MAX as usize {
        return Err(format!("npy header too large ({hlen} bytes)"));
    }
    let mut out = Vec::with_capacity(10 + hlen + 1);
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1); // major
    out.push(0); // minor
    out.extend_from_slice(&(hlen as u16).to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    out.push(b'\n');
    Ok(out)
}

/// Append one little-endian `u64` worth of `x` (8 bytes) to `out`.
fn push_u64_le(out: &mut Vec<u8>, x: f64) {
    out.extend_from_slice(&x.to_bits().to_le_bytes());
}

/// The element type implied by a dtype name (`"float64"`, `"int32"` …).
pub fn dtype_kind(name: &str) -> Result<NpyKind, String> {
    Ok(match name {
        "float64" | "f64" | "double" => NpyKind::F64,
        "float32" | "f32" | "float" => NpyKind::F32,
        "int64" | "i64" => NpyKind::I64,
        "int32" | "i32" => NpyKind::I32,
        "int16" | "i16" => NpyKind::I16,
        "int8" | "i8" => NpyKind::I8,
        "uint64" | "u64" => NpyKind::U64,
        "uint32" | "u32" => NpyKind::U32,
        "uint16" | "u16" => NpyKind::U16,
        "uint8" | "u8" | "byte" => NpyKind::U8,
        "bool" | "boolean" => NpyKind::Bool,
        other => {
            return Err(format!(
                "unsupported dtype {other:?} (need float64/float32/int64/int32/int16/int8/uint*/bool)"
            ))
        }
    })
}

/// Decode `.npy` payload bytes into `Vec<f64>` for an integer/bool kind.
///
/// Signed and unsigned values widen losslessly into `f64` (the same range a
/// Python int literal gets); the `little` flag drives byte order.
fn int_items_to_f64(data: &[u8], n: usize, kind: NpyKind, little: bool) -> Result<Vec<f64>, String> {
    let w = kind.itemsize();
    if data.len() < n * w {
        return Err(format!(
            "npy data truncated: need {} bytes, got {}",
            n * w,
            data.len()
        ));
    }
    let rd = |i: usize| -> u64 {
        let mut buf = [0u8; 8];
        let s = &data[i * w..i * w + w];
        if little {
            buf[..w].copy_from_slice(s);
            u64::from_le_bytes(buf)
        } else {
            // Big-endian: place the bytes at the high end of the LE buffer.
            buf[8 - w..].copy_from_slice(s);
            u64::from_be_bytes(buf)
        }
    };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let raw = rd(i);
        let v = match kind {
            NpyKind::I8 => raw as u8 as i8 as i64,
            NpyKind::I16 => (raw as u16) as i16 as i64,
            NpyKind::I32 => (raw as u32) as i32 as i64,
            NpyKind::I64 => raw as i64,
            NpyKind::U8 => raw as u8 as i64,
            NpyKind::U16 => raw as u16 as i64,
            NpyKind::U32 => raw as u32 as i64,
            NpyKind::U64 => raw as i64,
            NpyKind::Bool => (raw & 1) as i64,
            NpyKind::F64 | NpyKind::F32 => unreachable!("handled elsewhere"),
        };
        out.push(v as f64);
    }
    Ok(out)
}

/// Turn a parsed header plus its payload bytes into a fresh `Array` (f64).
///
/// Converts Fortran order to row-major and validates that the payload holds
/// `prod(shape)` items.
pub fn npy_bytes_to_array(header: &NpyHeaderPrefix, data: &[u8]) -> Result<Array, String> {
    let mut shape = header.shape.clone();
    if header.fortran {
        // Column-major data of `shape` is row-major data of the reversed shape.
        shape.reverse();
    }
    let arr = row_major_array(header, shape, data)?;
    Ok(if header.fortran {
        arr.transpose_full_internal().to_contiguous()
    } else {
        arr
    })
}

fn row_major_array(
    header: &NpyHeaderPrefix,
    shape: Vec<usize>,
    data: &[u8],
) -> Result<Array, String> {
    let n: usize = shape.iter().product();
    let need = n * header.itemsize;
    if data.len() < need {
        return Err(format!(
            "npy data truncated: need {need} bytes for shape {:?}, got {}",
            shape,
            data.len()
        ));
    }
    let data = &data[..need];
    // `<f4` loads as a float32-backed Array so a re-save writes `f4` again.
    if header.kind == NpyKind::F32 {
        if data.len() < n * 4 {
            return Err(format!(
                "npy data truncated: need {} bytes, got {}",
                n * 4,
                data.len()
            ));
        }
        let mut f32s = Vec::with_capacity(n);
        for c in data[..n * 4].chunks_exact(4) {
            let mut b = [0u8; 4];
            b.copy_from_slice(c);
            f32s.push(f32::from_bits(if header.little {
                u32::from_le_bytes(b)
            } else {
                u32::from_be_bytes(b)
            }));
        }
        return Ok(Array::from_flat_f32(f32s, shape.clone()));
    }
    let vals: Vec<f64> = match header.kind {
        NpyKind::F64 => {
            let mut v = Vec::with_capacity(n);
            for c in data.chunks_exact(8) {
                let mut b = [0u8; 8];
                b.copy_from_slice(c);
                v.push(f64::from_bits(if header.little {
                    u64::from_le_bytes(b)
                } else {
                    u64::from_be_bytes(b)
                }));
            }
            v
        }
        NpyKind::F32 => unreachable!("f32 handled above"),
        k => int_items_to_f64(data, n, k, header.little)?,
    };
    if vals.len() != n {
        return Err(format!(
            "npy payload decoded {} items, expected {n}",
            vals.len()
        ));
    }
    Ok(Array::from_flat(vals, shape.clone()))
}

// ---------------------------------------------------------------------------
// array -> bytes (public constructors used by save/savez)
// ---------------------------------------------------------------------------

/// Serialise `a` to `.npy` bytes, choosing `f4`/`f8` from the storage dtype.
pub fn npy_bytes_for(a: &Array) -> Result<Vec<u8>, String> {
    let kind = if a.is_f32() { NpyKind::F32 } else { NpyKind::F64 };
    build_npy_bytes(&a.shape, kind, a)
}

/// Serialise `a` to `.npy` bytes with an explicit kind.
pub fn build_npy_bytes(shape: &[usize], kind: NpyKind, a: &Array) -> Result<Vec<u8>, String> {
    let n: usize = shape.iter().product();
    let header = build_npy_header(shape, kind)?;
    let mut out = header;
    match kind {
        NpyKind::F64 => {
            let vals = a.to_vec_f64();
            if vals.len() < n {
                return Err(format!("array has {} items, need {n}", vals.len()));
            }
            out.reserve(n * 8);
            for &x in &vals[..n] {
                push_u64_le(&mut out, x);
            }
        }
        NpyKind::F32 => {
            let vals = a.to_vec_f32();
            if vals.len() < n {
                return Err(format!("array has {} items, need {n}", vals.len()));
            }
            out.reserve(n * 4);
            for &x in &vals[..n] {
                out.extend_from_slice(&x.to_bits().to_le_bytes());
            }
        }
        k => {
            let ints: Vec<i64> = a.to_vec_f64().iter().map(|&x| x as i64).collect();
            if ints.len() < n {
                return Err(format!("array has {} items, need {n}", ints.len()));
            }
            let w = k.itemsize();
            out.reserve(n * w);
            for &v in &ints[..n] {
                let raw: u64 = match k {
                    NpyKind::Bool => (v != 0) as u64,
                    NpyKind::I8 => (v as i8) as u64,
                    NpyKind::I16 => (v as i16) as u64,
                    NpyKind::I32 => (v as i32) as u64,
                    NpyKind::I64 => v as u64,
                    NpyKind::U8 => (v as u8) as u64,
                    NpyKind::U16 => (v as u16) as u64,
                    NpyKind::U32 => (v as u32) as u64,
                    NpyKind::U64 => v as u64,
                    NpyKind::F64 | NpyKind::F32 => unreachable!("handled above"),
                };
                out.extend_from_slice(&raw.to_le_bytes()[..w]);
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// ZIP (.npz) — stored members, CRC-verified
// ---------------------------------------------------------------------------

/// IEEE CRC-32 (the zip checksum), table-driven.
fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, slot) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        *slot = c;
    }
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc = table[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

struct ZipEntry {
    name: String,
    method: u16,
    comp_size: u32,
    uncomp_size: u32,
    crc: u32,
    local_offset: u32,
}

/// Find the EOCD record by scanning backwards, then parse the central directory.
fn zip_entries(bytes: &[u8]) -> Result<Vec<ZipEntry>, String> {
    if bytes.len() < 22 {
        return Err("npz file too small".to_string());
    }
    let mut eocd = None;
    // The record sits at the end of the file, before an optional comment.
    let search_from = bytes.len().saturating_sub(66_000);
    for i in (search_from..=bytes.len() - 22).rev() {
        if &bytes[i..i + 4] == b"PK\x05\x06" {
            eocd = Some(i);
            break;
        }
    }
    let eocd = eocd.ok_or_else(|| "not a zip/npz file (no end-of-central-directory)".to_string())?;
    let cd_size = u32::from_le_bytes(bytes[eocd + 12..eocd + 16].try_into().unwrap()) as usize;
    let cd_off = u32::from_le_bytes(bytes[eocd + 16..eocd + 20].try_into().unwrap()) as usize;
    if cd_off + cd_size > bytes.len() {
        return Err("npz central directory out of range".to_string());
    }
    let mut entries = Vec::new();
    let mut p = cd_off;
    let cd_end = cd_off + cd_size;
    while p + 46 <= cd_end {
        if &bytes[p..p + 4] != b"PK\x01\x02" {
            break;
        }
        let method = u16::from_le_bytes(bytes[p + 10..p + 12].try_into().unwrap());
        let crc = u32::from_le_bytes(bytes[p + 16..p + 20].try_into().unwrap());
        let comp_size = u32::from_le_bytes(bytes[p + 20..p + 24].try_into().unwrap());
        let uncomp_size = u32::from_le_bytes(bytes[p + 24..p + 28].try_into().unwrap());
        let name_len = u16::from_le_bytes(bytes[p + 28..p + 30].try_into().unwrap()) as usize;
        let extra_len = u16::from_le_bytes(bytes[p + 30..p + 32].try_into().unwrap()) as usize;
        let comment_len = u16::from_le_bytes(bytes[p + 32..p + 34].try_into().unwrap()) as usize;
        let local_offset =
            u32::from_le_bytes(bytes[p + 42..p + 46].try_into().unwrap());
        let name_start = p + 46;
        let name = String::from_utf8_lossy(&bytes[name_start..name_start + name_len]).into_owned();
        entries.push(ZipEntry {
            name,
            method,
            comp_size,
            uncomp_size,
            crc,
            local_offset,
        });
        p = name_start + name_len + extra_len + comment_len;
    }
    Ok(entries)
}

/// Extract one member's bytes (stored only; DEFLATE gets an actionable error).
fn zip_entry_data(bytes: &[u8], e: &ZipEntry) -> Result<Vec<u8>, String> {
    let lo = e.local_offset as usize;
    if lo + 30 > bytes.len() || &bytes[lo..lo + 4] != b"PK\x03\x04" {
        return Err(format!("npz member {:?} has bad local header", e.name));
    }
    let name_len = u16::from_le_bytes(bytes[lo + 26..lo + 28].try_into().unwrap()) as usize;
    let extra_len = u16::from_le_bytes(bytes[lo + 28..lo + 30].try_into().unwrap()) as usize;
    let start = lo + 30 + name_len + extra_len;
    let end = start + e.comp_size as usize;
    if end > bytes.len() {
        return Err(format!("npz member {:?} out of range", e.name));
    }
    let payload = &bytes[start..end];
    match e.method {
        0 => {
            let data = payload.to_vec();
            if crc32(&data) != e.crc {
                return Err(format!("npz member {:?} failed CRC check", e.name));
            }
            Ok(data)
        }
        8 => Err(format!(
            "npz member {:?} is DEFLATE-compressed; this build has no deflate \
             decoder — re-save with np.savez (not np.savez_compressed)",
            e.name
        )),
        m => Err(format!("npz member {:?} uses unsupported zip method {m}", e.name)),
    }
}

/// Build a stored (uncompressed) `.npz` from `members`.
fn build_npz(members: &[(String, &[u8])]) -> Result<Vec<u8>, String> {
    let mut out: Vec<u8> = Vec::new();
    let mut central: Vec<u8> = Vec::new();
    let mut count: u16 = 0;
    for (name, data) in members {
        let name_b = name.as_bytes();
        if name_b.len() > u16::MAX as usize {
            return Err(format!("npz member name too long: {name:?}"));
        }
        let off = out.len() as u32;
        let crc = crc32(data);
        out.extend_from_slice(b"PK\x03\x04");
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // method: stored
        out.extend_from_slice(&0u16.to_le_bytes()); // time
        out.extend_from_slice(&0u16.to_le_bytes()); // date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_b);
        out.extend_from_slice(data);

        central.extend_from_slice(b"PK\x01\x02");
        central.extend_from_slice(&20u16.to_le_bytes()); // version made by
        central.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central.extend_from_slice(&0u16.to_le_bytes()); // flags
        central.extend_from_slice(&0u16.to_le_bytes()); // method
        central.extend_from_slice(&0u16.to_le_bytes()); // time
        central.extend_from_slice(&0u16.to_le_bytes()); // date
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&(data.len() as u32).to_le_bytes());
        central.extend_from_slice(&(data.len() as u32).to_le_bytes());
        central.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes()); // extra
        central.extend_from_slice(&0u16.to_le_bytes()); // comment
        central.extend_from_slice(&0u16.to_le_bytes()); // disk start
        central.extend_from_slice(&0u16.to_le_bytes()); // int attrs
        central.extend_from_slice(&0u32.to_le_bytes()); // ext attrs
        central.extend_from_slice(&off.to_le_bytes());
        central.extend_from_slice(name_b);
        count = count.saturating_add(1);
    }
    let cd_off = out.len() as u32;
    let cd_size = central.len() as u32;
    out.extend_from_slice(&central);
    out.extend_from_slice(b"PK\x05\x06");
    out.extend_from_slice(&0u16.to_le_bytes()); // disk
    out.extend_from_slice(&0u16.to_le_bytes()); // cd disk
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len
    Ok(out)
}

// ---------------------------------------------------------------------------
// Python-facing methods
// ---------------------------------------------------------------------------

#[pymethods]
impl Array {
    /// `a.save_npy(path)` — write a `.npy` file NumPy can read.
    ///
    /// Dtype round-trips: a float32-backed `Array` writes `'<f4'`, so
    /// `np.load(path)` sees `float32`.
    #[pyo3(signature = (path))]
    pub fn save_npy(&self, path: &str) -> PyResult<()> {
        let bytes = npy_bytes_for(self).map_err(|e| PyIOError::new_err(e))?;
        std::fs::write(path, bytes).map_err(|e| PyIOError::new_err(format!("{path}: {e}")))?;
        Ok(())
    }

    /// `Array.load_npy(path)` — read a `.npy` file (static method).
    ///
    /// Accepts versions 1.0/2.0/3.0 in C or Fortran order.
    #[staticmethod]
    #[pyo3(signature = (path))]
    pub fn load_npy(path: &str) -> PyResult<Array> {
        let bytes = std::fs::read(path).map_err(|e| PyIOError::new_err(format!("{path}: {e}")))?;
        let arr = npy_slice_from_bytes(&bytes).map_err(PyValueError::new_err)?;
        Ok(arr)
    }

    /// `a.save_npz(path, {"x": arr, ...})` — write a `.npz` archive.
    ///
    /// Members are stored uncompressed and CRC-checked; NumPy's
    /// `np.load(path)` reads them directly.
    #[pyo3(signature = (path, arrays))]
    pub fn save_npz(&self, py: Python<'_>, path: &str, arrays: &Bound<'_, PyAny>) -> PyResult<()> {
        let dict = arrays
            .downcast::<PyDict>()
            .map_err(|_| PyTypeError::new_err("save_npz expects a dict of name -> Array"))?;
        if dict.is_empty() {
            return Err(PyValueError::new_err("save_npz got an empty dict"));
        }
        let mut members: Vec<(String, Vec<u8>)> = Vec::with_capacity(dict.len());
        for (k, v) in dict.iter() {
            let name: String = k.extract()?;
            validate_member_name(&name)?;
            let arr: Array = match v.downcast::<Array>() {
                Ok(a) => a.extract()?,
                Err(_) => {
                    return Err(PyTypeError::new_err(format!(
                        "save_npz value for {name:?} must be an Array"
                    )))
                }
            };
            let bytes = npy_bytes_for(&arr).map_err(PyIOError::new_err)?;
            members.push((format!("{name}.npy"), bytes));
        }
        let refs: Vec<(String, &[u8])> = members
            .iter()
            .map(|(n, b)| (n.clone(), b.as_slice()))
            .collect();
        let blob = py
            .allow_threads(|| build_npz(&refs))
            .map_err(PyIOError::new_err)?;
        std::fs::write(path, blob).map_err(|e| PyIOError::new_err(format!("{path}: {e}")))?;
        Ok(())
    }

    /// `Array.load_npz(path)` — read a `.npz` archive into a dict.
    ///
    /// Keys are member names with any `.npy` suffix stripped, matching
    /// NumPy's `allow_pickle=False` naming.
    #[staticmethod]
    #[pyo3(signature = (path))]
    pub fn load_npz(py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        let bytes = std::fs::read(path).map_err(|e| PyIOError::new_err(format!("{path}: {e}")))?;
        let entries = zip_entries(&bytes).map_err(PyValueError::new_err)?;
        let out = PyDict::new(py);
        for e in entries {
            if e.name.ends_with('/') {
                continue; // directory entry
            }
            let payload = zip_entry_data(&bytes, &e).map_err(PyValueError::new_err)?;
            let header = npy_parse_header_prefix_bytes(&payload)
                .map_err(PyValueError::new_err)?;
            let data = &payload[header.data_start as usize..];
            let arr = npy_bytes_to_array(&header, data).map_err(PyValueError::new_err)?;
            let key = e
                .name
                .strip_suffix(".npy")
                .unwrap_or(e.name.as_str())
                .to_string();
            out.set_item(key, arr)?;
        }
        Ok(out.unbind().into_any())
    }

    /// `Array.load_bin(path, rows, cols, dtype="float64")` — raw little-endian
    /// binary blob into an array.
    #[staticmethod]
    #[pyo3(signature = (path, rows, cols, dtype = "float64"))]
    pub fn load_bin(path: &str, rows: usize, cols: usize, dtype: &str) -> PyResult<Array> {
        let kind = dtype_kind(dtype).map_err(PyValueError::new_err)?;
        let n = rows
            .checked_mul(cols)
            .ok_or_else(|| PyValueError::new_err("rows*cols overflow"))?;
        let w = kind.itemsize();
        let bytes =
            std::fs::read(path).map_err(|e| PyIOError::new_err(format!("{path}: {e}")))?;
        if bytes.len() < n * w {
            return Err(PyIOError::new_err(format!(
                "{path}: need {} bytes for {rows}x{cols} {dtype}, got {}",
                n * w,
                bytes.len()
            )));
        }
        let header = NpyHeaderPrefix {
            shape: vec![rows, cols],
            kind,
            fortran: false,
            data_start: 0,
            itemsize: w,
            little: true,
        };
        npy_bytes_to_array(&header, &bytes[..n * w]).map_err(PyValueError::new_err)
    }
}

fn validate_member_name(name: &str) -> PyResult<()> {
    if name.is_empty() {
        return Err(PyValueError::new_err("npz member name is empty"));
    }
    if name.contains('/') || name.contains('\\') || name.contains("..") {
        return Err(PyValueError::new_err(format!(
            "invalid npz member name {name:?} (no '/', '\\' or '..')"
        )));
    }
    Ok(())
}

/// Parse an in-memory `.npy` buffer (used by `load_npz` members).
fn npy_parse_header_prefix_bytes(bytes: &[u8]) -> Result<NpyHeaderPrefix, String> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err("not an .npy buffer (bad magic)".to_string());
    }
    let major = bytes[6];
    let (hlen, preamble) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        2 | 3 => (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        ),
        v => return Err(format!("unsupported npy version {v}.0")),
    };
    if preamble + hlen > bytes.len() {
        return Err("npy header truncated".to_string());
    }
    parse_npy_header_bytes(&bytes[preamble..preamble + hlen], preamble)
}

/// Decode a whole `.npy` buffer into an `Array`.
fn npy_slice_from_bytes(bytes: &[u8]) -> Result<Array, String> {
    let header = npy_parse_header_prefix_bytes(bytes)?;
    let start = header.data_start as usize;
    if start > bytes.len() {
        return Err("npy data offset out of range".to_string());
    }
    npy_bytes_to_array(&header, &bytes[start..])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Declared header length (the u16 in the 10-byte preamble).
    fn declared_len(h: &[u8]) -> usize {
        u16::from_le_bytes([h[8], h[9]]) as usize
    }

    /// The header dict as text.  Skips the 10-byte preamble, which starts with
    /// the 0x93 magic byte and is not valid UTF-8.
    fn header_text(h: &[u8]) -> String {
        String::from_utf8(h[10..].to_vec()).expect("header dict must be UTF-8")
    }

    // -----------------------------------------------------------------------
    // Regression: the header length must include the terminating newline.
    //
    // NumPy reads exactly `hlen` bytes after the preamble and treats the very
    // next byte as payload.  When `hlen` excluded the newline, every file we
    // wrote made NumPy read `b'\n'` as element 0 -- silently corrupting both
    // `.npy` and every member of a `.npz` archive.
    // -----------------------------------------------------------------------
    #[test]
    fn header_length_covers_terminating_newline() {
        for shape in [vec![], vec![5], vec![2, 3], vec![2, 3, 4]] {
            let h = build_npy_header(&shape, NpyKind::F64).unwrap();
            let hdr = &h[10..];
            assert!(hdr.ends_with(b"\n"), "header must end with a newline");
            assert_eq!(
                declared_len(&h),
                hdr.len(),
                "declared hlen must cover the newline (shape {shape:?})"
            );
        }
    }

    #[test]
    fn payload_starts_on_64_byte_boundary() {
        // NumPy requires the data segment to begin at a multiple of 64 bytes.
        for kind in [NpyKind::F64, NpyKind::F32, NpyKind::I64, NpyKind::I8, NpyKind::Bool] {
            for shape in [vec![], vec![7], vec![3, 5], vec![2, 2, 2, 2]] {
                let h = build_npy_header(&shape, kind).unwrap();
                let start = 10 + declared_len(&h);
                assert_eq!(start % 64, 0, "payload must start on a 64-byte boundary");
                assert_eq!(start, h.len(), "nothing may follow the header");
            }
        }
    }

    #[test]
    fn header_round_trips_through_parser() {
        let h = build_npy_header(&[2, 3], NpyKind::F32).unwrap();
        let len = declared_len(&h);
        let parsed = parse_npy_header_bytes(&h[10..10 + len], 10).unwrap();
        assert_eq!(parsed.shape, vec![2, 3]);
        assert_eq!(parsed.itemsize, 4);
        assert!(parsed.little);
        assert!(!parsed.fortran);
        assert_eq!(parsed.data_start as usize, h.len());
    }

    #[test]
    fn one_dimensional_shape_keeps_trailing_comma() {
        // NumPy writes `(5,)`, not `(5)`: a bare `(5)` evaluates to an int and
        // the shape round-trips wrong.
        let h = build_npy_header(&[5], NpyKind::F64).unwrap();
        let text = header_text(&h);
        assert!(text.contains("'shape': (5,)"), "got: {text}");
        let len = declared_len(&h);
        let parsed = parse_npy_header_bytes(&h[10..10 + len], 10).unwrap();
        assert_eq!(parsed.shape, vec![5]);
    }

    #[test]
    fn scalar_shape_is_empty_tuple() {
        let h = build_npy_header(&[], NpyKind::I32).unwrap();
        let len = declared_len(&h);
        let p = parse_npy_header_bytes(&h[10..10 + len], 10).unwrap();
        assert!(p.shape.is_empty());
        assert_eq!(p.itemsize, 4);
        assert_eq!(p.kind.descr(), "<i4");
    }

    #[test]
    fn multi_dim_shape_formatting() {
        let h = build_npy_header(&[2, 3], NpyKind::F64).unwrap();
        let text = header_text(&h);
        assert!(text.contains("'shape': (2, 3)"), "got: {text}");
    }

    // -----------------------------------------------------------------------
    // descr parsing -- this is where the F32 `.npy` hard crash started life.
    // -----------------------------------------------------------------------
    #[test]
    fn descr_round_trips_every_kind() {
        let kinds = [
            NpyKind::F64, NpyKind::F32, NpyKind::I64, NpyKind::I32, NpyKind::I16,
            NpyKind::I8, NpyKind::U64, NpyKind::U32, NpyKind::U16, NpyKind::U8,
            NpyKind::Bool,
        ];
        for kind in kinds {
            let d = kind.descr();
            let (k2, width, little) = descr_info(d).unwrap_or_else(|| panic!("{d} rejected"));
            assert_eq!(k2.descr(), d, "descr mismatch for {d}");
            assert_eq!(width, k2.itemsize(), "width mismatch for {d}");
            assert!(little, "{d} should read as little-endian");
        }
    }

    #[test]
    fn descr_accepts_native_and_explicit_byte_order() {
        assert!(descr_info("f8").unwrap().2, "no prefix means native");
        assert!(descr_info("=i4").unwrap().2, "'=' is little-endian");
        assert!(descr_info("|b1").unwrap().2, "'|' is not-applicable");
        assert!(!descr_info(">u2").unwrap().2, "'>' is big-endian");
    }

    #[test]
    fn descr_rejects_unsupported_types() {
        for bad in ["", "f16", "c16", "x", "f0", "S10", "V8"] {
            assert!(descr_info(bad).is_none(), "{bad:?} should be rejected");
        }
    }

    // -----------------------------------------------------------------------
    // CRC-32, used by the STORED-zip `.npz` writer.
    // -----------------------------------------------------------------------
    #[test]
    fn crc32_matches_ieee_check_value() {
        // The canonical CRC-32/ISO-HDLC check value.
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }
}
