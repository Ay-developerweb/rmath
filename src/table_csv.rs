// src/table_csv.rs
// CSV export for `rmath.synth.Table`. Rows are turned into text in parallel and
// written in order, so only a few pieces are held in memory at once. The text is
// the same as Python's `csv` module gives for these values.

use std::fmt::Write as _;
use std::fs::File;
use std::io::Write as _;
use std::path::PathBuf;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::vector::{Vector, VectorBool, VectorInt};

/// Rows formatted by one task.
const PIECE: usize = 16_384;

enum Column {
    Float(Vector),
    Int(VectorInt),
    Bool(VectorBool),
}

/// The values of one column for one piece of rows.
enum Cells {
    Float(Vec<f64>),
    Int(Vec<i64>),
    Bool(Vec<bool>),
}

impl Column {
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(v) = value.extract::<PyRef<Vector>>() {
            return Ok(Column::Float(v.clone()));
        }
        if let Ok(v) = value.extract::<PyRef<VectorInt>>() {
            return Ok(Column::Int(v.clone()));
        }
        if let Ok(v) = value.extract::<PyRef<VectorBool>>() {
            return Ok(Column::Bool(v.clone()));
        }
        Err(PyTypeError::new_err("a column must be a Vector, VectorInt or VectorBool"))
    }

    fn len(&self) -> usize {
        match self {
            Column::Float(v) => v.with_slice(|s| s.len()),
            Column::Int(v) => v.with_slice(|s| s.len()),
            Column::Bool(v) => v.__len__(),
        }
    }

    fn cells(&self, start: usize, stop: usize) -> Cells {
        match self {
            Column::Float(v) => Cells::Float(v.with_slice(|s| s[start..stop].to_vec())),
            Column::Int(v) => Cells::Int(v.with_slice(|s| s[start..stop].to_vec())),
            Column::Bool(v) => {
                let words = v.words();
                Cells::Bool((start..stop).map(|i| words[i >> 6] >> (i & 63) & 1 == 1).collect())
            }
        }
    }
}

/// Two shortest forms can be exactly as close to `x`, as `.2` and `.3` are to
/// `.25`. Python then takes the one ending in an even digit and Rust may not, so
/// this returns Python's digits for such a tie. `count` digits are written, the
/// first of them in the `10^exponent` place.
fn even_tie(x: f64, count: usize, exponent: i32) -> Option<u128> {
    let bits = x.to_bits();
    let biased = (bits >> 52 & 0x7ff) as i32;
    let fraction = bits & ((1u64 << 52) - 1);
    let (mut m, mut e) = match biased {
        0 => (fraction, -1074),
        _ => (fraction | 1u64 << 52, biased - 1075),
    };
    if m == 0 {
        return None;
    }
    e += m.trailing_zeros() as i32;
    m >>= m.trailing_zeros();
    // A tie means `2 * |x| * 10^places` is an odd whole number.
    let places = count as i32 - 1 - exponent;
    if e + 1 + places != 0 {
        return None;
    }
    let five = 5u128.checked_pow(places.unsigned_abs())?;
    let twice = if places >= 0 {
        u128::from(m).checked_mul(five)?
    } else if u128::from(m) % five == 0 {
        u128::from(m) / five
    } else {
        return None;
    };
    let lower = twice / 2;
    Some(lower + lower % 2)
}

/// `x` as Python's `repr` writes it: the shortest digits that read back exactly,
/// with an exponent below 1e-4 and from 1e16.
fn push_float(out: &mut String, x: f64, scratch: &mut String) {
    if x.is_infinite() {
        out.push_str(if x > 0.0 { "inf" } else { "-inf" });
        return;
    }
    scratch.clear();
    let _ = write!(scratch, "{x:e}");
    let (mantissa, exponent) = scratch.split_once('e').unwrap_or((scratch.as_str(), "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let mut digits = match mantissa.strip_prefix('-') {
        Some(rest) => {
            out.push('-');
            rest
        }
        None => mantissa,
    };
    let count = digits.len() - usize::from(digits.contains('.'));
    let tied;
    if let Some(even) = even_tie(x, count, exponent) {
        let mut text = even.to_string();
        if text.len() > 1 {
            text.insert(1, '.');
        }
        // Only if it still reads back as `x`.
        if format!("{text}e{exponent}").parse() == Ok(x.abs()) {
            tied = text;
            digits = &tied;
        }
    }
    if !(-4..16).contains(&exponent) {
        out.push_str(digits);
        out.push('e');
        out.push(if exponent < 0 { '-' } else { '+' });
        let _ = write!(out, "{:02}", exponent.abs());
        return;
    }
    let mut chars = digits.chars().filter(|&c| c != '.');
    if exponent < 0 {
        out.push_str("0.");
        (1..-exponent).for_each(|_| out.push('0'));
        out.extend(chars);
        return;
    }
    (0..=exponent).for_each(|_| out.push(chars.next().unwrap_or('0')));
    out.push('.');
    let before = out.len();
    out.extend(chars);
    if out.len() == before {
        out.push('0');
    }
}

/// `text` as one CSV field, quoted only when it has to be.
fn field(text: &str) -> String {
    if text.contains([',', '"', '\r', '\n']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_string()
    }
}

fn format_rows(
    columns: &[Column],
    labels: &[Option<Vec<String>>],
    start: usize,
    stop: usize,
) -> Result<String, String> {
    let cells: Vec<Cells> = columns.iter().map(|c| c.cells(start, stop)).collect();
    let mut out = String::with_capacity((stop - start) * columns.len() * 12);
    let mut scratch = String::new();
    for row in 0..stop - start {
        let row_begins = out.len();
        for (column, (values, texts)) in cells.iter().zip(labels).enumerate() {
            if column > 0 {
                out.push(',');
            }
            // The code of a category, or None for a blank.
            let code = match values {
                Cells::Float(v) if v[row].is_nan() => continue,
                Cells::Float(v) => v[row] as i64,
                Cells::Int(v) => v[row],
                Cells::Bool(v) => i64::from(v[row]),
            };
            if let Some(texts) = texts {
                let text = usize::try_from(code).ok().and_then(|i| texts.get(i));
                out.push_str(text.ok_or_else(|| format!("no label for code {code}"))?);
                continue;
            }
            match values {
                Cells::Float(v) => push_float(&mut out, v[row], &mut scratch),
                _ => {
                    let _ = write!(out, "{code}");
                }
            }
        }
        // A row holding one blank field is written as "" so it is not lost.
        if columns.len() == 1 && out.len() == row_begins {
            out.push_str("\"\"");
        }
        out.push_str("\r\n");
    }
    Ok(out)
}

#[pyfunction]
pub fn _write_csv(
    py: Python<'_>,
    path: PathBuf,
    names: Vec<String>,
    columns: Vec<Bound<'_, PyAny>>,
    labels: Vec<Option<Vec<String>>>,
) -> PyResult<()> {
    let columns = columns.iter().map(Column::from_py).collect::<PyResult<Vec<_>>>()?;
    let rows = columns.first().map_or(0, Column::len);
    if names.len() != columns.len()
        || labels.len() != columns.len()
        || columns.iter().any(|c| c.len() != rows)
    {
        return Err(PyValueError::new_err("columns, names and labels must match"));
    }
    let labels: Vec<Option<Vec<String>>> = labels
        .into_iter()
        .map(|l| l.map(|texts| texts.iter().map(|t| field(t)).collect()))
        .collect();
    let header: Vec<String> = names.iter().map(|n| field(n)).collect();

    py.allow_threads(move || {
        let mut file = File::create(path)?;
        write!(file, "{}\r\n", header.join(","))?;
        let starts: Vec<usize> = (0..rows).step_by(PIECE).collect();
        for group in starts.chunks(rayon::current_num_threads() * 2) {
            let pieces: Vec<Result<String, String>> = group
                .par_iter()
                .map(|&s| format_rows(&columns, &labels, s, (s + PIECE).min(rows)))
                .collect();
            for piece in pieces {
                file.write_all(piece.map_err(PyValueError::new_err)?.as_bytes())?;
            }
        }
        Ok(())
    })
}
