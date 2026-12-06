//! Shaping and slicing operations (head, tail, slice ranges).

use pyo3::prelude::*;

use crate::vector::core::{Vector, Vector32, VectorInt, VectorInt32};

#[pymethods]
impl Vector {
    // -----------------------------------------------------------------------
    // Shaping / slicing
    // -----------------------------------------------------------------------

    /// First n elements.
    pub fn head(&self, n: usize) -> Vector {
        let n = n.min(self.len_internal());
        Vector::new(self.with_slice(|s| s[..n].to_vec()))
    }

    /// Last n elements.
    pub fn tail(&self, n: usize) -> Vector {
        let len = self.len_internal();
        let n = n.min(len);
        Vector::new(self.with_slice(|s| s[len - n..].to_vec()))
    }

    /// Split into chunks of size `chunk_size`.  Last chunk may be smaller.
    pub fn chunks(&self, chunk_size: usize) -> PyResult<Vec<Vector>> {
        if chunk_size == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "chunk_size must be > 0",
            ));
        }
        Ok(self.with_slice(|s| {
            s.chunks(chunk_size)
                .map(|c| Vector::new(c.to_vec()))
                .collect()
        }))
    }

    /// Append a single value, returning a new Vector.
    pub fn append(&self, val: f64) -> Vector {
        let mut v = self.with_slice(|s| s.to_vec());
        v.push(val);
        Vector::new(v)
    }

    /// Concatenate another Vector, returning a new Vector.
    pub fn extend(&self, other: &Vector) -> Vector {
        let mut v = self.with_slice(|s| s.to_vec());
        other.with_slice(|s| v.extend_from_slice(s));
        Vector::new(v)
    }
}

#[pymethods]
impl Vector32 {
    pub fn head(&self, n: usize) -> Vector32 {
        let len = self.len_internal();
        let count = n.min(len);
        Vector32::new(self.with_slice(|s| s[..count].to_vec()))
    }

    pub fn tail(&self, n: usize) -> Vector32 {
        let len = self.len_internal();
        let count = n.min(len);
        Vector32::new(self.with_slice(|s| s[len - count..].to_vec()))
    }

    pub fn chunks(&self, chunk_size: usize) -> PyResult<Vec<Vector32>> {
        if chunk_size == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err("chunk_size must be > 0"));
        }
        Ok(self.with_slice(|s| {
            s.chunks(chunk_size).map(|c| Vector32::new(c.to_vec())).collect()
        }))
    }

    pub fn append(&self, val: f32) -> Vector32 {
        let mut v = self.to_list();
        v.push(val);
        Vector32::new(v)
    }

    pub fn extend(&self, other: &Vector32) -> Vector32 {
        let mut v = self.to_list();
        other.with_slice(|s| v.extend_from_slice(s));
        Vector32::new(v)
    }
}

#[pymethods]
impl VectorInt {
    // ── Head / Tail ─────────────────────────────────────────────────────────

    pub fn head(&self, n: usize) -> VectorInt {
        self.with_slice(|s| {
            let end = n.min(s.len());
            VectorInt::from_slice(&s[..end])
        })
    }

    pub fn tail(&self, n: usize) -> VectorInt {
        self.with_slice(|s| {
            let start = s.len().saturating_sub(n);
            VectorInt::from_slice(&s[start..])
        })
    }

    /// Split into chunks of size `chunk_size`.  Last chunk may be smaller.
    pub fn chunks(&self, chunk_size: usize) -> PyResult<Vec<VectorInt>> {
        if chunk_size == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "chunk_size must be > 0",
            ));
        }
        Ok(self.with_slice(|s| {
            s.chunks(chunk_size)
                .map(|c| VectorInt::from_slice(c))
                .collect()
        }))
    }

    /// Append a single value, returning a new VectorInt.
    pub fn append(&self, val: i64) -> VectorInt {
        let mut v = self.with_slice(|s| s.to_vec());
        v.push(val);
        VectorInt::new(v)
    }

    /// Concatenate another VectorInt, returning a new VectorInt.
    pub fn extend(&self, other: &VectorInt) -> VectorInt {
        let mut v = self.with_slice(|s| s.to_vec());
        other.with_slice(|s| v.extend_from_slice(s));
        VectorInt::new(v)
    }
}
#[pymethods]
impl VectorInt32 {
    // ── Head / Tail ─────────────────────────────────────────────────────────

    pub fn head(&self, n: usize) -> VectorInt32 {
        self.with_slice(|s| {
            let end = n.min(s.len());
            VectorInt32::from_slice(&s[..end])
        })
    }

    pub fn tail(&self, n: usize) -> VectorInt32 {
        self.with_slice(|s| {
            let start = s.len().saturating_sub(n);
            VectorInt32::from_slice(&s[start..])
        })
    }

    /// Split into chunks of size `chunk_size`.  Last chunk may be smaller.
    pub fn chunks(&self, chunk_size: usize) -> PyResult<Vec<VectorInt32>> {
        if chunk_size == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "chunk_size must be > 0",
            ));
        }
        Ok(self.with_slice(|s| {
            s.chunks(chunk_size)
                .map(|c| VectorInt32::from_slice(c))
                .collect()
        }))
    }

    /// Append a single value, returning a new VectorInt32.
    pub fn append(&self, val: i32) -> VectorInt32 {
        let mut v = self.with_slice(|s| s.to_vec());
        v.push(val);
        VectorInt32::new(v)
    }

    /// Concatenate another VectorInt32, returning a new VectorInt32.
    pub fn extend(&self, other: &VectorInt32) -> VectorInt32 {
        let mut v = self.with_slice(|s| s.to_vec());
        other.with_slice(|s| v.extend_from_slice(s));
        VectorInt32::new(v)
    }
}

