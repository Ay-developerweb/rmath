//! Reductions and statistics: internal Rust API (no GIL), GIL-releasing
//! Python wrappers, and cumulative operations.

use pyo3::prelude::*;

use crate::vector::core::Vector;

#[pymethods]
impl Vector {
    // -----------------------------------------------------------------------
    // Cumulative operations
    // -----------------------------------------------------------------------

    /// Prefix sum (cumulative sum).
    ///
    /// Examples:
    ///     >>> Vector([1, 2, 3]).cumsum()
    ///     Vector([1.0, 3.0, 6.0])
    pub fn cumsum(&self) -> Vector {
        let data = self.with_slice(|s| {
            let mut acc = 0.0_f64;
            s.iter()
                .map(|&x| {
                    acc += x;
                    acc
                })
                .collect()
        });
        Vector::new(data)
    }

    /// Prefix product (cumulative product).
    pub fn cumprod(&self) -> Vector {
        let data = self.with_slice(|s| {
            let mut acc = 1.0_f64;
            s.iter()
                .map(|&x| {
                    acc *= x;
                    acc
                })
                .collect()
        });
        Vector::new(data)
    }

    /// Finite differences (first-order): diff[i] = v[i+1] - v[i].
    /// Result has length n-1.
    pub fn diff(&self) -> Vector {
        let data = self.with_slice(|s| {
            if s.len() < 2 {
                return vec![];
            }
            s.windows(2).map(|w| w[1] - w[0]).collect()
        });
        Vector::new(data)
    }

}
