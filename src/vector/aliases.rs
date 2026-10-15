// src/vector/aliases.rs
// Alternate names for existing Vector methods (numpy-style synonyms).
// Users should never need to memorize one canonical spelling.

use pyo3::prelude::*;
use crate::vector::{Vector, Vector32};

#[pymethods]
impl Vector {
    /// Alias of `variance`.
    pub fn var(&self) -> f64 {
        self.variance()
    }

    /// Alias of `std_dev`.
    pub fn std(&self) -> f64 {
        self.std_dev()
    }

    /// Alias of `signum`.
    pub fn sign(&self) -> Vector {
        self.signum()
    }

    /// Alias of `recip`.
    pub fn reciprocal(&self) -> Vector {
        self.recip()
    }

    /// Alias of `abs`.
    pub fn absolute(&self) -> Vector {
        self.abs()
    }
}

#[pymethods]
impl Vector32 {
    /// Alias of `variance`.
    pub fn var(&self) -> f32 {
        self.variance()
    }

    /// Alias of `std_dev`.
    pub fn std(&self) -> f32 {
        self.std_dev()
    }

    /// Alias of `signum`.
    pub fn sign(&self) -> Vector32 {
        self.signum()
    }

    /// Alias of `recip`.
    pub fn reciprocal(&self) -> Vector32 {
        self.recip()
    }

    /// Alias of `abs`.
    pub fn absolute(&self) -> Vector32 {
        self.abs()
    }
}
