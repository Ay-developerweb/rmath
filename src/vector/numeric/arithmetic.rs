//! Arithmetic: operators, in-place mutation, and scalar/vector wrappers.

use numpy::PyArray1;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::vector::core::{Vector, Vector32, VectorInt, VectorInt32};
use crate::vector::kernels;
use crate::vector::core::ELEM_PAR_THRESHOLD;

#[inline]
fn floordiv_i64(a: i64, b: i64) -> i64 {
    let q = a.wrapping_div(b);
    let r = a.wrapping_rem(b);
    if r != 0 && (r < 0) != (b < 0) { q.wrapping_sub(1) } else { q }
}

#[inline]
fn pymod_i64(a: i64, b: i64) -> i64 {
    let r = a.wrapping_rem(b);
    if r != 0 && (r < 0) != (b < 0) { r.wrapping_add(b) } else { r }
}

#[inline]
fn floordiv_i32(a: i32, b: i32) -> i32 {
    let q = a.wrapping_div(b);
    let r = a.wrapping_rem(b);
    if r != 0 && (r < 0) != (b < 0) { q.wrapping_sub(1) } else { q }
}

#[inline]
fn pymod_i32(a: i32, b: i32) -> i32 {
    let r = a.wrapping_rem(b);
    if r != 0 && (r < 0) != (b < 0) { r.wrapping_add(b) } else { r }
}

#[inline]
fn pymod_f64(a: f64, b: f64) -> f64 {
    let r = a % b;
    if r != 0.0 && (r < 0.0) != (b < 0.0) { r + b } else { r }
}

#[inline]
fn pymod_f32(a: f32, b: f32) -> f32 {
    let r = a % b;
    if r != 0.0 && (r < 0.0) != (b < 0.0) { r + b } else { r }
}

/// Integer power that wraps on overflow, like NumPy, for any exponent size.
trait WrapPow {
    fn wrap_pow(self, exp: u64) -> Self;
}

macro_rules! impl_wrap_pow {
    ($($t:ty),*) => {$(
        impl WrapPow for $t {
            fn wrap_pow(self, mut exp: u64) -> Self {
                let (mut base, mut out): ($t, $t) = (self, 1);
                while exp > 0 {
                    if exp & 1 == 1 { out = out.wrapping_mul(base); }
                    base = base.wrapping_mul(base);
                    exp >>= 1;
                }
                out
            }
        }
    )*};
}
impl_wrap_pow!(i64, i32);

#[pymethods]
impl Vector {
    // -----------------------------------------------------------------------
    // Scalar / Vec named arithmetic — GIL-releasing wrappers
    // (internal implementations live in the non-pymethods impl block)
    // -----------------------------------------------------------------------

    /// Add a scalar to every element (releases GIL).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([1, 2]).add_scalar(10)
    ///     Vector([11.0, 12.0], dtype=float64)
    #[pyo3(name = "add_scalar")]
    pub fn add_scalar_py(&self, py: Python<'_>, s: f64) -> Vector {
        let this = self.clone();
        py.allow_threads(move || this.add_scalar(s))
    }
    /// Subtract a scalar from every element (releases GIL).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([10, 20]).sub_scalar(5)
    ///     Vector([5.0, 15.0], dtype=float64)
    #[pyo3(name = "sub_scalar")]
    pub fn sub_scalar_py(&self, py: Python<'_>, s: f64) -> Vector {
        let this = self.clone();
        py.allow_threads(move || this.sub_scalar(s))
    }
    /// Multiply every element by a scalar (releases GIL).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([1, 2]).mul_scalar(3)
    ///     Vector([3.0, 6.0], dtype=float64)
    #[pyo3(name = "mul_scalar")]
    pub fn mul_scalar_py(&self, py: Python<'_>, s: f64) -> Vector {
        let this = self.clone();
        py.allow_threads(move || this.mul_scalar(s))
    }
    /// Divide every element by a scalar (releases GIL). Raises `ZeroDivisionError` on zero divisor.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([10, 20]).div_scalar(2)
    ///     Vector([5.0, 10.0], dtype=float64)
    #[pyo3(name = "div_scalar")]
    pub fn div_scalar_py(&self, py: Python<'_>, s: f64) -> PyResult<Vector> {
        if s == 0.0 {
            return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
                "division by zero",
            ));
        }
        let this = self.clone();
        py.allow_threads(move || Ok(this.map_internal(move |x| x / s)))
    }

}

#[pymethods]
impl Vector {
    // Python In-Place Dunders
    pub fn __iadd__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<f64>() {
            crate::borrow_mut_waiting(slf).add_assign_scalar(s);
            return Ok(());
        }
        if other.as_ptr() == slf.as_ptr() {
            let data: Vec<f64> = slf.borrow().with_slice(|s| s.to_vec());
            let tmp = Vector::new(data);
            crate::borrow_mut_waiting(slf).add_assign_vec(&tmp)?;
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            crate::borrow_mut_waiting(slf).add_assign_vec(&v)?;
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
            let o = v.to_f64();
            crate::borrow_mut_waiting(slf).add_assign_vec(&o)?;
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let o = v.to_f64();
            crate::borrow_mut_waiting(slf).add_assign_vec(&o)?;
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::VectorInt32>>() {
            let o = v.to_f64();
            crate::borrow_mut_waiting(slf).add_assign_vec(&o)?;
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<f64>>() {
            let tmp = Vector::new(seq);
            crate::borrow_mut_waiting(slf).add_assign_vec(&tmp)?;
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, Vector32, VectorInt, VectorInt32, or sequence"))
    }

    pub fn __isub__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<f64>() {
            crate::borrow_mut_waiting(slf).sub_assign_scalar(s);
            return Ok(());
        }
        if other.as_ptr() == slf.as_ptr() {
            let data: Vec<f64> = slf.borrow().with_slice(|s| s.to_vec());
            let tmp = Vector::new(data);
            crate::borrow_mut_waiting(slf).sub_assign_vec(&tmp)?;
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            crate::borrow_mut_waiting(slf).sub_assign_vec(&v)?;
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
            let o = v.to_f64();
            crate::borrow_mut_waiting(slf).sub_assign_vec(&o)?;
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let o = v.to_f64();
            crate::borrow_mut_waiting(slf).sub_assign_vec(&o)?;
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::VectorInt32>>() {
            let o = v.to_f64();
            crate::borrow_mut_waiting(slf).sub_assign_vec(&o)?;
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<f64>>() {
            let tmp = Vector::new(seq);
            crate::borrow_mut_waiting(slf).sub_assign_vec(&tmp)?;
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, Vector32, VectorInt, VectorInt32, or sequence"))
    }

    pub fn __imul__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<f64>() {
            crate::borrow_mut_waiting(slf).mul_assign_scalar(s);
            return Ok(());
        }
        if other.as_ptr() == slf.as_ptr() {
            let data: Vec<f64> = slf.borrow().with_slice(|s| s.to_vec());
            let tmp = Vector::new(data);
            crate::borrow_mut_waiting(slf).mul_assign_vec(&tmp)?;
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            crate::borrow_mut_waiting(slf).mul_assign_vec(&v)?;
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
            let o = v.to_f64();
            crate::borrow_mut_waiting(slf).mul_assign_vec(&o)?;
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let o = v.to_f64();
            crate::borrow_mut_waiting(slf).mul_assign_vec(&o)?;
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::VectorInt32>>() {
            let o = v.to_f64();
            crate::borrow_mut_waiting(slf).mul_assign_vec(&o)?;
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<f64>>() {
            let tmp = Vector::new(seq);
            crate::borrow_mut_waiting(slf).mul_assign_vec(&tmp)?;
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, Vector32, VectorInt, VectorInt32, or sequence"))
    }

    pub fn __itruediv__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<f64>() {
            if s == 0.0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero"));
            }
            crate::borrow_mut_waiting(slf).div_assign_scalar(s);
            return Ok(());
        }
        if other.as_ptr() == slf.as_ptr() {
            let data: Vec<f64> = slf.borrow().with_slice(|s| s.to_vec());
            let tmp = Vector::new(data);
            crate::borrow_mut_waiting(slf).div_assign_vec(&tmp)?;
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            crate::borrow_mut_waiting(slf).div_assign_vec(&v)?;
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
            let o = v.to_f64();
            crate::borrow_mut_waiting(slf).div_assign_vec(&o)?;
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let o = v.to_f64();
            crate::borrow_mut_waiting(slf).div_assign_vec(&o)?;
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::VectorInt32>>() {
            let o = v.to_f64();
            crate::borrow_mut_waiting(slf).div_assign_vec(&o)?;
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<f64>>() {
            let tmp = Vector::new(seq);
            crate::borrow_mut_waiting(slf).div_assign_vec(&tmp)?;
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, Vector32, VectorInt, VectorInt32, or sequence"))
    }

}

#[pymethods]
impl Vector {
    // -----------------------------------------------------------------------
    // In-Place Mutating Operations (Zero Allocation / Buffer Reuse)
    // -----------------------------------------------------------------------

    /// In-place addition. Accepts a float, Vector, or Vector32.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([1, 2, 3])
    ///     >>> v.add_(10); v
    ///     Vector([11.0, 12.0, 13.0], dtype=float64)
    pub fn add_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        if other.as_ptr() == slf.as_ptr() {
            Self::__iadd__(slf, other)?;
            return Ok(slf.clone());
        }
        let mut slf_mut = crate::borrow_mut_waiting(slf);
        if let Ok(s) = other.extract::<f64>() {
            slf_mut.add_assign_scalar(s);
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            slf_mut.add_assign_vec(&v)?;
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v32) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
            let other_f64 = v32.to_f64();
            slf_mut.add_assign_vec(&other_f64)?;
            drop(slf_mut);
            return Ok(slf.clone());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, or Vector32"))
    }

    /// In-place subtraction. Accepts a float, Vector, or Vector32.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([10, 20, 30])
    ///     >>> v.sub_(5); v
    ///     Vector([5.0, 15.0, 25.0], dtype=float64)
    pub fn sub_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        if other.as_ptr() == slf.as_ptr() {
            Self::__isub__(slf, other)?;
            return Ok(slf.clone());
        }
        let mut slf_mut = crate::borrow_mut_waiting(slf);
        if let Ok(s) = other.extract::<f64>() {
            slf_mut.sub_assign_scalar(s);
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            slf_mut.sub_assign_vec(&v)?;
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v32) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
            let other_f64 = v32.to_f64();
            slf_mut.sub_assign_vec(&other_f64)?;
            drop(slf_mut);
            return Ok(slf.clone());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, or Vector32"))
    }

    /// In-place multiplication. Accepts a float, Vector, or Vector32.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([1, 2, 3])
    ///     >>> v.mul_(2); v
    ///     Vector([2.0, 4.0, 6.0], dtype=float64)
    pub fn mul_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        if other.as_ptr() == slf.as_ptr() {
            Self::__imul__(slf, other)?;
            return Ok(slf.clone());
        }
        let mut slf_mut = crate::borrow_mut_waiting(slf);
        if let Ok(s) = other.extract::<f64>() {
            slf_mut.mul_assign_scalar(s);
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            slf_mut.mul_assign_vec(&v)?;
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v32) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
            let other_f64 = v32.to_f64();
            slf_mut.mul_assign_vec(&other_f64)?;
            drop(slf_mut);
            return Ok(slf.clone());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, or Vector32"))
    }

    /// In-place division. Accepts a float, Vector, or Vector32. Raises `ZeroDivisionError` on zero divisor.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([10, 20, 30])
    ///     >>> v.div_(2); v
    ///     Vector([5.0, 10.0, 15.0], dtype=float64)
    pub fn div_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        if other.as_ptr() == slf.as_ptr() {
            Self::__itruediv__(slf, other)?;
            return Ok(slf.clone());
        }
        let mut slf_mut = crate::borrow_mut_waiting(slf);
        if let Ok(s) = other.extract::<f64>() {
            if s == 0.0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero"));
            }
            slf_mut.div_assign_scalar(s);
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            slf_mut.div_assign_vec(&v)?;
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v32) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
            let other_f64 = v32.to_f64();
            slf_mut.div_assign_vec(&other_f64)?;
            drop(slf_mut);
            return Ok(slf.clone());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, or Vector32"))
    }

    /// In-place addition of a scalar.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([1, 2, 3])
    ///     >>> v.add_scalar_(10); v
    ///     Vector([11.0, 12.0, 13.0], dtype=float64)
    pub fn add_scalar_<'py>(slf: &Bound<'py, Self>, s: f64) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).add_assign_scalar(s);
        slf.clone()
    }

    /// In-place subtraction of a scalar.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([10, 20, 30])
    ///     >>> v.sub_scalar_(5); v
    ///     Vector([5.0, 15.0, 25.0], dtype=float64)
    pub fn sub_scalar_<'py>(slf: &Bound<'py, Self>, s: f64) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).sub_assign_scalar(s);
        slf.clone()
    }

    /// In-place multiplication by a scalar.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([1, 2, 3])
    ///     >>> v.mul_scalar_(2); v
    ///     Vector([2.0, 4.0, 6.0], dtype=float64)
    pub fn mul_scalar_<'py>(slf: &Bound<'py, Self>, s: f64) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).mul_assign_scalar(s);
        slf.clone()
    }

    /// In-place division by a scalar. Raises `ZeroDivisionError` on zero divisor.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([10, 20, 30])
    ///     >>> v.div_scalar_(2); v
    ///     Vector([5.0, 10.0, 15.0], dtype=float64)
    pub fn div_scalar_<'py>(slf: &Bound<'py, Self>, s: f64) -> PyResult<Bound<'py, Self>> {
        if s == 0.0 {
            return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero"));
        }
        crate::borrow_mut_waiting(slf).div_assign_scalar(s);
        Ok(slf.clone())
    }

    /// In-place element-wise sine.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([0, 1, 2])
    ///     >>> v.sin_(); v
    ///     Vector([0.0, 0.84147098, 0.90929743], dtype=float64)
    pub fn sin_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).sin_assign();
        slf.clone()
    }

    /// In-place element-wise cosine.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([0, 1, 2])
    ///     >>> v.cos_(); v
    ///     Vector([1.0, 0.54030231, -0.41614684], dtype=float64)
    pub fn cos_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).cos_assign();
        slf.clone()
    }

    /// In-place element-wise natural exponential: e^x.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([0, 1, 2])
    ///     >>> v.exp_(); v
    ///     Vector([1.0, 2.71828183, 7.3890561], dtype=float64)
    pub fn exp_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).exp_assign();
        slf.clone()
    }

    /// In-place element-wise square root.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([1, 4, 9])
    ///     >>> v.sqrt_(); v
    ///     Vector([1.0, 2.0, 3.0], dtype=float64)
    pub fn sqrt_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).sqrt_assign();
        slf.clone()
    }

    /// In-place element-wise absolute value.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([-1, 2, -3])
    ///     >>> v.abs_(); v
    ///     Vector([1.0, 2.0, 3.0], dtype=float64)
    pub fn abs_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).abs_assign();
        slf.clone()
    }

    /// In-place clamp elements to [min, max].
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> v = Vector([-3, 0, 4])
    ///     >>> v.clamp_(-1, 2); v
    ///     Vector([-1.0, 0.0, 2.0], dtype=float64)
    pub fn clamp_<'py>(slf: &Bound<'py, Self>, min: f64, max: f64) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).clamp_assign(min, max);
        slf.clone()
    }

}

#[pymethods]
impl Vector {
    // -----------------------------------------------------------------------
    // Arithmetic operators
    // -----------------------------------------------------------------------

    /// Addition operator: self + other.
    ///
    /// Supports addition with a scalar (float) or another Vector.
    /// Parallelized for large vectors.
    pub fn __add__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            let n = this.len_internal();
            let res = if n >= ELEM_PAR_THRESHOLD {
                py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a + b))
            } else {
                this.zip_map_internal(&other, move |a, b| a + b)
            };
            return res.map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(_a) = rhs.extract::<PyRef<crate::array::core::Array>>() {
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        }
        if let Ok(s) = rhs.extract::<f64>() {
            let this = self.clone();
            let n = this.len_internal();
            let res = if n >= ELEM_PAR_THRESHOLD {
                py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| x + s)))
            } else {
                Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| x + s))
            };
            return res.map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v32) = rhs.extract::<PyRef<crate::vector::core::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a + b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a + b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::core::VectorInt32>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a + b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
    }

    pub fn __radd__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__add__(lhs)
    }

    /// Subtraction operator: self - other.
    ///
    /// Supports subtraction of a scalar (float) or another Vector.
    /// Parallelized for large vectors.
    pub fn __sub__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            let n = this.len_internal();
            let res = if n >= ELEM_PAR_THRESHOLD {
                py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a - b))
            } else {
                this.zip_map_internal(&other, move |a, b| a - b)
            };
            return res.map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(_a) = rhs.extract::<PyRef<crate::array::core::Array>>() {
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        }
        if let Ok(s) = rhs.extract::<f64>() {
            let this = self.clone();
            let n = this.len_internal();
            let res = if n >= ELEM_PAR_THRESHOLD {
                py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| x - s)))
            } else {
                Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| x - s))
            };
            return res.map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v32) = rhs.extract::<PyRef<crate::vector::core::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a - b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a - b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::core::VectorInt32>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a - b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
    }

    pub fn __rsub__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let py = lhs.py();
        if let Ok(_a) = lhs.extract::<PyRef<crate::array::core::Array>>() {
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        }
        if let Ok(s) = lhs.extract::<f64>() {
            let this = self.clone();
            return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| s - x))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v) = lhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| a - b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v32) = lhs.extract::<PyRef<crate::vector::core::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| a - b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = lhs.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| a - b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = lhs.extract::<PyRef<crate::vector::core::VectorInt32>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| a - b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
    }

    /// Multiplication operator: self * other.
    ///
    /// Supports multiplication by a scalar (float) or another Vector.
    /// Parallelized for large vectors.
    pub fn __mul__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            let n = this.len_internal();
            let res = if n >= ELEM_PAR_THRESHOLD {
                py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a * b))
            } else {
                this.zip_map_internal(&other, move |a, b| a * b)
            };
            return res.map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(_a) = rhs.extract::<PyRef<crate::array::core::Array>>() {
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        }
        if let Ok(s) = rhs.extract::<f64>() {
            let this = self.clone();
            let n = this.len_internal();
            let res = if n >= ELEM_PAR_THRESHOLD {
                py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| x * s)))
            } else {
                Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| x * s))
            };
            return res.map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v32) = rhs.extract::<PyRef<crate::vector::core::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a * b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a * b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::core::VectorInt32>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a * b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
    }

    pub fn __rmul__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__mul__(lhs)
    }

    /// True division operator: self / other.
    ///
    /// Supports division by a scalar (float) or another Vector.
    /// Parallelized for large vectors.
    ///
    /// Note: Vector-Vector division follows IEEE-754 semantics (0-divisors
    /// yield inf/nan). Scalar division by 0.0 raises `ZeroDivisionError`.
    pub fn __truediv__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            let n = this.len_internal();
            let res = if n >= ELEM_PAR_THRESHOLD {
                py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a / b))
            } else {
                this.zip_map_internal(&other, move |a, b| a / b)
            };
            return res.map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(_a) = rhs.extract::<PyRef<crate::array::core::Array>>() {
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        }
        if let Ok(s) = rhs.extract::<f64>() {
            if s == 0.0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero"));
            }
            let this = self.clone();
            let n = this.len_internal();
            let res = if n >= ELEM_PAR_THRESHOLD {
                py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| x / s)))
            } else {
                Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| x / s))
            };
            return res.map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v32) = rhs.extract::<PyRef<crate::vector::core::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a / b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a / b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::core::VectorInt32>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a / b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
    }

    pub fn __rtruediv__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let py = lhs.py();
        if let Ok(_a) = lhs.extract::<PyRef<crate::array::core::Array>>() {
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        }
        if let Ok(s) = lhs.extract::<f64>() {
            let this = self.clone();
            return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| s / x))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v) = lhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| a / b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v32) = lhs.extract::<PyRef<crate::vector::core::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| a / b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = lhs.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| a / b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = lhs.extract::<PyRef<crate::vector::core::VectorInt32>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| a / b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
    }

    pub fn __rfloordiv__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let py = lhs.py();
        if let Ok(_a) = lhs.extract::<PyRef<crate::array::core::Array>>() {
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        }
        if let Ok(s) = lhs.extract::<f64>() {
            let this = self.clone();
            return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| (s / x).floor()))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v) = lhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| (a / b).floor())).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v32) = lhs.extract::<PyRef<crate::vector::core::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| (a / b).floor())).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = lhs.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| (a / b).floor())).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = lhs.extract::<PyRef<crate::vector::core::VectorInt32>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| (a / b).floor())).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
    }

    pub fn __rmod__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let py = lhs.py();
        if let Ok(_a) = lhs.extract::<PyRef<crate::array::core::Array>>() {
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        }
        if let Ok(s) = lhs.extract::<f64>() {
            let this = self.clone();
            return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| pymod_f64(s, x)))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v) = lhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| pymod_f64(a, b))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v32) = lhs.extract::<PyRef<crate::vector::core::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| pymod_f64(a, b))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = lhs.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| pymod_f64(a, b))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = lhs.extract::<PyRef<crate::vector::core::VectorInt32>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| pymod_f64(a, b))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
    }

    pub fn __floordiv__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Ok(s) = rhs.extract::<f64>() {
            if s == 0.0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
                    "division by zero",
                ));
            }
            let this = self.clone();
            return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| (x / s).floor()))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| (a / b).floor())).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v32) = rhs.extract::<PyRef<crate::vector::core::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| (a / b).floor())).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| (a / b).floor())).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::core::VectorInt32>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| (a / b).floor())).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
    }

    pub fn __mod__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Ok(s) = rhs.extract::<f64>() {
            if s == 0.0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
                    "modulo by zero",
                ));
            }
            let this = self.clone();
            return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| pymod_f64(x, s)))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| pymod_f64(a, b))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| pymod_f64(a, b))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::core::VectorInt32>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| pymod_f64(a, b))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v32) = rhs.extract::<PyRef<crate::vector::core::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| pymod_f64(a, b))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
    }

    pub fn __pow__(
        &self,
        exp: &Bound<'_, PyAny>,
        _modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyObject> {
        let py = exp.py();
        if let Ok(s) = exp.extract::<f64>() {
            let this = self.clone();
            // Fast paths for the common exponents (mirrors numpy's power
            // fast paths); libm powf costs ~9ns/element vs ~0.5ns here.
            if s == 0.0 {
                return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, |_| 1.0))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
            }
            if s == 1.0 {
                return Ok(this.into_pyobject(py).unwrap().into_any().unbind());
            }
            if s == 2.0 {
                return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, |x| x * x))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
            }
            if s == 3.0 {
                return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, |x| x * x * x))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
            }
            if s == -1.0 {
                return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, |x| 1.0 / x))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
            }
            if s == 0.5 {
                return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, |x| x.sqrt()))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
            }
            return py.allow_threads(move || Ok(this.map_internal(move |x| x.powf(s)))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v) = exp.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = (*v).clone();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a.powf(b))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(v32) = exp.extract::<PyRef<crate::vector::core::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a.powf(b))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = exp.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a.powf(b))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi32) = exp.extract::<PyRef<crate::vector::core::VectorInt32>>() {
            let this = self.clone();
            let other = vi32.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a.powf(b))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(seq) = exp.extract::<Vec<f64>>() {
            let this = self.clone();
            let other = Vector::new(seq);
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a.powf(b))).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
    }

    pub fn __rpow__(&self, base: &Bound<'_, PyAny>, _modulo: Option<&Bound<'_, PyAny>>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = base.extract::<f64>() {
                return Ok(self.map_internal(move |x| s.powf(x)).into_py(py));
            }
            if let Ok(seq) = base.extract::<Vec<f64>>() {
                let b = Vector::new(seq);
                return Ok(b.zip_map_internal(self, |s, x| s.powf(x))?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    /// Element-wise power: self^exp.
    ///
    /// Accepts a float exponent or a Vector of per-element exponents.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([2, 3]).pow(2)
    ///     Vector([4.0, 9.0], dtype=float64)
    pub fn pow(&self, exp: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__pow__(exp, None)
    }

    /// Unary negation: -self.
    pub fn __neg__(&self, py: Python<'_>) -> Vector {
        let this = self.clone();
        py.allow_threads(move || this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| -x))
    }
    /// Unary positive: +self (returns a copy).
    pub fn __pos__(&self) -> Vector {
        self.clone()
    }
    /// Absolute value: abs(self).
    pub fn __abs__(&self, py: Python<'_>) -> Vector {
        let this = self.clone();
        py.allow_threads(move || this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| x.abs()))
    }

    /// Element-wise addition. Accepts a Vector, Vector32, or scalar.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([1, 2]).add(Vector([3, 4]))
    ///     Vector([4.0, 6.0], dtype=float64)
    ///     >>> Vector([1, 2]).add(10)
    ///     Vector([11.0, 12.0], dtype=float64)
    pub fn add(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__add__(other)
    }
    /// Element-wise subtraction. Accepts a Vector, Vector32, or scalar.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([5, 7]).sub(Vector([1, 2]))
    ///     Vector([4.0, 5.0], dtype=float64)
    /// Element-wise subtraction. Accepts a Vector, Vector32, or scalar.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([5, 7]).sub(Vector([1, 2]))
    ///     Vector([4.0, 5.0], dtype=float64)
    pub fn sub(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__sub__(other)
    }
    /// Element-wise multiplication. Accepts a Vector, Vector32, or scalar.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([2, 3]).mul(Vector([4, 5]))
    ///     Vector([8.0, 15.0], dtype=float64)
    pub fn mul(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__mul__(other)
    }
    /// Element-wise division. Accepts a Vector, Vector32, or scalar.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([4, 6]).div(Vector([2, 3]))
    ///     Vector([2.0, 2.0], dtype=float64)
    pub fn div(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__truediv__(other)
    }

    /// Element-wise addition with another Vector (typed, fast path).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([1, 2]).add_vec(Vector([3, 4]))
    ///     Vector([4.0, 6.0], dtype=float64)
    pub fn add_vec(&self, other: &Vector) -> PyResult<Vector> {
        self.zip_map_internal(other, |a, b| a + b)
    }
    /// Element-wise subtraction with another Vector (typed, fast path).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([5, 7]).sub_vec(Vector([1, 2]))
    ///     Vector([4.0, 5.0], dtype=float64)
    pub fn sub_vec(&self, other: &Vector) -> PyResult<Vector> {
        self.zip_map_internal(other, |a, b| a - b)
    }
    /// Element-wise multiplication with another Vector (typed, fast path).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([2, 3]).mul_vec(Vector([4, 5]))
    ///     Vector([8.0, 15.0], dtype=float64)
    pub fn mul_vec(&self, other: &Vector) -> PyResult<Vector> {
        self.zip_map_internal(other, |a, b| a * b)
    }
    /// Element-wise division with another Vector (typed, fast path).
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([4, 6]).div_vec(Vector([2, 3]))
    ///     Vector([2.0, 2.0], dtype=float64)
    pub fn div_vec(&self, other: &Vector) -> PyResult<Vector> {
        self.zip_map_internal(other, |a, b| a / b)
    }

    /// Return a shallow/COW clone of this Vector.
    #[pyo3(name = "copy")]
    pub fn copy_py(&self) -> Self {
        self.clone()
    }

    /// Return a shallow/COW clone of this Vector (PyTorch alias).
    #[pyo3(name = "clone")]
    pub fn clone_py(&self) -> Self {
        self.clone()
    }

    /// Floor division (alias of `__floordiv__`).
    pub fn floordiv(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__floordiv__(other) }

    /// Modulo (alias of `__mod__`).
    pub fn modulo(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__mod__(other) }

}

#[pymethods]
impl Vector32 {
    // -----------------------------------------------------------------------
    // In-Place Operations
    // -----------------------------------------------------------------------

    pub fn add_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        if other.as_ptr() == slf.as_ptr() {
            Self::__iadd__(slf, other)?;
            return Ok(slf.clone());
        }
        let mut slf_mut = crate::borrow_mut_waiting(slf);
        if let Ok(s) = other.extract::<f32>() {
            slf_mut.with_mut_slice(|slice| {
                for x in slice.iter_mut() { *x += s; }
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            let n = slf_mut.len_internal();
            if n != v.len_internal() {
                return Err(pyo3::exceptions::PyValueError::new_err("Vector lengths must match"));
            }
            slf_mut.with_mut_slice(|s1| {
                v.with_slice(|s2| {
                    for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a += b; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v64) = other.extract::<PyRef<Vector>>() {
            let n = slf_mut.len_internal();
            if n != v64.len_internal() {
                return Err(pyo3::exceptions::PyValueError::new_err("Vector lengths must match"));
            }
            slf_mut.with_mut_slice(|s1| {
                v64.with_slice(|s2| {
                    for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a += b as f32; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector32, or Vector"))
    }

    pub fn sub_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        if other.as_ptr() == slf.as_ptr() {
            Self::__isub__(slf, other)?;
            return Ok(slf.clone());
        }
        let mut slf_mut = crate::borrow_mut_waiting(slf);
        if let Ok(s) = other.extract::<f32>() {
            slf_mut.with_mut_slice(|slice| {
                for x in slice.iter_mut() { *x -= s; }
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            let n = slf_mut.len_internal();
            if n != v.len_internal() {
                return Err(pyo3::exceptions::PyValueError::new_err("Vector lengths must match"));
            }
            slf_mut.with_mut_slice(|s1| {
                v.with_slice(|s2| {
                    for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a -= b; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector32"))
    }

    pub fn mul_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        if other.as_ptr() == slf.as_ptr() {
            Self::__imul__(slf, other)?;
            return Ok(slf.clone());
        }
        let mut slf_mut = crate::borrow_mut_waiting(slf);
        if let Ok(s) = other.extract::<f32>() {
            slf_mut.with_mut_slice(|slice| {
                for x in slice.iter_mut() { *x *= s; }
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            let n = slf_mut.len_internal();
            if n != v.len_internal() {
                return Err(pyo3::exceptions::PyValueError::new_err("Vector lengths must match"));
            }
            slf_mut.with_mut_slice(|s1| {
                v.with_slice(|s2| {
                    for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a *= b; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector32"))
    }

    pub fn div_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        if other.as_ptr() == slf.as_ptr() {
            Self::__itruediv__(slf, other)?;
            return Ok(slf.clone());
        }
        let mut slf_mut = crate::borrow_mut_waiting(slf);
        if let Ok(s) = other.extract::<f32>() {
            if s == 0.0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero"));
            }
            slf_mut.with_mut_slice(|slice| {
                for x in slice.iter_mut() { *x /= s; }
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            let n = slf_mut.len_internal();
            if n != v.len_internal() {
                return Err(pyo3::exceptions::PyValueError::new_err("Vector lengths must match"));
            }
            slf_mut.with_mut_slice(|s1| {
                v.with_slice(|s2| {
                    for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a /= b; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector32"))
    }

    pub fn add_scalar_<'py>(slf: &Bound<'py, Self>, s: f32) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).with_mut_slice(|slice| {
            for x in slice.iter_mut() { *x += s; }
        });
        slf.clone()
    }

    pub fn sub_scalar_<'py>(slf: &Bound<'py, Self>, s: f32) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).with_mut_slice(|slice| {
            for x in slice.iter_mut() { *x -= s; }
        });
        slf.clone()
    }

    pub fn mul_scalar_<'py>(slf: &Bound<'py, Self>, s: f32) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).with_mut_slice(|slice| {
            for x in slice.iter_mut() { *x *= s; }
        });
        slf.clone()
    }

    pub fn div_scalar_<'py>(slf: &Bound<'py, Self>, s: f32) -> PyResult<Bound<'py, Self>> {
        if s == 0.0 {
            return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero"));
        }
        crate::borrow_mut_waiting(slf).with_mut_slice(|slice| {
            for x in slice.iter_mut() { *x /= s; }
        });
        Ok(slf.clone())
    }

    pub fn sin_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).with_mut_slice(|s| {
            kernels::apply_kernel_inplace_f32(s, kernels::fast_sin_f32);
        });
        slf.clone()
    }

    pub fn cos_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).with_mut_slice(|s| {
            kernels::apply_kernel_inplace_f32(s, kernels::fast_cos_f32);
        });
        slf.clone()
    }

    pub fn exp_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).with_mut_slice(|s| {
            kernels::apply_kernel_inplace_f32(s, kernels::fast_exp_f32);
        });
        slf.clone()
    }

    pub fn sqrt_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).with_mut_slice(|s| {
            kernels::apply_kernel_inplace_f32(s, kernels::fast_sqrt_f32);
        });
        slf.clone()
    }

    pub fn abs_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).with_mut_slice(|s| {
            for x in s.iter_mut() { *x = x.abs(); }
        });
        slf.clone()
    }

    pub fn clamp_<'py>(slf: &Bound<'py, Self>, min: f32, max: f32) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).with_mut_slice(|s| {
            for x in s.iter_mut() { *x = crate::clip_value(*x, min, max); }
        });
        slf.clone()
    }

    // In-Place Dunders
    pub fn __iadd__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<f32>() {
            crate::borrow_mut_waiting(slf).with_mut_slice(|slice| { for x in slice.iter_mut() { *x += s; } });
            return Ok(());
        }
        if other.as_ptr() == slf.as_ptr() {
            crate::borrow_mut_waiting(slf).with_mut_slice(|s| { for x in s.iter_mut() { *x += *x; } });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let n = g.len_internal();
            if n != v.len_internal() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            g.with_mut_slice(|s1| {
                v.with_slice(|s2| { for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a += b; } });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let n = g.len_internal();
            if n != v.len_internal() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            g.with_mut_slice(|s1| {
                v.with_slice(|s2| { for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a += b as f32; } });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let n = g.len_internal();
            if n != v.len_internal() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            g.with_mut_slice(|s1| {
                v.with_slice(|s2| { for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a += b as f32; } });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::VectorInt32>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let n = g.len_internal();
            if n != v.len_internal() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            g.with_mut_slice(|s1| {
                v.with_slice(|s2| { for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a += b as f32; } });
            });
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<f64>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let n = g.len_internal();
            if n != seq.len() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            g.with_mut_slice(|s1| { for (a, b) in s1.iter_mut().zip(seq.iter()) { *a += *b as f32; } });
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector32, Vector, VectorInt, VectorInt32, or sequence"))
    }

    pub fn __isub__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<f32>() {
            crate::borrow_mut_waiting(slf).with_mut_slice(|slice| { for x in slice.iter_mut() { *x -= s; } });
            return Ok(());
        }
        if other.as_ptr() == slf.as_ptr() {
            crate::borrow_mut_waiting(slf).with_mut_slice(|s| { for x in s.iter_mut() { *x -= *x; } });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let n = g.len_internal();
            if n != v.len_internal() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            g.with_mut_slice(|s1| {
                v.with_slice(|s2| { for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a -= b; } });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let n = g.len_internal();
            if n != v.len_internal() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            g.with_mut_slice(|s1| {
                v.with_slice(|s2| { for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a -= b as f32; } });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let n = g.len_internal();
            if n != v.len_internal() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            g.with_mut_slice(|s1| {
                v.with_slice(|s2| { for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a -= b as f32; } });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::VectorInt32>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let n = g.len_internal();
            if n != v.len_internal() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            g.with_mut_slice(|s1| {
                v.with_slice(|s2| { for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a -= b as f32; } });
            });
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<f64>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let n = g.len_internal();
            if n != seq.len() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            g.with_mut_slice(|s1| { for (a, b) in s1.iter_mut().zip(seq.iter()) { *a -= *b as f32; } });
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector32, Vector, VectorInt, VectorInt32, or sequence"))
    }

    pub fn __imul__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<f32>() {
            crate::borrow_mut_waiting(slf).with_mut_slice(|slice| { for x in slice.iter_mut() { *x *= s; } });
            return Ok(());
        }
        if other.as_ptr() == slf.as_ptr() {
            crate::borrow_mut_waiting(slf).with_mut_slice(|s| { for x in s.iter_mut() { *x *= *x; } });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let n = g.len_internal();
            if n != v.len_internal() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            g.with_mut_slice(|s1| {
                v.with_slice(|s2| { for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a *= b; } });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let n = g.len_internal();
            if n != v.len_internal() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            g.with_mut_slice(|s1| {
                v.with_slice(|s2| { for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a *= b as f32; } });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let n = g.len_internal();
            if n != v.len_internal() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            g.with_mut_slice(|s1| {
                v.with_slice(|s2| { for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a *= b as f32; } });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::VectorInt32>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let n = g.len_internal();
            if n != v.len_internal() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            g.with_mut_slice(|s1| {
                v.with_slice(|s2| { for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a *= b as f32; } });
            });
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<f64>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let n = g.len_internal();
            if n != seq.len() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            g.with_mut_slice(|s1| { for (a, b) in s1.iter_mut().zip(seq.iter()) { *a *= *b as f32; } });
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector32, Vector, VectorInt, VectorInt32, or sequence"))
    }

    pub fn __itruediv__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<f32>() {
            if s == 0.0 { return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero")); }
            crate::borrow_mut_waiting(slf).with_mut_slice(|slice| { for x in slice.iter_mut() { *x /= s; } });
            return Ok(());
        }
        if other.as_ptr() == slf.as_ptr() {
            crate::borrow_mut_waiting(slf).with_mut_slice(|s| { for x in s.iter_mut() { *x /= *x; } });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<Vector32>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let n = g.len_internal();
            if n != v.len_internal() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            g.with_mut_slice(|s1| {
                v.with_slice(|s2| { for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a /= b; } });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let n = g.len_internal();
            if n != v.len_internal() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            g.with_mut_slice(|s1| {
                v.with_slice(|s2| { for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a /= b as f32; } });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let n = g.len_internal();
            if n != v.len_internal() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            g.with_mut_slice(|s1| {
                v.with_slice(|s2| { for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a /= b as f32; } });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::VectorInt32>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let n = g.len_internal();
            if n != v.len_internal() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            g.with_mut_slice(|s1| {
                v.with_slice(|s2| { for (a, &b) in s1.iter_mut().zip(s2.iter()) { *a /= b as f32; } });
            });
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<f64>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let n = g.len_internal();
            if n != seq.len() { return Err(pyo3::exceptions::PyValueError::new_err("lengths must match")); }
            g.with_mut_slice(|s1| { for (a, b) in s1.iter_mut().zip(seq.iter()) { *a /= *b as f32; } });
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector32, Vector, VectorInt, VectorInt32, or sequence"))
    }

    // -----------------------------------------------------------------------
    // Arithmetic Operators & Promotion
    // -----------------------------------------------------------------------

    pub fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(_a) = other.extract::<PyRef<crate::array::core::Array>>() {
                return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
            }
            if let Ok(scalar) = other.extract::<f32>() {
                return Ok(self.map_internal(move |x| x + scalar).into_py(py));
            }
            if let Ok(scalar) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| x + scalar).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a + b)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| x + y)?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::core::VectorInt>>() {
                let vi_f32 = vi.to_f32();
                return Ok(self.zip_map_internal(&vi_f32, |x, y| x + y)?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::core::VectorInt32>>() {
                let vi_f32 = vi.to_f32();
                return Ok(self.zip_map_internal(&vi_f32, |x, y| x + y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__add__(other)
    }

    pub fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(_a) = other.extract::<PyRef<crate::array::core::Array>>() {
                return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
            }
            if let Ok(scalar) = other.extract::<f32>() {
                return Ok(self.map_internal(move |x| x - scalar).into_py(py));
            }
            if let Ok(scalar) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| x - scalar).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a - b)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| x - y)?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::core::VectorInt>>() {
                let vi_f32 = vi.to_f32();
                return Ok(self.zip_map_internal(&vi_f32, |x, y| x - y)?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::core::VectorInt32>>() {
                let vi_f32 = vi.to_f32();
                return Ok(self.zip_map_internal(&vi_f32, |x, y| x - y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __rsub__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(scalar) = other.extract::<f32>() {
                return Ok(self.map_internal(move |x| scalar - x).into_py(py));
            }
            if let Ok(scalar) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| scalar - x).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                return Ok(v.zip_map_internal(self, |a, b| a - b)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(v.zip_map_internal(&a, |x, y| x - y)?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::core::VectorInt>>() {
                let vi_f32 = vi.to_f32();
                return Ok(vi_f32.zip_map_internal(self, |x, y| x - y)?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::core::VectorInt32>>() {
                let vi_f32 = vi.to_f32();
                return Ok(vi_f32.zip_map_internal(self, |x, y| x - y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(_a) = other.extract::<PyRef<crate::array::core::Array>>() {
                return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
            }
            if let Ok(scalar) = other.extract::<f32>() {
                return Ok(self.map_internal(move |x| x * scalar).into_py(py));
            }
            if let Ok(scalar) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| x * scalar).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a * b)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| x * y)?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::core::VectorInt>>() {
                let vi_f32 = vi.to_f32();
                return Ok(self.zip_map_internal(&vi_f32, |x, y| x * y)?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::core::VectorInt32>>() {
                let vi_f32 = vi.to_f32();
                return Ok(self.zip_map_internal(&vi_f32, |x, y| x * y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__mul__(other)
    }

    pub fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(_a) = other.extract::<PyRef<crate::array::core::Array>>() {
                return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
            }
            if let Ok(scalar) = other.extract::<f32>() {
                return Ok(self.map_internal(move |x| x / scalar).into_py(py));
            }
            if let Ok(scalar) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| x / scalar).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a / b)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| x / y)?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::core::VectorInt>>() {
                let vi_f32 = vi.to_f32();
                return Ok(self.zip_map_internal(&vi_f32, |x, y| x / y)?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::core::VectorInt32>>() {
                let vi_f32 = vi.to_f32();
                return Ok(self.zip_map_internal(&vi_f32, |x, y| x / y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __rtruediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(scalar) = other.extract::<f32>() {
                return Ok(self.map_internal(move |x| scalar / x).into_py(py));
            }
            if let Ok(scalar) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| scalar / x).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                return Ok(v.zip_map_internal(self, |a, b| a / b)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(v.zip_map_internal(&a, |x, y| x / y)?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::core::VectorInt>>() {
                let vi_f32 = vi.to_f32();
                return Ok(vi_f32.zip_map_internal(self, |x, y| x / y)?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::core::VectorInt32>>() {
                let vi_f32 = vi.to_f32();
                return Ok(vi_f32.zip_map_internal(self, |x, y| x / y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __rfloordiv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(scalar) = other.extract::<f32>() {
                return Ok(self.map_internal(move |x| (scalar / x).floor()).into_py(py));
            }
            if let Ok(scalar) = other.extract::<f64>() {
                let a = self.to_f64();
                return Ok(a.map_internal(move |x| (scalar / x).floor()).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                return Ok(v.zip_map_internal(self, |a, b| (a / b).floor())?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(v.zip_map_internal(&a, |x, y| (x / y).floor())?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::core::VectorInt>>() {
                let vi_f32 = vi.to_f32();
                return Ok(vi_f32.zip_map_internal(self, |x, y| (x / y).floor())?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::core::VectorInt32>>() {
                let vi_f32 = vi.to_f32();
                return Ok(vi_f32.zip_map_internal(self, |x, y| (x / y).floor())?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __rmod__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(scalar) = other.extract::<f32>() {
                return Ok(self.map_internal(move |x| pymod_f32(scalar, x)).into_py(py));
            }
            if let Ok(scalar) = other.extract::<f64>() {
                let a = self.to_f64();
                return Ok(a.map_internal(move |x| pymod_f64(scalar, x)).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                return Ok(v.zip_map_internal(self, |a, b| pymod_f32(a, b))?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(v.zip_map_internal(&a, |x, y| pymod_f64(x, y))?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::core::VectorInt>>() {
                let vi_f32 = vi.to_f32();
                return Ok(vi_f32.zip_map_internal(self, |x, y| pymod_f32(x, y))?.into_py(py));
            }
            if let Ok(vi) = other.extract::<PyRef<crate::vector::core::VectorInt32>>() {
                let vi_f32 = vi.to_f32();
                return Ok(vi_f32.zip_map_internal(self, |x, y| pymod_f32(x, y))?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __neg__(&self) -> Vector32 {
        self.map_internal(|x| -x)
    }

    pub fn __pos__(&self) -> Vector32 {
        self.clone()
    }

    pub fn __abs__(&self) -> Vector32 {
        self.map_internal(|x| x.abs())
    }

    pub fn __pow__(&self, exp: &Bound<'_, PyAny>, _modulo: Option<&Bound<'_, PyAny>>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = exp.extract::<f32>() {
                return Ok(self.map_internal(move |x| x.powf(s)).into_py(py));
            }
            if let Ok(v32) = exp.extract::<PyRef<Vector32>>() {
                return Ok(self.zip_map_internal(&v32, |x, y| x.powf(y))?.into_py(py));
            }
            if let Ok(v) = exp.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| x.powf(y))?.into_py(py));
            }
            if let Ok(vi) = exp.extract::<PyRef<crate::vector::core::VectorInt>>() {
                let vi_f32 = vi.to_f32();
                return Ok(self.zip_map_internal(&vi_f32, |x, y| x.powf(y))?.into_py(py));
            }
            if let Ok(vi32) = exp.extract::<PyRef<crate::vector::core::VectorInt32>>() {
                let vi_f32 = vi32.to_f32();
                return Ok(self.zip_map_internal(&vi_f32, |x, y| x.powf(y))?.into_py(py));
            }
            if let Ok(seq) = exp.extract::<Vec<f64>>() {
                let b = Vector32::new(seq.iter().map(|&y| y as f32).collect());
                return Ok(self.zip_map_internal(&b, |x, y| x.powf(y))?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __rpow__(&self, base: &Bound<'_, PyAny>, _modulo: Option<&Bound<'_, PyAny>>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = base.extract::<f32>() {
                return Ok(self.map_internal(move |x| s.powf(x)).into_py(py));
            }
            if let Ok(seq) = base.extract::<Vec<f64>>() {
                let b = Vector32::new(seq.iter().map(|&y| y as f32).collect());
                return Ok(b.zip_map_internal(self, |s, x| s.powf(x))?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __floordiv__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Ok(s) = rhs.extract::<f32>() {
            if s == 0.0 { return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero")); }
            return Ok(self.map_internal(move |x| (x / s).floor()).into_py(py));
        }
        if let Ok(v) = rhs.extract::<PyRef<Vector32>>() {
            return Ok(self.zip_map_internal(&v, |a, b| (a / b).floor())?.into_py(py));
        }
        if let Ok(v) = rhs.extract::<PyRef<crate::vector::core::Vector>>() {
            let a = self.to_f64();
            return Ok(a.zip_map_internal(&v, |x, y| (x / y).floor())?.into_py(py));
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let vi_f32 = vi.to_f32();
            return Ok(self.zip_map_internal(&vi_f32, |a, b| (a / b).floor())?.into_py(py));
        }
        if let Ok(vi32) = rhs.extract::<PyRef<crate::vector::core::VectorInt32>>() {
            let vi_f32 = vi32.to_f32();
            return Ok(self.zip_map_internal(&vi_f32, |a, b| (a / b).floor())?.into_py(py));
        }
        return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
    }

    pub fn __mod__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let py = rhs.py();
        if let Ok(s) = rhs.extract::<f32>() {
            if s == 0.0 { return Err(pyo3::exceptions::PyZeroDivisionError::new_err("modulo by zero")); }
            return Ok(self.map_internal(move |x| pymod_f32(x, s)).into_py(py));
        }
        if let Ok(v) = rhs.extract::<PyRef<Vector32>>() {
            return Ok(self.zip_map_internal(&v, |a, b| pymod_f32(a, b))?.into_py(py));
        }
        if let Ok(v) = rhs.extract::<PyRef<crate::vector::core::Vector>>() {
            let a = self.to_f64();
            return Ok(a.zip_map_internal(&v, |x, y| pymod_f64(x, y))?.into_py(py));
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let vi_f32 = vi.to_f32();
            return Ok(self.zip_map_internal(&vi_f32, |a, b| pymod_f32(a, b))?.into_py(py));
        }
        if let Ok(vi32) = rhs.extract::<PyRef<crate::vector::core::VectorInt32>>() {
            let vi_f32 = vi32.to_f32();
            return Ok(self.zip_map_internal(&vi_f32, |a, b| pymod_f32(a, b))?.into_py(py));
        }
        return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
    }

    // Named arithmetic methods
    pub fn add(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__add__(other) }
    pub fn sub(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__sub__(other) }
    pub fn mul(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__mul__(other) }
    pub fn div(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__truediv__(other) }

    pub fn add_scalar(&self, s: f32) -> Vector32 { self.map_internal(move |x| x + s) }
    pub fn sub_scalar(&self, s: f32) -> Vector32 { self.map_internal(move |x| x - s) }
    pub fn mul_scalar(&self, s: f32) -> Vector32 { self.map_internal(move |x| x * s) }
    pub fn div_scalar(&self, s: f32) -> PyResult<Vector32> {
        if s == 0.0 { return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero")); }
        Ok(self.map_internal(move |x| x / s))
    }

    pub fn add_vec(&self, other: &Vector32) -> PyResult<Vector32> { self.zip_map_internal(other, |a, b| a + b) }
    pub fn sub_vec(&self, other: &Vector32) -> PyResult<Vector32> { self.zip_map_internal(other, |a, b| a - b) }
    pub fn mul_vec(&self, other: &Vector32) -> PyResult<Vector32> { self.zip_map_internal(other, |a, b| a * b) }
    pub fn div_vec(&self, other: &Vector32) -> PyResult<Vector32> { self.zip_map_internal(other, |a, b| a / b) }

    pub fn pow(&self, exp: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__pow__(exp, None) }
    pub fn pow_scalar(&self, exp: f32) -> Vector32 { self.map_internal(move |x| x.powf(exp)) }

    /// Floor division (alias of `__floordiv__`).
    pub fn floordiv(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__floordiv__(other) }

    /// Modulo (alias of `__mod__`).
    pub fn modulo(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__mod__(other) }
}

#[pymethods]
impl Vector32 {
    #[pyo3(name = "copy")]
    pub fn copy_py(&self) -> Self {
        self.clone()
    }

    #[pyo3(name = "clone")]
    pub fn clone_py(&self) -> Self {
        self.clone()
    }
}

#[pymethods]
impl VectorInt {
    // ── In-Place Arithmetic ─────────────────────────────────────────────────

    pub fn add_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        if other.as_ptr() == slf.as_ptr() {
            Self::__iadd__(slf, other)?;
            return Ok(slf.clone());
        }
        let mut slf_mut = crate::borrow_mut_waiting(slf);
        if let Ok(s) = other.extract::<i64>() {
            slf_mut.with_mut_slice(|slice| { for x in slice.iter_mut() { *x += s; } });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
            let v_len = v.len_internal();
            let slf_len = slf_mut.len_internal();
            if v_len != slf_len {
                drop(slf_mut);
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                slf_mut.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) { *a += *b; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            let b = v.to_i64();
            let b_len = b.len_internal();
            let slf_len = slf_mut.len_internal();
            if b_len != slf_len {
                drop(slf_mut);
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                slf_mut.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) { *a += *c; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        drop(slf_mut);
        Err(pyo3::exceptions::PyTypeError::new_err("Expected int or VectorInt"))
    }

    pub fn sub_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        if other.as_ptr() == slf.as_ptr() {
            Self::__isub__(slf, other)?;
            return Ok(slf.clone());
        }
        let mut slf_mut = crate::borrow_mut_waiting(slf);
        if let Ok(s) = other.extract::<i64>() {
            slf_mut.with_mut_slice(|slice| { for x in slice.iter_mut() { *x -= s; } });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
            let v_len = v.len_internal();
            let slf_len = slf_mut.len_internal();
            if v_len != slf_len {
                drop(slf_mut);
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                slf_mut.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) { *a -= *b; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            let b = v.to_i64();
            let b_len = b.len_internal();
            let slf_len = slf_mut.len_internal();
            if b_len != slf_len {
                drop(slf_mut);
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                slf_mut.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) { *a -= *c; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        drop(slf_mut);
        Err(pyo3::exceptions::PyTypeError::new_err("Expected int or VectorInt"))
    }

    pub fn mul_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        if other.as_ptr() == slf.as_ptr() {
            Self::__imul__(slf, other)?;
            return Ok(slf.clone());
        }
        let mut slf_mut = crate::borrow_mut_waiting(slf);
        if let Ok(s) = other.extract::<i64>() {
            slf_mut.with_mut_slice(|slice| { for x in slice.iter_mut() { *x *= s; } });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
            let v_len = v.len_internal();
            let slf_len = slf_mut.len_internal();
            if v_len != slf_len {
                drop(slf_mut);
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                slf_mut.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) { *a *= *b; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            let b = v.to_i64();
            let b_len = b.len_internal();
            let slf_len = slf_mut.len_internal();
            if b_len != slf_len {
                drop(slf_mut);
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                slf_mut.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) { *a *= *c; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        drop(slf_mut);
        Err(pyo3::exceptions::PyTypeError::new_err("Expected int or VectorInt"))
    }

    pub fn div_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        if other.as_ptr() == slf.as_ptr() {
            Self::__itruediv__(slf, other)?;
            return Ok(slf.clone());
        }
        let mut slf_mut = crate::borrow_mut_waiting(slf);
        if let Ok(s) = other.extract::<i64>() {
            if s == 0 {
                drop(slf_mut);
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err("Division by zero"));
            }
            slf_mut.with_mut_slice(|slice| { for x in slice.iter_mut() { *x = floordiv_i64(*x, s); } });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
            let v_len = v.len_internal();
            let slf_len = slf_mut.len_internal();
            if v_len != slf_len {
                drop(slf_mut);
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                slf_mut.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) {
                        if *b == 0 { *a = 0; } else { *a = floordiv_i64(*a, *b); }
                    }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            let b = v.to_i64();
            let b_len = b.len_internal();
            let slf_len = slf_mut.len_internal();
            if b_len != slf_len {
                drop(slf_mut);
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                slf_mut.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) {
                        if *c == 0 { *a = 0; } else { *a = floordiv_i64(*a, *c); }
                    }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        drop(slf_mut);
        Err(pyo3::exceptions::PyTypeError::new_err("Expected int or VectorInt"))
    }

    // ── Binary Operators ────────────────────────────────────────────────────

    pub fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(_a) = other.extract::<PyRef<crate::array::core::Array>>() {
                return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
            }
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.map_internal(move |x| x + s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a + b)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                let b = v.to_i64();
                return Ok(self.zip_map_internal(&b, |x, y| x + y)?.into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| x + s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| x + y)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                let a = self.to_f32();
                return Ok(a.zip_map_internal(&v, |x, y| x + y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__add__(other)
    }

    pub fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(_a) = other.extract::<PyRef<crate::array::core::Array>>() {
                return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
            }
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.map_internal(move |x| x - s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a - b)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                let b = v.to_i64();
                return Ok(self.zip_map_internal(&b, |x, y| x - y)?.into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| x - s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| x - y)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                let a = self.to_f32();
                return Ok(a.zip_map_internal(&v, |x, y| x - y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __rsub__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.map_internal(move |x| s - x).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(v.zip_map_internal(self, |a, b| a - b)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                let b = v.to_i64();
                return Ok(b.zip_map_internal(self, |x, y| x - y)?.into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                let a = self.to_f64();
                return Ok(a.map_internal(move |x| s - x).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(v.zip_map_internal(&a, |x, y| x - y)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                let a = self.to_f32();
                return Ok(v.zip_map_internal(&a, |x, y| x - y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(_a) = other.extract::<PyRef<crate::array::core::Array>>() {
                return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
            }
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.map_internal(move |x| x * s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a * b)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                let b = v.to_i64();
                return Ok(self.zip_map_internal(&b, |x, y| x * y)?.into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| x * s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| x * y)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                let a = self.to_f32();
                return Ok(a.zip_map_internal(&v, |x, y| x * y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__mul__(other)
    }

    /// True division (`/`) always returns float Vector.
    pub fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(_a) = other.extract::<PyRef<crate::array::core::Array>>() {
                return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
            }
            let a = self.to_f64();
            if let Ok(s) = other.extract::<f64>() {
                if s == 0.0 {
                    return Err(pyo3::exceptions::PyZeroDivisionError::new_err("Division by zero"));
                }
                return Ok(a.map_internal(move |x| x / s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                return Ok(a.zip_map_internal(&v, |x, y| x / y)?.into_py(py));
            }
            if let Ok(s) = other.extract::<i64>() {
                if s == 0 {
                    return Err(pyo3::exceptions::PyZeroDivisionError::new_err("Division by zero"));
                }
                let sf = s as f64;
                return Ok(a.map_internal(move |x| x / sf).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                let b = v.to_f64();
                return Ok(a.zip_map_internal(&b, |x, y| x / y)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                let b = v.to_f64();
                return Ok(a.zip_map_internal(&b, |x, y| x / y)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                let b = v.to_f64();
                return Ok(a.zip_map_internal(&b, |x, y| x / y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __rtruediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            let a = self.to_f64();
            if let Ok(s) = other.extract::<f64>() {
                return Ok(a.map_internal(move |x| s / x).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                return Ok(v.zip_map_internal(&a, |x, y| x / y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    /// Floor division (`//`) returns VectorInt for int args, Vector for float args.
    pub fn __floordiv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i64>() {
                if s == 0 {
                    return Err(pyo3::exceptions::PyZeroDivisionError::new_err("Division by zero"));
                }
                return Ok(self.map_internal(move |x| floordiv_i64(x, s)).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(self.zip_map_internal(&v, |a, b| {
                    if b == 0 { 0 } else { floordiv_i64(a, b) }
                })?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                let b = v.to_i64();
                return Ok(self.zip_map_internal(&b, |x, y| {
                    if y == 0 { 0 } else { floordiv_i64(x, y) }
                })?.into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                let a = self.to_f64();
                return Ok(a.map_internal(move |x| (x / s).floor()).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| (x / y).floor())?.into_py(py));
            }
            if let Ok(v32) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
                let a = self.to_f64();
                let b = v32.to_f64();
                return Ok(a.zip_map_internal(&b, |x, y| (x / y).floor())?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __rfloordiv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.map_internal(move |x| if x == 0 { 0 } else { floordiv_i64(s, x) }).into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                let a = self.to_f64();
                return Ok(a.map_internal(move |x| (s / x).floor()).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(v.zip_map_internal(&a, |x, y| (x / y).floor())?.into_py(py));
            }
            if let Ok(v32) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
                let a = self.to_f64();
                let b = v32.to_f64();
                return Ok(b.zip_map_internal(&a, |x, y| (x / y).floor())?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __mod__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i64>() {
                if s == 0 {
                    return Err(pyo3::exceptions::PyZeroDivisionError::new_err("Modulo by zero"));
                }
                return Ok(self.map_internal(move |x| pymod_i64(x, s)).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(self.zip_map_internal(&v, |a, b| {
                    if b == 0 { 0 } else { pymod_i64(a, b) }
                })?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                let b = v.to_i64();
                return Ok(self.zip_map_internal(&b, |x, y| {
                    if y == 0 { 0 } else { pymod_i64(x, y) }
                })?.into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                let a = self.to_f64();
                return Ok(a.map_internal(move |x| pymod_f64(x, s)).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| pymod_f64(x, y))?.into_py(py));
            }
            if let Ok(v32) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
                let a = self.to_f64();
                let b = v32.to_f64();
                return Ok(a.zip_map_internal(&b, |x, y| pymod_f64(x, y))?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __rmod__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.map_internal(move |x| if x == 0 { 0 } else { pymod_i64(s, x) }).into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                let a = self.to_f64();
                return Ok(a.map_internal(move |x| pymod_f64(s, x)).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(v.zip_map_internal(&a, |x, y| pymod_f64(x, y))?.into_py(py));
            }
            if let Ok(v32) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
                let a = self.to_f64();
                let b = v32.to_f64();
                return Ok(b.zip_map_internal(&a, |x, y| pymod_f64(x, y))?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    /// Power (`**`) — exponent must be non-negative for integer output.
    pub fn __pow__(&self, other: &Bound<'_, PyAny>, _modulus: Option<&Bound<'_, PyAny>>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(exp) = other.extract::<u32>() {
                return Ok(self.map_internal(move |x| x.pow(exp)).into_py(py));
            }
            if let Ok(exp) = other.extract::<i64>() {
                if exp < 0 {
                    return Ok(self.to_f64().map_internal(move |x| x.powf(exp as f64)).into_py(py));
                }
                return Ok(self.map_internal(move |x| x.wrap_pow(exp as u64)).into_py(py));
            }
            if let Ok(exp) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| x.powf(exp)).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                if v.with_slice(|s| s.iter().any(|&e| e < 0)) {
                    return Ok(self.to_f64().zip_map_internal(&v.to_f64(), |x, y| x.powf(y))?.into_py(py));
                }
                return Ok(self.zip_map_internal(&v, |x, y| x.wrap_pow(y as u64))?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                let e = v.to_i64();
                if e.with_slice(|s| s.iter().any(|&x| x < 0)) {
                    return Ok(self.to_f64().zip_map_internal(&e.to_f64(), |x, y| x.powf(y))?.into_py(py));
                }
                return Ok(self.zip_map_internal(&e, |x, y| x.wrap_pow(y as u64))?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let b = v.to_f64();
                return Ok(self.to_f64().zip_map_internal(&b, |x, y| x.powf(y))?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                let b = v.to_f64();
                return Ok(self.to_f64().zip_map_internal(&b, |x, y| x.powf(y))?.into_py(py));
            }
            if let Ok(seq) = other.extract::<Vec<i64>>() {
                let e = VectorInt::new(seq);
                if e.with_slice(|s| s.iter().any(|&x| x < 0)) {
                    return Ok(self.to_f64().zip_map_internal(&e.to_f64(), |x, y| x.powf(y))?.into_py(py));
                }
                return Ok(self.zip_map_internal(&e, |x, y| x.wrap_pow(y as u64))?.into_py(py));
            }
            if let Ok(seq) = other.extract::<Vec<f64>>() {
                let b = Vector::new(seq);
                return Ok(self.to_f64().zip_map_internal(&b, |x, y| x.powf(y))?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __rpow__(&self, base: &Bound<'_, PyAny>, _modulo: Option<&Bound<'_, PyAny>>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = base.extract::<i64>() {
                if self.with_slice(|sl| sl.iter().any(|&e| e < 0)) {
                    return Ok(self.to_f64().map_internal(move |x| (s as f64).powf(x)).into_py(py));
                }
                return Ok(self.map_internal(move |x| s.wrap_pow(x as u64)).into_py(py));
            }
            if let Ok(s) = base.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| s.powf(x)).into_py(py));
            }
            if let Ok(seq) = base.extract::<Vec<i64>>() {
                let b = VectorInt::new(seq);
                if self.with_slice(|sl| sl.iter().any(|&e| e < 0)) {
                    let bf = b.to_f64();
                    return Ok(bf.zip_map_internal(&self.to_f64(), |s, x| s.powf(x))?.into_py(py));
                }
                return Ok(b.zip_map_internal(self, |s, x| s.wrap_pow(x as u64))?.into_py(py));
            }
            if let Ok(seq) = base.extract::<Vec<f64>>() {
                let b = Vector::new(seq);
                return Ok(b.zip_map_internal(&self.to_f64(), |s, x| s.powf(x))?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __neg__(&self) -> VectorInt { self.map_internal(|x| -x) }

    pub fn __pos__(&self) -> VectorInt { self.clone() }

    pub fn __abs__(&self) -> VectorInt { self.map_internal(|x| x.abs()) }

    // ── Bitwise Operators ───────────────────────────────────────────────────

    pub fn __and__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.map_internal(move |x| x & s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a & b)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                let b = v.to_i64();
                return Ok(self.zip_map_internal(&b, |x, y| x & y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __or__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.map_internal(move |x| x | s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a | b)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                let b = v.to_i64();
                return Ok(self.zip_map_internal(&b, |x, y| x | y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __xor__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.map_internal(move |x| x ^ s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a ^ b)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                let b = v.to_i64();
                return Ok(self.zip_map_internal(&b, |x, y| x ^ y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __lshift__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<u32>() {
                return Ok(self.map_internal(move |x| x << s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a << b as u32)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                let b = v.to_i64();
                return Ok(self.zip_map_internal(&b, |x, y| x << y as u32)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __rshift__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<u32>() {
                return Ok(self.map_internal(move |x| x >> s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a >> b as u32)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                let b = v.to_i64();
                return Ok(self.zip_map_internal(&b, |x, y| x >> y as u32)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __invert__(&self) -> VectorInt { self.map_internal(|x| !x) }

    // ── Named Aliases ───────────────────────────────────────────────────────

    pub fn add(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__add__(other) }
    pub fn sub(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__sub__(other) }
    pub fn mul(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__mul__(other) }
    pub fn div(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__truediv__(other) }
    pub fn floordiv(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__floordiv__(other) }
    pub fn modulo(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__mod__(other) }

    // ── In-Place Dunders ─────────────────────────────────────────────────────

    pub fn __iadd__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<i64>() {
            crate::borrow_mut_waiting(slf).with_mut_slice(|slice| { for x in slice.iter_mut() { *x += s; } });
            return Ok(());
        }
        if let Ok(s) = other.extract::<f64>() {
            let c = s as i64;
            crate::borrow_mut_waiting(slf).with_mut_slice(|slice| { for x in slice.iter_mut() { *x += c; } });
            return Ok(());
        }
        if other.as_ptr() == slf.as_ptr() {
            crate::borrow_mut_waiting(slf).with_mut_slice(|s| { for x in s.iter_mut() { *x += *x; } });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let v_len = v.len_internal();
            let slf_len = g.len_internal();
            if v_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) { *a += *b; }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            let b = v.to_i64();
            let b_len = b.len_internal();
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if b_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) { *a += *c; }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector>>() {
            let b = v.to_f64();
            let b_len = b.len_internal();
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if b_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) { *a += *c as i64; }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
            let b = v.to_f32();
            let b_len = b.len_internal();
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if b_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) { *a += *c as i64; }
                });
            });
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<i64>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if seq.len() != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, seq.len())));
            }
            g.with_mut_slice(|s_slice| {
                for (a, b) in s_slice.iter_mut().zip(seq.iter()) { *a += *b; }
            });
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<f64>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if seq.len() != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, seq.len())));
            }
            g.with_mut_slice(|s_slice| {
                for (a, b) in s_slice.iter_mut().zip(seq.iter()) { *a += *b as i64; }
            });
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected int, VectorInt, VectorInt32, Vector, Vector32, or sequence"))
    }

    pub fn __isub__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<i64>() {
            crate::borrow_mut_waiting(slf).with_mut_slice(|slice| { for x in slice.iter_mut() { *x -= s; } });
            return Ok(());
        }
        if let Ok(s) = other.extract::<f64>() {
            let c = s as i64;
            crate::borrow_mut_waiting(slf).with_mut_slice(|slice| { for x in slice.iter_mut() { *x -= c; } });
            return Ok(());
        }
        if other.as_ptr() == slf.as_ptr() {
            crate::borrow_mut_waiting(slf).with_mut_slice(|s| { for x in s.iter_mut() { *x -= *x; } });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let v_len = v.len_internal();
            let slf_len = g.len_internal();
            if v_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) { *a -= *b; }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            let b = v.to_i64();
            let b_len = b.len_internal();
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if b_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) { *a -= *c; }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector>>() {
            let b = v.to_f64();
            let b_len = b.len_internal();
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if b_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) { *a -= *c as i64; }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
            let b = v.to_f32();
            let b_len = b.len_internal();
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if b_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) { *a -= *c as i64; }
                });
            });
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<i64>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if seq.len() != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, seq.len())));
            }
            g.with_mut_slice(|s_slice| {
                for (a, b) in s_slice.iter_mut().zip(seq.iter()) { *a -= *b; }
            });
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<f64>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if seq.len() != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, seq.len())));
            }
            g.with_mut_slice(|s_slice| {
                for (a, b) in s_slice.iter_mut().zip(seq.iter()) { *a -= *b as i64; }
            });
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected int, VectorInt, VectorInt32, Vector, Vector32, or sequence"))
    }

    pub fn __imul__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<i64>() {
            crate::borrow_mut_waiting(slf).with_mut_slice(|slice| { for x in slice.iter_mut() { *x *= s; } });
            return Ok(());
        }
        if let Ok(s) = other.extract::<f64>() {
            let c = s as i64;
            crate::borrow_mut_waiting(slf).with_mut_slice(|slice| { for x in slice.iter_mut() { *x *= c; } });
            return Ok(());
        }
        if other.as_ptr() == slf.as_ptr() {
            crate::borrow_mut_waiting(slf).with_mut_slice(|s| { for x in s.iter_mut() { *x *= *x; } });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let v_len = v.len_internal();
            let slf_len = g.len_internal();
            if v_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) { *a *= *b; }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            let b = v.to_i64();
            let b_len = b.len_internal();
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if b_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) { *a *= *c; }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector>>() {
            let b = v.to_f64();
            let b_len = b.len_internal();
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if b_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) { *a *= *c as i64; }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
            let b = v.to_f32();
            let b_len = b.len_internal();
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if b_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) { *a *= *c as i64; }
                });
            });
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<i64>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if seq.len() != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, seq.len())));
            }
            g.with_mut_slice(|s_slice| {
                for (a, b) in s_slice.iter_mut().zip(seq.iter()) { *a *= *b; }
            });
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<f64>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if seq.len() != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, seq.len())));
            }
            g.with_mut_slice(|s_slice| {
                for (a, b) in s_slice.iter_mut().zip(seq.iter()) { *a *= *b as i64; }
            });
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected int, VectorInt, VectorInt32, Vector, Vector32, or sequence"))
    }

    pub fn __itruediv__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<i64>() {
            if s == 0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err("Division by zero"));
            }
            crate::borrow_mut_waiting(slf).with_mut_slice(|slice| { for x in slice.iter_mut() { *x = floordiv_i64(*x, s); } });
            return Ok(());
        }
        if let Ok(s) = other.extract::<f64>() {
            if s.fract() != 0.0 {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "cannot divide an integer vector in place by a fraction; use `v / x`",
                ));
            }
            let d = s as i64;
            if d == 0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err("Division by zero"));
            }
            crate::borrow_mut_waiting(slf).with_mut_slice(|slice| { for x in slice.iter_mut() { *x = floordiv_i64(*x, d); } });
            return Ok(());
        }
        if other.as_ptr() == slf.as_ptr() {
            crate::borrow_mut_waiting(slf).with_mut_slice(|s| { for x in s.iter_mut() { if *x != 0 { *x = 1; } } });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let v_len = v.len_internal();
            let slf_len = g.len_internal();
            if v_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) {
                        if *b == 0 { *a = 0; } else { *a = floordiv_i64(*a, *b); }
                    }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            let b = v.to_i64();
            let b_len = b.len_internal();
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if b_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) {
                        if *c == 0 { *a = 0; } else { *a = floordiv_i64(*a, *c); }
                    }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector>>() {
            let b = v.to_f64();
            let b_len = b.len_internal();
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if b_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) {
                        let d = *c as i64;
                        if d == 0 { *a = 0; } else { *a = floordiv_i64(*a, d); }
                    }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
            let b = v.to_f32();
            let b_len = b.len_internal();
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if b_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) {
                        let d = *c as i64;
                        if d == 0 { *a = 0; } else { *a = floordiv_i64(*a, d); }
                    }
                });
            });
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<i64>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if seq.len() != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, seq.len())));
            }
            g.with_mut_slice(|s_slice| {
                for (a, b) in s_slice.iter_mut().zip(seq.iter()) {
                    if *b == 0 { *a = 0; } else { *a = floordiv_i64(*a, *b); }
                }
            });
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<f64>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if seq.len() != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, seq.len())));
            }
            g.with_mut_slice(|s_slice| {
                for (a, b) in s_slice.iter_mut().zip(seq.iter()) {
                    let d = *b as i64;
                    if d == 0 { *a = 0; } else { *a = floordiv_i64(*a, d); }
                }
            });
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected int, VectorInt, VectorInt32, Vector, Vector32, or sequence"))
    }

    // ── Scalar / Vector Arithmetic ───────────────────────────────────────────

    pub fn add_scalar(&self, s: i64) -> VectorInt { self.map_internal(move |x| x + s) }
    pub fn sub_scalar(&self, s: i64) -> VectorInt { self.map_internal(move |x| x - s) }
    pub fn mul_scalar(&self, s: i64) -> VectorInt { self.map_internal(move |x| x * s) }

    /// True division by a scalar — promotes to float64 `Vector`.
    pub fn div_scalar(&self, s: f64) -> PyResult<Vector> { self.to_f64().div_scalar(s) }

    pub fn add_vec(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorInt> {
        if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
            return self.zip_map_internal(&v, |a, b| a + b);
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            let b = v.to_i64();
            return self.zip_map_internal(&b, |x, y| x + y);
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected VectorInt or VectorInt32"))
    }
    pub fn sub_vec(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorInt> {
        if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
            return self.zip_map_internal(&v, |a, b| a - b);
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            let b = v.to_i64();
            return self.zip_map_internal(&b, |x, y| x - y);
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected VectorInt or VectorInt32"))
    }
    pub fn mul_vec(&self, other: &Bound<'_, PyAny>) -> PyResult<VectorInt> {
        if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
            return self.zip_map_internal(&v, |a, b| a * b);
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            let b = v.to_i64();
            return self.zip_map_internal(&b, |x, y| x * y);
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected VectorInt or VectorInt32"))
    }

    /// True division by a vector — promotes to float64 `Vector`.
    pub fn div_vec(&self, other: &Bound<'_, PyAny>) -> PyResult<Vector> {
        if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
            return self.to_f64().div_vec(&v.to_f64());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            return self.to_f64().div_vec(&v.to_f64());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected VectorInt or VectorInt32"))
    }

    pub fn pow(&self, exp: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__pow__(exp, None) }

    /// Element-wise integer power `x ** exp` (non-negative exponent).
    pub fn pow_scalar(&self, exp: u32) -> VectorInt { self.map_internal(move |x| x.pow(exp)) }

    // ── In-Place Scalar Ops ──────────────────────────────────────────────────

    pub fn add_scalar_<'py>(slf: &Bound<'py, Self>, s: i64) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).with_mut_slice(|slice| {
            for x in slice.iter_mut() { *x += s; }
        });
        slf.clone()
    }

    pub fn sub_scalar_<'py>(slf: &Bound<'py, Self>, s: i64) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).with_mut_slice(|slice| {
            for x in slice.iter_mut() { *x -= s; }
        });
        slf.clone()
    }

    pub fn mul_scalar_<'py>(slf: &Bound<'py, Self>, s: i64) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).with_mut_slice(|slice| {
            for x in slice.iter_mut() { *x *= s; }
        });
        slf.clone()
    }

    pub fn div_scalar_<'py>(slf: &Bound<'py, Self>, s: i64) -> PyResult<Bound<'py, Self>> {
        if s == 0 {
            return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero"));
        }
        crate::borrow_mut_waiting(slf).with_mut_slice(|slice| {
            for x in slice.iter_mut() { *x = floordiv_i64(*x, s); }
        });
        Ok(slf.clone())
    }

    pub fn abs_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).with_mut_slice(|s| {
            for x in s.iter_mut() { *x = x.abs(); }
        });
        slf.clone()
    }

    pub fn clamp_<'py>(slf: &Bound<'py, Self>, min: i64, max: i64) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).with_mut_slice(|s| {
            for x in s.iter_mut() { *x = crate::clip_value(*x, min, max); }
        });
        slf.clone()
    }
}
#[pymethods]
impl VectorInt32 {
    // ── In-Place Arithmetic ─────────────────────────────────────────────────

    pub fn add_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        if other.as_ptr() == slf.as_ptr() {
            Self::__iadd__(slf, other)?;
            return Ok(slf.clone());
        }
        let mut slf_mut = crate::borrow_mut_waiting(slf);
        if let Ok(s) = other.extract::<i32>() {
            slf_mut.with_mut_slice(|slice| { for x in slice.iter_mut() { *x += s; } });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            let v_len = v.len_internal();
            let slf_len = slf_mut.len_internal();
            if v_len != slf_len {
                drop(slf_mut);
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                slf_mut.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) { *a += *b; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        drop(slf_mut);
        Err(pyo3::exceptions::PyTypeError::new_err("Expected int or VectorInt32"))
    }

    pub fn sub_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        if other.as_ptr() == slf.as_ptr() {
            Self::__isub__(slf, other)?;
            return Ok(slf.clone());
        }
        let mut slf_mut = crate::borrow_mut_waiting(slf);
        if let Ok(s) = other.extract::<i32>() {
            slf_mut.with_mut_slice(|slice| { for x in slice.iter_mut() { *x -= s; } });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            let v_len = v.len_internal();
            let slf_len = slf_mut.len_internal();
            if v_len != slf_len {
                drop(slf_mut);
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                slf_mut.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) { *a -= *b; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        drop(slf_mut);
        Err(pyo3::exceptions::PyTypeError::new_err("Expected int or VectorInt32"))
    }

    pub fn mul_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        if other.as_ptr() == slf.as_ptr() {
            Self::__imul__(slf, other)?;
            return Ok(slf.clone());
        }
        let mut slf_mut = crate::borrow_mut_waiting(slf);
        if let Ok(s) = other.extract::<i32>() {
            slf_mut.with_mut_slice(|slice| { for x in slice.iter_mut() { *x *= s; } });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            let v_len = v.len_internal();
            let slf_len = slf_mut.len_internal();
            if v_len != slf_len {
                drop(slf_mut);
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                slf_mut.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) { *a *= *b; }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        drop(slf_mut);
        Err(pyo3::exceptions::PyTypeError::new_err("Expected int or VectorInt32"))
    }

    pub fn div_<'py>(slf: &Bound<'py, Self>, other: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Self>> {
        if other.as_ptr() == slf.as_ptr() {
            Self::__itruediv__(slf, other)?;
            return Ok(slf.clone());
        }
        let mut slf_mut = crate::borrow_mut_waiting(slf);
        if let Ok(s) = other.extract::<i32>() {
            if s == 0 {
                drop(slf_mut);
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err("Division by zero"));
            }
            slf_mut.with_mut_slice(|slice| { for x in slice.iter_mut() { *x = floordiv_i32(*x, s); } });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            let v_len = v.len_internal();
            let slf_len = slf_mut.len_internal();
            if v_len != slf_len {
                drop(slf_mut);
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                slf_mut.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) {
                        if *b == 0 { *a = 0; } else { *a = floordiv_i32(*a, *b); }
                    }
                });
            });
            drop(slf_mut);
            return Ok(slf.clone());
        }
        drop(slf_mut);
        Err(pyo3::exceptions::PyTypeError::new_err("Expected int or VectorInt32"))
    }

    // ── Binary Operators ────────────────────────────────────────────────────

    pub fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(_a) = other.extract::<PyRef<crate::array::core::Array>>() {
                return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
            }
            if let Ok(s) = other.extract::<i32>() {
                return Ok(self.map_internal(move |x| x + s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a + b)?.into_py(py));
            }
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.to_i64().map_internal(move |x| x + s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                let a = self.to_i64();
                return Ok(a.zip_map_internal(&v, |x, y| x + y)?.into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| x + s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| x + y)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                let a = self.to_f32();
                return Ok(a.zip_map_internal(&v, |x, y| x + y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__add__(other)
    }

    pub fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(_a) = other.extract::<PyRef<crate::array::core::Array>>() {
                return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
            }
            if let Ok(s) = other.extract::<i32>() {
                return Ok(self.map_internal(move |x| x - s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a - b)?.into_py(py));
            }
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.to_i64().map_internal(move |x| x - s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                let a = self.to_i64();
                return Ok(a.zip_map_internal(&v, |x, y| x - y)?.into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| x - s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| x - y)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                let a = self.to_f32();
                return Ok(a.zip_map_internal(&v, |x, y| x - y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __rsub__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i32>() {
                return Ok(self.map_internal(move |x| s - x).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                return Ok(v.zip_map_internal(self, |a, b| a - b)?.into_py(py));
            }
            if let Ok(s) = other.extract::<i64>() {
                let a = self.to_i64();
                return Ok(a.map_internal(move |x| s - x).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                return Ok(v.zip_map_internal(&self.to_i64(), |x, y| x - y)?.into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                let a = self.to_f64();
                return Ok(a.map_internal(move |x| s - x).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(v.zip_map_internal(&a, |x, y| x - y)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                let a = self.to_f32();
                return Ok(v.zip_map_internal(&a, |x, y| x - y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(_a) = other.extract::<PyRef<crate::array::core::Array>>() {
                return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
            }
            if let Ok(s) = other.extract::<i32>() {
                return Ok(self.map_internal(move |x| x * s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a * b)?.into_py(py));
            }
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.to_i64().map_internal(move |x| x * s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                let a = self.to_i64();
                return Ok(a.zip_map_internal(&v, |x, y| x * y)?.into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| x * s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| x * y)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                let a = self.to_f32();
                return Ok(a.zip_map_internal(&v, |x, y| x * y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.__mul__(other)
    }

    /// True division (`/`) always returns float Vector.
    pub fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(_a) = other.extract::<PyRef<crate::array::core::Array>>() {
                return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
            }
            let a = self.to_f64();
            if let Ok(s) = other.extract::<f64>() {
                if s == 0.0 {
                    return Err(pyo3::exceptions::PyZeroDivisionError::new_err("Division by zero"));
                }
                return Ok(a.map_internal(move |x| x / s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                return Ok(a.zip_map_internal(&v, |x, y| x / y)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                let b = v.to_f64();
                return Ok(a.zip_map_internal(&b, |x, y| x / y)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                let b = v.to_f64();
                return Ok(a.zip_map_internal(&b, |x, y| x / y)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                let b = v.to_f64();
                return Ok(a.zip_map_internal(&b, |x, y| x / y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __rtruediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            let a = self.to_f64();
            if let Ok(s) = other.extract::<f64>() {
                return Ok(a.map_internal(move |x| s / x).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                return Ok(v.zip_map_internal(&a, |x, y| x / y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    /// Floor division (`//`) returns VectorInt32 for int args, Vector for float args.
    pub fn __floordiv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i32>() {
                if s == 0 {
                    return Err(pyo3::exceptions::PyZeroDivisionError::new_err("Division by zero"));
                }
                return Ok(self.map_internal(move |x| floordiv_i32(x, s)).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                return Ok(self.zip_map_internal(&v, |a, b| {
                    if b == 0 { 0 } else { floordiv_i32(a, b) }
                })?.into_py(py));
            }
            if let Ok(s) = other.extract::<i64>() {
                if s == 0 {
                    return Err(pyo3::exceptions::PyZeroDivisionError::new_err("Division by zero"));
                }
                let a = self.to_i64();
                return Ok(a.map_internal(move |x| floordiv_i64(x, s)).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                let a = self.to_i64();
                return Ok(a.zip_map_internal(&v, |x, y| {
                    if y == 0 { 0 } else { floordiv_i64(x, y) }
                })?.into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                let a = self.to_f64();
                return Ok(a.map_internal(move |x| (x / s).floor()).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| (x / y).floor())?.into_py(py));
            }
            if let Ok(v32) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
                let a = self.to_f64();
                let b = v32.to_f64();
                return Ok(a.zip_map_internal(&b, |x, y| (x / y).floor())?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __rfloordiv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i32>() {
                return Ok(self.map_internal(move |x| if x == 0 { 0 } else { floordiv_i32(s, x) }).into_py(py));
            }
            if let Ok(s) = other.extract::<i64>() {
                let a = self.to_i64();
                return Ok(a.map_internal(move |x| if x == 0 { 0 } else { floordiv_i64(s, x) }).into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                let a = self.to_f64();
                return Ok(a.map_internal(move |x| (s / x).floor()).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(v.zip_map_internal(&a, |x, y| (x / y).floor())?.into_py(py));
            }
            if let Ok(v32) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
                let a = self.to_f64();
                let b = v32.to_f64();
                return Ok(b.zip_map_internal(&a, |x, y| (x / y).floor())?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __mod__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i32>() {
                if s == 0 {
                    return Err(pyo3::exceptions::PyZeroDivisionError::new_err("Modulo by zero"));
                }
                return Ok(self.map_internal(move |x| pymod_i32(x, s)).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                return Ok(self.zip_map_internal(&v, |a, b| {
                    if b == 0 { 0 } else { pymod_i32(a, b) }
                })?.into_py(py));
            }
            if let Ok(s) = other.extract::<i64>() {
                if s == 0 {
                    return Err(pyo3::exceptions::PyZeroDivisionError::new_err("Modulo by zero"));
                }
                let a = self.to_i64();
                return Ok(a.map_internal(move |x| pymod_i64(x, s)).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                let a = self.to_i64();
                return Ok(a.zip_map_internal(&v, |x, y| {
                    if y == 0 { 0 } else { pymod_i64(x, y) }
                })?.into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                let a = self.to_f64();
                return Ok(a.map_internal(move |x| pymod_f64(x, s)).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(a.zip_map_internal(&v, |x, y| pymod_f64(x, y))?.into_py(py));
            }
            if let Ok(v32) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
                let a = self.to_f64();
                let b = v32.to_f64();
                return Ok(a.zip_map_internal(&b, |x, y| pymod_f64(x, y))?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __rmod__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i32>() {
                return Ok(self.map_internal(move |x| if x == 0 { 0 } else { pymod_i32(s, x) }).into_py(py));
            }
            if let Ok(s) = other.extract::<i64>() {
                let a = self.to_i64();
                return Ok(a.map_internal(move |x| if x == 0 { 0 } else { pymod_i64(s, x) }).into_py(py));
            }
            if let Ok(s) = other.extract::<f64>() {
                let a = self.to_f64();
                return Ok(a.map_internal(move |x| pymod_f64(s, x)).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let a = self.to_f64();
                return Ok(v.zip_map_internal(&a, |x, y| pymod_f64(x, y))?.into_py(py));
            }
            if let Ok(v32) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
                let a = self.to_f64();
                let b = v32.to_f64();
                return Ok(b.zip_map_internal(&a, |x, y| pymod_f64(x, y))?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    /// Power (`**`) — exponent must be non-negative for integer output.
    pub fn __pow__(&self, other: &Bound<'_, PyAny>, _modulus: Option<&Bound<'_, PyAny>>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(exp) = other.extract::<u32>() {
                return Ok(self.map_internal(move |x| x.pow(exp)).into_py(py));
            }
            if let Ok(exp) = other.extract::<i32>() {
                if exp < 0 {
                    return Ok(self.to_f64().map_internal(move |x| x.powf(exp as f64)).into_py(py));
                }
                return Ok(self.map_internal(move |x| x.wrap_pow(exp as u64)).into_py(py));
            }
            if let Ok(exp) = other.extract::<i64>() {
                if exp < 0 {
                    return Ok(self.to_f64().map_internal(move |x| x.powf(exp as f64)).into_py(py));
                }
                let a = self.to_i64();
                return Ok(a.map_internal(move |x| x.wrap_pow(exp as u64)).into_py(py));
            }
            if let Ok(exp) = other.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| x.powf(exp)).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                if v.with_slice(|s| s.iter().any(|&e| e < 0)) {
                    return Ok(self.to_f64().zip_map_internal(&v.to_f64(), |x, y| x.powf(y))?.into_py(py));
                }
                return Ok(self.zip_map_internal(&v, |x, y| x.wrap_pow(y as u64))?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                let e = v.with_slice(|s| VectorInt32::new(s.iter().map(|&y| y as i32).collect()));
                if e.with_slice(|s| s.iter().any(|&x| x < 0)) {
                    return Ok(self.to_f64().zip_map_internal(&e.to_f64(), |x, y| x.powf(y))?.into_py(py));
                }
                return Ok(self.zip_map_internal(&e, |x, y| x.wrap_pow(y as u64))?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector>>() {
                let b = v.to_f64();
                return Ok(self.to_f64().zip_map_internal(&b, |x, y| x.powf(y))?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<Vector32>>() {
                let b = v.to_f64();
                return Ok(self.to_f64().zip_map_internal(&b, |x, y| x.powf(y))?.into_py(py));
            }
            if let Ok(seq) = other.extract::<Vec<i64>>() {
                let e = VectorInt32::new(seq.iter().map(|&y| y as i32).collect());
                if e.with_slice(|s| s.iter().any(|&x| x < 0)) {
                    return Ok(self.to_f64().zip_map_internal(&e.to_f64(), |x, y| x.powf(y))?.into_py(py));
                }
                return Ok(self.zip_map_internal(&e, |x, y| x.wrap_pow(y as u64))?.into_py(py));
            }
            if let Ok(seq) = other.extract::<Vec<f64>>() {
                let b = Vector::new(seq);
                return Ok(self.to_f64().zip_map_internal(&b, |x, y| x.powf(y))?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __rpow__(&self, base: &Bound<'_, PyAny>, _modulo: Option<&Bound<'_, PyAny>>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = base.extract::<i64>() {
                if self.with_slice(|sl| sl.iter().any(|&e| e < 0)) {
                    return Ok(self.to_f64().map_internal(move |x| (s as f64).powf(x)).into_py(py));
                }
                return Ok(self.map_internal(move |x| (s.wrap_pow(x as u64)) as i32).into_py(py));
            }
            if let Ok(s) = base.extract::<f64>() {
                return Ok(self.to_f64().map_internal(move |x| s.powf(x)).into_py(py));
            }
            if let Ok(seq) = base.extract::<Vec<i64>>() {
                let b = VectorInt32::new(seq.iter().map(|&y| y as i32).collect());
                if self.with_slice(|sl| sl.iter().any(|&e| e < 0)) {
                    let bf = b.to_f64();
                    return Ok(bf.zip_map_internal(&self.to_f64(), |s, x| s.powf(x))?.into_py(py));
                }
                return Ok(b.zip_map_internal(self, |s, x| (s.wrap_pow(x as u64)) as i32)?.into_py(py));
            }
            if let Ok(seq) = base.extract::<Vec<f64>>() {
                let b = Vector::new(seq);
                return Ok(b.zip_map_internal(&self.to_f64(), |s, x| s.powf(x))?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __neg__(&self) -> VectorInt32 { self.map_internal(|x| -x) }

    pub fn __pos__(&self) -> VectorInt32 { self.clone() }

    pub fn __abs__(&self) -> VectorInt32 { self.map_internal(|x| x.abs()) }

    // ── Bitwise Operators ───────────────────────────────────────────────────

    pub fn __and__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i32>() {
                return Ok(self.map_internal(move |x| x & s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a & b)?.into_py(py));
            }
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.to_i64().map_internal(move |x| x & s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                let a = self.to_i64();
                return Ok(a.zip_map_internal(&v, |x, y| x & y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __or__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i32>() {
                return Ok(self.map_internal(move |x| x | s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a | b)?.into_py(py));
            }
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.to_i64().map_internal(move |x| x | s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                let a = self.to_i64();
                return Ok(a.zip_map_internal(&v, |x, y| x | y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __xor__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<i32>() {
                return Ok(self.map_internal(move |x| x ^ s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a ^ b)?.into_py(py));
            }
            if let Ok(s) = other.extract::<i64>() {
                return Ok(self.to_i64().map_internal(move |x| x ^ s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                let a = self.to_i64();
                return Ok(a.zip_map_internal(&v, |x, y| x ^ y)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __lshift__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<u32>() {
                return Ok(self.map_internal(move |x| x << s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a << b as u32)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                let a = self.to_i64();
                return Ok(a.zip_map_internal(&v, |x, y| x << y as u32)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __rshift__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            if let Ok(s) = other.extract::<u32>() {
                return Ok(self.map_internal(move |x| x >> s).into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
                return Ok(self.zip_map_internal(&v, |a, b| a >> b as u32)?.into_py(py));
            }
            if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
                let a = self.to_i64();
                return Ok(a.zip_map_internal(&v, |x, y| x >> y as u32)?.into_py(py));
            }
            return Ok(py.import("builtins")?.getattr("NotImplemented")?.into_any().unbind());
        })
    }

    pub fn __invert__(&self) -> VectorInt32 { self.map_internal(|x| !x) }

    // ── Named Aliases ───────────────────────────────────────────────────────

    pub fn add(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__add__(other) }
    pub fn sub(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__sub__(other) }
    pub fn mul(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__mul__(other) }
    pub fn div(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__truediv__(other) }
    pub fn floordiv(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__floordiv__(other) }
    pub fn modulo(&self, other: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__mod__(other) }

    // ── In-Place Dunders ─────────────────────────────────────────────────────

    pub fn __iadd__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<i32>() {
            crate::borrow_mut_waiting(slf).with_mut_slice(|slice| { for x in slice.iter_mut() { *x += s; } });
            return Ok(());
        }
        if let Ok(s) = other.extract::<f64>() {
            let c = s as i32;
            crate::borrow_mut_waiting(slf).with_mut_slice(|slice| { for x in slice.iter_mut() { *x += c; } });
            return Ok(());
        }
        if other.as_ptr() == slf.as_ptr() {
            crate::borrow_mut_waiting(slf).with_mut_slice(|s| { for x in s.iter_mut() { *x += *x; } });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let v_len = v.len_internal();
            let slf_len = g.len_internal();
            if v_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) { *a += *b; }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let v_len = v.len_internal();
            let slf_len = g.len_internal();
            if v_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) { *a += *b as i32; }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector>>() {
            let b = v.to_f64();
            let b_len = b.len_internal();
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if b_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) { *a += *c as i32; }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
            let b = v.to_f32();
            let b_len = b.len_internal();
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if b_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) { *a += *c as i32; }
                });
            });
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<i64>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if seq.len() != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, seq.len())));
            }
            g.with_mut_slice(|s_slice| {
                for (a, b) in s_slice.iter_mut().zip(seq.iter()) { *a += *b as i32; }
            });
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<f64>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if seq.len() != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, seq.len())));
            }
            g.with_mut_slice(|s_slice| {
                for (a, b) in s_slice.iter_mut().zip(seq.iter()) { *a += *b as i32; }
            });
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected int, VectorInt32, VectorInt, Vector, Vector32, or sequence"))
    }

    pub fn __isub__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<i32>() {
            crate::borrow_mut_waiting(slf).with_mut_slice(|slice| { for x in slice.iter_mut() { *x -= s; } });
            return Ok(());
        }
        if let Ok(s) = other.extract::<f64>() {
            let c = s as i32;
            crate::borrow_mut_waiting(slf).with_mut_slice(|slice| { for x in slice.iter_mut() { *x -= c; } });
            return Ok(());
        }
        if other.as_ptr() == slf.as_ptr() {
            crate::borrow_mut_waiting(slf).with_mut_slice(|s| { for x in s.iter_mut() { *x = 0; } });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let v_len = v.len_internal();
            let slf_len = g.len_internal();
            if v_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) { *a -= *b; }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let v_len = v.len_internal();
            let slf_len = g.len_internal();
            if v_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) { *a -= *b as i32; }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector>>() {
            let b = v.to_f64();
            let b_len = b.len_internal();
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if b_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) { *a -= *c as i32; }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
            let b = v.to_f32();
            let b_len = b.len_internal();
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if b_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) { *a -= *c as i32; }
                });
            });
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<i64>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if seq.len() != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, seq.len())));
            }
            g.with_mut_slice(|s_slice| {
                for (a, b) in s_slice.iter_mut().zip(seq.iter()) { *a -= *b as i32; }
            });
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<f64>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if seq.len() != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, seq.len())));
            }
            g.with_mut_slice(|s_slice| {
                for (a, b) in s_slice.iter_mut().zip(seq.iter()) { *a -= *b as i32; }
            });
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected int, VectorInt32, VectorInt, Vector, Vector32, or sequence"))
    }

    pub fn __imul__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<i32>() {
            crate::borrow_mut_waiting(slf).with_mut_slice(|slice| { for x in slice.iter_mut() { *x *= s; } });
            return Ok(());
        }
        if let Ok(s) = other.extract::<f64>() {
            let c = s as i32;
            crate::borrow_mut_waiting(slf).with_mut_slice(|slice| { for x in slice.iter_mut() { *x *= c; } });
            return Ok(());
        }
        if other.as_ptr() == slf.as_ptr() {
            crate::borrow_mut_waiting(slf).with_mut_slice(|s| { for x in s.iter_mut() { *x *= *x; } });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let v_len = v.len_internal();
            let slf_len = g.len_internal();
            if v_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) { *a *= *b; }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let v_len = v.len_internal();
            let slf_len = g.len_internal();
            if v_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) { *a *= *b as i32; }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector>>() {
            let b = v.to_f64();
            let b_len = b.len_internal();
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if b_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) { *a *= *c as i32; }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
            let b = v.to_f32();
            let b_len = b.len_internal();
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if b_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) { *a *= *c as i32; }
                });
            });
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<i64>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if seq.len() != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, seq.len())));
            }
            g.with_mut_slice(|s_slice| {
                for (a, b) in s_slice.iter_mut().zip(seq.iter()) { *a *= *b as i32; }
            });
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<f64>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if seq.len() != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, seq.len())));
            }
            g.with_mut_slice(|s_slice| {
                for (a, b) in s_slice.iter_mut().zip(seq.iter()) { *a *= *b as i32; }
            });
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected int, VectorInt32, VectorInt, Vector, Vector32, or sequence"))
    }

    pub fn __itruediv__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<i32>() {
            if s == 0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err("Division by zero"));
            }
            crate::borrow_mut_waiting(slf).with_mut_slice(|slice| { for x in slice.iter_mut() { *x = floordiv_i32(*x, s); } });
            return Ok(());
        }
        if let Ok(s) = other.extract::<f64>() {
            if s.fract() != 0.0 {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "cannot divide an integer vector in place by a fraction; use `v / x`",
                ));
            }
            let d = s as i32;
            if d == 0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err("Division by zero"));
            }
            crate::borrow_mut_waiting(slf).with_mut_slice(|slice| { for x in slice.iter_mut() { *x = floordiv_i32(*x, d); } });
            return Ok(());
        }
        if other.as_ptr() == slf.as_ptr() {
            crate::borrow_mut_waiting(slf).with_mut_slice(|s| { for x in s.iter_mut() { if *x != 0 { *x = 1; } } });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let v_len = v.len_internal();
            let slf_len = g.len_internal();
            if v_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) {
                        if *b == 0 { *a = 0; } else { *a = floordiv_i32(*a, *b); }
                    }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::VectorInt>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let v_len = v.len_internal();
            let slf_len = g.len_internal();
            if v_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, v_len)));
            }
            v.with_slice(|v_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, b) in s_slice.iter_mut().zip(v_slice.iter()) {
                        let d = *b as i32;
                        if d == 0 { *a = 0; } else { *a = floordiv_i32(*a, d); }
                    }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector>>() {
            let b = v.to_f64();
            let b_len = b.len_internal();
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if b_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) {
                        let d = *c as i32;
                        if d == 0 { *a = 0; } else { *a = floordiv_i32(*a, d); }
                    }
                });
            });
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<crate::vector::core::Vector32>>() {
            let b = v.to_f32();
            let b_len = b.len_internal();
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if b_len != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, b_len)));
            }
            b.with_slice(|b_slice| {
                g.with_mut_slice(|s_slice| {
                    for (a, c) in s_slice.iter_mut().zip(b_slice.iter()) {
                        let d = *c as i32;
                        if d == 0 { *a = 0; } else { *a = floordiv_i32(*a, d); }
                    }
                });
            });
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<i64>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if seq.len() != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, seq.len())));
            }
            g.with_mut_slice(|s_slice| {
                for (a, b) in s_slice.iter_mut().zip(seq.iter()) {
                    let d = *b as i32;
                    if d == 0 { *a = 0; } else { *a = floordiv_i32(*a, d); }
                }
            });
            return Ok(());
        }
        if let Ok(seq) = other.extract::<Vec<f64>>() {
            let mut g = crate::borrow_mut_waiting(slf);
            let slf_len = g.len_internal();
            if seq.len() != slf_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("Length mismatch: {} vs {}", slf_len, seq.len())));
            }
            g.with_mut_slice(|s_slice| {
                for (a, b) in s_slice.iter_mut().zip(seq.iter()) {
                    let d = *b as i32;
                    if d == 0 { *a = 0; } else { *a = floordiv_i32(*a, d); }
                }
            });
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected int, VectorInt32, VectorInt, Vector, Vector32, or sequence"))
    }

    // ── Scalar / Vector Arithmetic ───────────────────────────────────────────

    pub fn add_scalar(&self, s: i32) -> VectorInt32 { self.map_internal(move |x| x + s) }
    pub fn sub_scalar(&self, s: i32) -> VectorInt32 { self.map_internal(move |x| x - s) }
    pub fn mul_scalar(&self, s: i32) -> VectorInt32 { self.map_internal(move |x| x * s) }

    /// True division by a scalar — promotes to float64 `Vector`.
    pub fn div_scalar(&self, s: f64) -> PyResult<Vector> { self.to_f64().div_scalar(s) }

    pub fn add_vec(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            return Ok(self.zip_map_internal(&v, |a, b| a + b)?.into_py(py));
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
            return Ok(self.to_i64().zip_map_internal(&v, |x, y| x + y)?.into_py(py));
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected VectorInt32 or VectorInt"))
    }
    pub fn sub_vec(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            return Ok(self.zip_map_internal(&v, |a, b| a - b)?.into_py(py));
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
            return Ok(self.to_i64().zip_map_internal(&v, |x, y| x - y)?.into_py(py));
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected VectorInt32 or VectorInt"))
    }
    pub fn mul_vec(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            return Ok(self.zip_map_internal(&v, |a, b| a * b)?.into_py(py));
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
            return Ok(self.to_i64().zip_map_internal(&v, |x, y| x * y)?.into_py(py));
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected VectorInt32 or VectorInt"))
    }

    /// True division by a vector — promotes to float64 `Vector`.
    pub fn div_vec(&self, other: &Bound<'_, PyAny>) -> PyResult<Vector> {
        if let Ok(v) = other.extract::<PyRef<VectorInt32>>() {
            return self.to_f64().div_vec(&v.to_f64());
        }
        if let Ok(v) = other.extract::<PyRef<VectorInt>>() {
            return self.to_f64().div_vec(&v.to_f64());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected VectorInt32 or VectorInt"))
    }

    pub fn pow(&self, exp: &Bound<'_, PyAny>) -> PyResult<PyObject> { self.__pow__(exp, None) }

    /// Element-wise integer power `x ** exp` (non-negative exponent).
    pub fn pow_scalar(&self, exp: u32) -> VectorInt32 { self.map_internal(move |x| x.pow(exp)) }

    // ── In-Place Scalar Ops ──────────────────────────────────────────────────

    pub fn add_scalar_<'py>(slf: &Bound<'py, Self>, s: i32) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).with_mut_slice(|slice| {
            for x in slice.iter_mut() { *x += s; }
        });
        slf.clone()
    }

    pub fn sub_scalar_<'py>(slf: &Bound<'py, Self>, s: i32) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).with_mut_slice(|slice| {
            for x in slice.iter_mut() { *x -= s; }
        });
        slf.clone()
    }

    pub fn mul_scalar_<'py>(slf: &Bound<'py, Self>, s: i32) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).with_mut_slice(|slice| {
            for x in slice.iter_mut() { *x *= s; }
        });
        slf.clone()
    }

    pub fn div_scalar_<'py>(slf: &Bound<'py, Self>, s: i32) -> PyResult<Bound<'py, Self>> {
        if s == 0 {
            return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero"));
        }
        crate::borrow_mut_waiting(slf).with_mut_slice(|slice| {
            for x in slice.iter_mut() { *x = floordiv_i32(*x, s); }
        });
        Ok(slf.clone())
    }

    pub fn abs_<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).with_mut_slice(|s| {
            for x in s.iter_mut() { *x = x.abs(); }
        });
        slf.clone()
    }

    pub fn clamp_<'py>(slf: &Bound<'py, Self>, min: i32, max: i32) -> Bound<'py, Self> {
        crate::borrow_mut_waiting(slf).with_mut_slice(|s| {
            for x in s.iter_mut() { *x = crate::clip_value(*x, min, max); }
        });
        slf.clone()
    }
}


#[pymethods]
impl VectorInt {
    pub fn copy(&self) -> VectorInt { self.clone() }

    /// Return a shallow/COW clone of this VectorInt (PyTorch alias).
    #[pyo3(name = "clone")]
    pub fn clone_py(&self) -> Self {
        self.clone()
    }
}
#[pymethods]
impl VectorInt32 {
    pub fn copy(&self) -> VectorInt32 { self.clone() }

    /// Return a shallow/COW clone of this VectorInt32 (PyTorch alias).
    #[pyo3(name = "clone")]
    pub fn clone_py(&self) -> Self {
        self.clone()
    }
}


// ---------------------------------------------------------------------------
// Free-function arithmetic
// ---------------------------------------------------------------------------

/// Add a scalar to every element.
#[pyfunction]
pub fn add_scalar(v: &Vector, s: f64) -> Vector {
    v.map_internal(move |x| x + s)
}
/// Subtract a scalar from every element.
#[pyfunction]
pub fn sub_scalar(v: &Vector, s: f64) -> Vector {
    v.map_internal(move |x| x - s)
}
/// Multiply every element by a scalar.
#[pyfunction]
pub fn mul_scalar(v: &Vector, s: f64) -> Vector {
    v.map_internal(move |x| x * s)
}
/// Divide every element by a scalar. Raises `ZeroDivisionError` on zero.
#[pyfunction]
pub fn div_scalar(v: &Vector, s: f64) -> PyResult<Vector> {
    if s == 0.0 {
        return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
            "division by zero",
        ));
    }
    Ok(v.map_internal(move |x| x / s))
}
/// Element-wise power with a scalar exponent.
#[pyfunction]
pub fn pow_scalar(v: &Vector, e: f64) -> Vector {
    v.pow_scalar(e)
}
/// Clamp each element to [lo, hi].
#[pyfunction]
pub fn clamp(v: &Vector, lo: f64, hi: f64) -> Vector {
    v.clamp(lo, hi)
}

/// Element-wise addition of two vectors.
#[pyfunction]
pub fn add_vec(v1: &Vector, v2: &Vector) -> PyResult<Vector> {
    v1.zip_map_internal(v2, move |a, b| a + b)
}
/// Element-wise subtraction of two vectors.
#[pyfunction]
pub fn sub_vec(v1: &Vector, v2: &Vector) -> PyResult<Vector> {
    v1.zip_map_internal(v2, move |a, b| a - b)
}
/// Element-wise multiplication of two vectors.
#[pyfunction]
pub fn mul_vec(v1: &Vector, v2: &Vector) -> PyResult<Vector> {
    v1.zip_map_internal(v2, move |a, b| a * b)
}
/// Element-wise division of two vectors.
#[pyfunction]
pub fn div_vec(v1: &Vector, v2: &Vector) -> PyResult<Vector> {
    // Documents IEEE behaviour: 0-divisors yield INFINITY, not an error.
    v1.zip_map_internal(v2, move |a, b| a / b)
}
