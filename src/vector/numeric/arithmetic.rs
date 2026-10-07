//! Arithmetic: operators, in-place mutation, and scalar/vector wrappers.

use numpy::PyArray1;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::vector::core::Vector;
use crate::vector::core::ELEM_PAR_THRESHOLD;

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
    pub fn __iadd__(&mut self, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<f64>() {
            self.add_assign_scalar(s);
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            self.add_assign_vec(&v)?;
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector"))
    }

    pub fn __isub__(&mut self, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<f64>() {
            self.sub_assign_scalar(s);
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            self.sub_assign_vec(&v)?;
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector"))
    }

    pub fn __imul__(&mut self, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<f64>() {
            self.mul_assign_scalar(s);
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            self.mul_assign_vec(&v)?;
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector"))
    }

    pub fn __itruediv__(&mut self, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = other.extract::<f64>() {
            if s == 0.0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero"));
            }
            self.div_assign_scalar(s);
            return Ok(());
        }
        if let Ok(v) = other.extract::<PyRef<Vector>>() {
            self.div_assign_vec(&v)?;
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float or Vector"))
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
        let mut slf_mut = slf.borrow_mut();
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
        if let Ok(v32) = other.extract::<PyRef<crate::vector::vector32::Vector32>>() {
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
        let mut slf_mut = slf.borrow_mut();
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
        if let Ok(v32) = other.extract::<PyRef<crate::vector::vector32::Vector32>>() {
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
        let mut slf_mut = slf.borrow_mut();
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
        if let Ok(v32) = other.extract::<PyRef<crate::vector::vector32::Vector32>>() {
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
        let mut slf_mut = slf.borrow_mut();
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
        if let Ok(v32) = other.extract::<PyRef<crate::vector::vector32::Vector32>>() {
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
        slf.borrow_mut().add_assign_scalar(s);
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
        slf.borrow_mut().sub_assign_scalar(s);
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
        slf.borrow_mut().mul_assign_scalar(s);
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
        slf.borrow_mut().div_assign_scalar(s);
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
        slf.borrow_mut().sin_assign();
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
        slf.borrow_mut().cos_assign();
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
        slf.borrow_mut().exp_assign();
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
        slf.borrow_mut().sqrt_assign();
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
        slf.borrow_mut().abs_assign();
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
        slf.borrow_mut().clamp_assign(min, max);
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
        if let Ok(v32) = rhs.extract::<PyRef<crate::vector::vector32::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a + b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::vector_int::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a + b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "Expected float, Vector, Vector32, or VectorInt",
        ))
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
        if let Ok(v32) = rhs.extract::<PyRef<crate::vector::vector32::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a - b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::vector_int::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a - b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, Vector32, or VectorInt"))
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
        if let Ok(v32) = lhs.extract::<PyRef<crate::vector::vector32::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| a - b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = lhs.extract::<PyRef<crate::vector::vector_int::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| a - b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, Vector32, or VectorInt"))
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
        if let Ok(v32) = rhs.extract::<PyRef<crate::vector::vector32::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a * b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::vector_int::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a * b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, Vector32, or VectorInt"))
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
        if let Ok(v32) = rhs.extract::<PyRef<crate::vector::vector32::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a / b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::vector_int::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a / b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, Vector32, or VectorInt"))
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
        if let Ok(v32) = lhs.extract::<PyRef<crate::vector::vector32::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| a / b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        if let Ok(vi) = lhs.extract::<PyRef<crate::vector::vector_int::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || other.zip_map_internal(&this, move |a, b| a / b)).map(|v| v.into_pyobject(py).unwrap().into_any().unbind());
        }
        Err(pyo3::exceptions::PyTypeError::new_err("Expected float, Vector, Vector32, or VectorInt"))
    }

    pub fn __floordiv__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Vector> {
        let py = rhs.py();
        if let Ok(s) = rhs.extract::<f64>() {
            if s == 0.0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
                    "division by zero",
                ));
            }
            let this = self.clone();
            return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| (x / s).floor())));
        }
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| (a / b).floor()));
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::vector_int::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| (a / b).floor()));
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "Expected float, Vector, or VectorInt",
        ))
    }

    pub fn __mod__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Vector> {
        let py = rhs.py();
        if let Ok(s) = rhs.extract::<f64>() {
            if s == 0.0 {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
                    "modulo by zero",
                ));
            }
            let this = self.clone();
            return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, move |x| x % s)));
        }
        if let Ok(v) = rhs.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a % b));
        }
        if let Ok(vi) = rhs.extract::<PyRef<crate::vector::vector_int::VectorInt>>() {
            let this = self.clone();
            let other = vi.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a % b));
        }
        if let Ok(v32) = rhs.extract::<PyRef<crate::vector::vector32::Vector32>>() {
            let this = self.clone();
            let other = v32.to_f64();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a % b));
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "Expected float, Vector, Vector32, or VectorInt",
        ))
    }

    pub fn __pow__(
        &self,
        exp: &Bound<'_, PyAny>,
        _modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vector> {
        let py = exp.py();
        if let Ok(s) = exp.extract::<f64>() {
            let this = self.clone();
            // Fast paths for the common exponents (mirrors numpy's power
            // fast paths); libm powf costs ~9ns/element vs ~0.5ns here.
            if s == 0.0 {
                return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, |_| 1.0)));
            }
            if s == 1.0 {
                return Ok(this);
            }
            if s == 2.0 {
                return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, |x| x * x)));
            }
            if s == 3.0 {
                return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, |x| x * x * x)));
            }
            if s == -1.0 {
                return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, |x| 1.0 / x)));
            }
            if s == 0.5 {
                return py.allow_threads(move || Ok(this.map_with_threshold(ELEM_PAR_THRESHOLD, |x| x.sqrt())));
            }
            return py.allow_threads(move || Ok(this.map_internal(move |x| x.powf(s))));
        }
        if let Ok(v) = exp.extract::<PyRef<Vector>>() {
            let this = self.clone();
            let other = v.clone();
            return py.allow_threads(move || this.zip_map_internal(&other, move |a, b| a.powf(b)));
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "Expected float or Vector",
        ))
    }

    /// Element-wise power: self^exp.
    ///
    /// Accepts a float exponent or a Vector of per-element exponents.
    ///
    /// Examples:
    ///     >>> from rmath import Vector
    ///     >>> Vector([2, 3]).pow(2)
    ///     Vector([4.0, 9.0], dtype=float64)
    pub fn pow(&self, exp: &Bound<'_, PyAny>) -> PyResult<Vector> {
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

    /// Export directly to a 1D NumPy ndarray (fast native memcpy).
    pub fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.with_slice(|s| {
            let py_arr = PyArray1::from_slice(py, s);
            Ok(py_arr.into_any())
        })
    }

    /// __array__ protocol — lets np.array(vec) and np.asarray(vec) work directly
    #[pyo3(signature = (dtype=None, copy=None))]
    pub fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let arr = self.to_numpy(py)?;
        if let Some(dt) = dtype {
            let kwargs = pyo3::types::PyDict::new(py);
            kwargs.set_item("dtype", dt)?;
            if let Some(c) = copy {
                kwargs.set_item("copy", c)?;
            }
            let np = py.import("numpy")?;
            return Ok(np.call_method("asarray", (&arr,), Some(&kwargs))?.into_any());
        }
        Ok(arr)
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

}
