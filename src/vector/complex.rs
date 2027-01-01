use pyo3::prelude::*;
use crate::vector::{Vector, VectorBool};
use num_complex::Complex64;
use rayon::prelude::*;

/// A high-performance container for complex-valued signals (f64 + i*f64).
///
/// `ComplexVector` provides optimized operations for Fourier-domain or
/// analytical signal data where complex numbers are required. Elements
/// are stored as contiguous 128-bit blocks (2x f64).
///
/// Examples:
///     >>> from rmath.vector import ComplexVector
///     >>> cv = ComplexVector([1, 2], [0, 1])
///     >>> cv.to_mags()
///     Vector([1.0, 2.2361])
#[pyclass(module = "rmath.vector")]
#[derive(Clone)]
pub struct ComplexVector {
    pub data: Vec<Complex64>,
}

#[pymethods]
impl ComplexVector {
    /// Create a new ComplexVector from real and imaginary components.
    ///
    /// Examples:
    ///     >>> from rmath.vector import ComplexVector
    ///     >>> cv = ComplexVector([1, 2], [0, 1])
    ///     >>> cv
    ///     ComplexVector([1+0j, 2+1j])
    #[new]
    pub fn new(real: Vec<f64>, imag: Vec<f64>) -> PyResult<Self> {
        if real.len() != imag.len() {
            return Err(pyo3::exceptions::PyValueError::new_err("Len mismatch"));
        }
        let data = real.into_iter().zip(imag.into_iter())
            .map(|(r, i)| Complex64::new(r, i))
            .collect();
        Ok(ComplexVector { data })
    }

    /// Return a Vector of the magnitudes (L2 norms) of each complex element.
    pub fn to_mags(&self) -> Vector {
        let mags = self.data.par_iter().map(|c| c.norm()).collect();
        Vector::new(mags)
    }

    /// Return a Vector of the phases (angles in radians) of each complex element.
    pub fn to_phases(&self) -> Vector {
        let phases = self.data.par_iter().map(|c| c.arg()).collect();
        Vector::new(phases)
    }

    /// `np.asarray(cv)` gives a complex128 array, not an object array.
    #[pyo3(signature = (dtype=None, copy=None))]
    pub fn __array__(
        &self,
        py: Python<'_>,
        dtype: Option<&Bound<'_, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<PyObject> {
        crate::np_guard::require_numpy(py)?;
        let values = numpy::PyArray1::from_slice(py, &self.data);
        crate::np_guard::export(py, values.into_any().unbind(), dtype, copy)
    }

    pub fn __len__(&self) -> usize {
        self.data.len()
    }

    /// Build a ComplexVector from Python numbers (int, float or complex).
    ///
    /// Examples:
    ///     >>> ComplexVector.from_complex([1 + 2j, 3j, 4])
    ///     ComplexVector([1+2j, 0+3j, 4+0j])
    #[staticmethod]
    pub fn from_complex(values: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut data = Vec::new();
        for item in values.try_iter()? {
            let item = item?;
            let re: f64 = item.getattr("real")?.extract()?;
            let im: f64 = item.getattr("imag")?.extract()?;
            data.push(Complex64::new(re, im));
        }
        Ok(ComplexVector { data })
    }

    /// Real parts as a Vector.
    #[getter]
    pub fn real(&self) -> Vector {
        Vector::new(self.data.iter().map(|c| c.re).collect())
    }

    /// Imaginary parts as a Vector.
    #[getter]
    pub fn imag(&self) -> Vector {
        Vector::new(self.data.iter().map(|c| c.im).collect())
    }

    /// Return the elements as a list of Python complex numbers.
    pub fn to_list<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, pyo3::types::PyComplex>> {
        self.data
            .iter()
            .map(|c| pyo3::types::PyComplex::from_doubles(py, c.re, c.im))
            .collect()
    }

    /// Export to a NumPy complex128 array (a copy). Needs NumPy.
    pub fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray1<Complex64>>> {
        crate::np_guard::require_numpy(py)?;
        Ok(numpy::PyArray1::from_vec(py, self.data.clone()))
    }

    pub fn __getitem__<'py>(&self, py: Python<'py>, index: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        let n = self.data.len() as isize;
        if let Ok(slice) = index.downcast::<pyo3::types::PySlice>() {
            let ind = slice.indices(n)?;
            let mut out = Vec::new();
            let mut i = ind.start;
            while (ind.step > 0 && i < ind.stop) || (ind.step < 0 && i > ind.stop) {
                out.push(self.data[i as usize]);
                i += ind.step;
            }
            return Ok(Py::new(py, ComplexVector { data: out })?.into_any());
        }
        let mut i: isize = index.extract()?;
        if i < 0 {
            i += n;
        }
        if i < 0 || i >= n {
            return Err(pyo3::exceptions::PyIndexError::new_err("ComplexVector index out of range"));
        }
        let c = self.data[i as usize];
        Ok(pyo3::types::PyComplex::from_doubles(py, c.re, c.im).into_any().unbind())
    }

    pub fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let list = pyo3::types::PyList::new(py, self.to_list(py))?;
        list.call_method0("__iter__")
    }

    pub fn __repr__(&self) -> String {
        let fmt = |c: &Complex64| {
            let sign = if c.im.is_sign_negative() && !c.im.is_nan() { "-" } else { "+" };
            format!("{}{}{}j", c.re, sign, c.im.abs())
        };
        let n = self.data.len();
        let body = if n <= 10 {
            self.data.iter().map(fmt).collect::<Vec<_>>().join(", ")
        } else {
            let head: Vec<_> = self.data[..3].iter().map(fmt).collect();
            let tail: Vec<_> = self.data[n - 3..].iter().map(fmt).collect();
            format!("{}, ..., {}", head.join(", "), tail.join(", "))
        };
        format!("ComplexVector([{}])", body)
    }

    pub fn __str__(&self) -> String {
        self.__repr__()
    }

    /// Apply a boolean mask in-place, zeroing out elements where the mask is false.
    /// Accepts VectorBool, numpy bool array, or list of bools.
    /// Highly efficient for frequency filtering in DSP.
    pub fn mask_inplace(&mut self, mask: &Bound<'_, PyAny>) -> PyResult<()> {
        let n = self.data.len();
        // Fast path: VectorBool bit mask
        if let Ok(vb) = mask.extract::<PyRef<VectorBool>>() {
            if vb.len_internal() != n {
                return Err(pyo3::exceptions::PyValueError::new_err("Mask length mismatch"));
            }
            for i in 0..n {
                if !vb.get_bit(i) {
                    self.data[i] = Complex64::new(0.0, 0.0);
                }
            }
            return Ok(());
        }
        // NumPy boolean array
        if let Ok(npb) = crate::np_guard::extract_np::<numpy::PyReadonlyArrayDyn<bool>>(&mask) {
            if let Ok(slice) = npb.as_slice() {
                if slice.len() != n {
                    return Err(pyo3::exceptions::PyValueError::new_err("Mask length mismatch"));
                }
                for (i, &keep) in slice.iter().enumerate() {
                    if !keep {
                        self.data[i] = Complex64::new(0.0, 0.0);
                    }
                }
                return Ok(());
            }
        }
        // Python list of bools
        let bool_mask: Vec<bool> = mask.extract()?;
        if bool_mask.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err("Mask length mismatch"));
        }
        for (i, &keep) in bool_mask.iter().enumerate() {
            if !keep {
                self.data[i] = Complex64::new(0.0, 0.0);
            }
        }
        Ok(())
    }
}
