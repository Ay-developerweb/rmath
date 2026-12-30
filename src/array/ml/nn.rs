use pyo3::prelude::*;
use crate::array::core::Array;
use crate::array::autograd::{Reduction, Tensor};
use crate::vector::kernels::fast_exp;
use crate::vector::Vector;
use rayon::prelude::*;
use rand::{Rng, SeedableRng};

/// Assemble a loss result: mean/sum → float, none → per-element Array.
fn finish_loss(
    py: Python<'_>,
    red: Reduction,
    total: f64,
    divisor: f64,
    none_out: Option<Array>,
) -> PyResult<Py<PyAny>> {
    match red {
        Reduction::None_ => Ok(none_out
            .expect("internal error: none-reduction loss output missing")
            .into_pyobject(py)?
            .into_any()
            .unbind()),
        Reduction::Mean => Ok((total / divisor).into_pyobject(py)?.into_any().unbind()),
        Reduction::Sum => Ok(total.into_pyobject(py)?.into_any().unbind()),
    }
}

/// Normalized target accepted by every cross-entropy entry point.
pub(crate) enum CrossEntropyTarget {
    Labels(Vec<i64>),
    Soft(Array),
}

/// Convert supported target containers into either class indices or a
/// probability matrix. One-dimensional and N×1 inputs are class labels;
/// soft targets must match the logits shape exactly.
pub(crate) fn normalize_cross_entropy_target(
    target: &Bound<'_, PyAny>,
    logits_shape: &[usize],
) -> PyResult<CrossEntropyTarget> {
    let target_array = if let Ok(tensor) = target.extract::<PyRef<Tensor>>() {
        tensor.data_ptr.read().unwrap().clone()
    } else if let Ok(array) = target.extract::<PyRef<Array>>() {
        array.clone()
    } else {
        Array::new(target.clone(), None).map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(
                "target must be class labels shaped (N,) or (N, 1), or soft targets matching logits",
            )
        })?
    };

    // Prefer an exact logits-shape match for soft targets. This resolves the
    // (N, 1) ambiguity when logits have one class; 1-D targets remain labels.
    if target_array.shape.as_slice() == logits_shape {
        return Ok(CrossEntropyTarget::Soft(target_array));
    }

    let is_label_shape = target_array.shape.len() == 1
        || (target_array.shape.len() == 2 && target_array.shape[1] == 1);

    if is_label_shape {
        let values = target_array.to_vec_f64();
        let mut labels = Vec::with_capacity(values.len());
        const I64_UPPER_BOUND_EXCLUSIVE: f64 = 9_223_372_036_854_775_808.0;
        for value in values {
            if !value.is_finite()
                || value.fract() != 0.0
                || value < i64::MIN as f64
                || value >= I64_UPPER_BOUND_EXCLUSIVE
            {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "class-label targets must contain finite integer values",
                ));
            }
            labels.push(value as i64);
        }
        return Ok(CrossEntropyTarget::Labels(labels));
    }

    Err(pyo3::exceptions::PyValueError::new_err(
        "cross-entropy targets must be class labels shaped (N,) or (N, 1), or soft targets with the same shape as logits",
    ))
}

pub fn register_nn(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.setattr(
        "__doc__",
        "rmath.nn — Neural Network building blocks.\n\n\
        Provides high-performance, SIMD-accelerated activation functions, \
        loss functions, normalization layers, and weight initializers.\n\n\
        Activations: relu, sigmoid, leaky_relu, gelu, softmax\n\
        Loss: mse_loss, mae_loss/l1_loss, huber_loss/smooth_l1_loss,\n\
        binary_cross_entropy, binary_cross_entropy_with_logits/bce_with_logits_loss,\n\
        cross_entropy_loss, nll_loss, kl_div (all accept reduction=)\n\
        Layers: batch_norm, layer_norm, dropout",
    )?;

    // Activations
    m.add_function(wrap_pyfunction!(relu, m)?)?;
    m.add_function(wrap_pyfunction!(sigmoid, m)?)?;
    m.add_function(wrap_pyfunction!(leaky_relu, m)?)?;
    m.add_function(wrap_pyfunction!(gelu, m)?)?;
    m.add_function(wrap_pyfunction!(softmax, m)?)?;
    
    // Loss
    m.add_function(wrap_pyfunction!(mse_loss, m)?)?;
    m.add_function(wrap_pyfunction!(mae_loss, m)?)?;
    m.add_function(wrap_pyfunction!(l1_loss, m)?)?;
    m.add_function(wrap_pyfunction!(huber_loss, m)?)?;
    m.add_function(wrap_pyfunction!(smooth_l1_loss, m)?)?;
    m.add_function(wrap_pyfunction!(binary_cross_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(binary_cross_entropy_with_logits, m)?)?;
    m.add_function(wrap_pyfunction!(bce_with_logits_loss, m)?)?;
    m.add_function(wrap_pyfunction!(cross_entropy_loss, m)?)?;
    m.add_function(wrap_pyfunction!(nll_loss, m)?)?;
    m.add_function(wrap_pyfunction!(kl_div, m)?)?;
    
    // Layers
    m.add_function(wrap_pyfunction!(batch_norm, m)?)?;
    m.add_function(wrap_pyfunction!(layer_norm, m)?)?;
    m.add_function(wrap_pyfunction!(dropout, m)?)?;
    
    // Initializers
    let init_mod = PyModule::new(m.py(), "initializers")?;
    register_initializers(&init_mod)?;
    m.add_submodule(&init_mod)?;
    pyo3::py_run!(m.py(), init_mod, "import sys; sys.modules['rmath.nn.initializers'] = init_mod");

    Ok(())
}

fn register_initializers(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.setattr(
        "__doc__",
        "rmath.nn.initializers — Weight initialization strategies.\n\n\
        Provides parameter initialization for neural networks, including \
        Glorot (Xavier) and He (Kaiming) initializations.",
    )?;
    m.add_function(wrap_pyfunction!(glorot_uniform, m)?)?;
    m.add_function(wrap_pyfunction!(glorot_normal, m)?)?;
    m.add_function(wrap_pyfunction!(he_uniform, m)?)?;
    m.add_function(wrap_pyfunction!(he_normal, m)?)?;
    Ok(())
}

fn get_fan_in_out(shape: &[usize]) -> (usize, usize) {
    match shape.len() {
        0 => (1, 1),
        1 => (shape[0].max(1), shape[0].max(1)),
        _ => (shape[1].max(1), shape[0].max(1)),
    }
}

#[pyfunction]
#[pyo3(signature = (*shape, seed = None))]
pub fn glorot_uniform(shape: Vec<usize>, seed: Option<u64>) -> Array {
    let (fan_in, fan_out) = get_fan_in_out(&shape);
    let limit = (6.0 / (fan_in as f64 + fan_out as f64)).sqrt();
    let n: usize = shape.iter().product();
    let data = match seed.or_else(crate::rng::next_global_seed) {
        Some(s) => {
            let mut rng = rand::rngs::StdRng::seed_from_u64(s);
            (0..n).map(|_| rng.gen_range(-limit..limit)).collect()
        }
        None => {
            let mut rng = rand::thread_rng();
            (0..n).map(|_| rng.gen_range(-limit..limit)).collect()
        }
    };
    Array::from_flat(data, shape)
}

#[pyfunction]
#[pyo3(signature = (*shape, seed = None))]
pub fn glorot_normal(shape: Vec<usize>, seed: Option<u64>) -> Array {
    let (fan_in, fan_out) = get_fan_in_out(&shape);
    let std = (2.0 / (fan_in as f64 + fan_out as f64)).sqrt();
    let n: usize = shape.iter().product();
    let data = match seed.or_else(crate::rng::next_global_seed) {
        Some(s) => {
            let mut rng = rand::rngs::StdRng::seed_from_u64(s);
            (0..n).map(|_| rng.sample::<f64, _>(rand_distr::StandardNormal) * std).collect()
        }
        None => {
            let mut rng = rand::thread_rng();
            (0..n).map(|_| rng.sample::<f64, _>(rand_distr::StandardNormal) * std).collect()
        }
    };
    Array::from_flat(data, shape)
}

#[pyfunction]
#[pyo3(signature = (*shape, seed = None))]
pub fn he_uniform(shape: Vec<usize>, seed: Option<u64>) -> Array {
    let (fan_in, _) = get_fan_in_out(&shape);
    let limit = (6.0 / fan_in as f64).sqrt();
    let n: usize = shape.iter().product();
    let data = match seed.or_else(crate::rng::next_global_seed) {
        Some(s) => {
            let mut rng = rand::rngs::StdRng::seed_from_u64(s);
            (0..n).map(|_| rng.gen_range(-limit..limit)).collect()
        }
        None => {
            let mut rng = rand::thread_rng();
            (0..n).map(|_| rng.gen_range(-limit..limit)).collect()
        }
    };
    Array::from_flat(data, shape)
}

#[pyfunction]
#[pyo3(signature = (*shape, seed = None))]
/// He (Kaiming) normal initialisation. The last dimension is the number of
/// inputs, as in PyTorch: `he_normal(out_features, in_features)`.
pub fn he_normal(shape: Vec<usize>, seed: Option<u64>) -> Array {
    let (fan_in, _) = get_fan_in_out(&shape);
    let std = (2.0 / fan_in as f64).sqrt();
    let n: usize = shape.iter().product();
    let data = match seed.or_else(crate::rng::next_global_seed) {
        Some(s) => {
            let mut rng = rand::rngs::StdRng::seed_from_u64(s);
            (0..n).map(|_| rng.sample::<f64, _>(rand_distr::StandardNormal) * std).collect()
        }
        None => {
            let mut rng = rand::thread_rng();
            (0..n).map(|_| rng.sample::<f64, _>(rand_distr::StandardNormal) * std).collect()
        }
    };
    Array::from_flat(data, shape)
}

#[pymethods]
impl Array {

    // ── Activations ───────────────────────────────────────────────────────

    /// Apply the Sigmoid activation function element-wise.
    ///
    /// σ(x) = 1 / (1 + e⁻ˣ)
    ///
    /// Example:
    ///     >>> a = ra.Array([-1.0, 0.0, 1.0])
    ///     >>> a.sigmoid()
    ///     Array([0.2689, 0.5000, 0.7311])
    pub fn sigmoid(&self) -> Self {
        if !self.is_f32() && self.is_contiguous() {
            let n = self.len();
            let mut out = Vec::with_capacity(n);
            unsafe { out.set_len(n); }
            let src = self.data();
            crate::vector::simd_trig::sigmoid_batch(&src, &mut out);
            Self::from_flat(out, self.shape.clone())
        } else {
            self.map_elements(|x| 1.0 / (1.0 + fast_exp(-x)))
        }
    }

    /// Derivative of the Sigmoid function.
    pub fn sigmoid_deriv(&self) -> Self {
        self.map_elements(|x| {
            let s = 1.0 / (1.0 + fast_exp(-x));
            s * (1.0 - s)
        })
    }

    /// Apply the Rectified Linear Unit (ReLU) activation function element-wise.
    ///
    /// f(x) = max(0, x)
    ///
    /// Examples:
    ///     >>> import rmath.array as ra
    ///     >>> a = ra.Array([-1.0, 0.0, 1.0])
    ///     >>> a.relu()
    ///     Array([0.0000, 0.0000, 1.0000])
    pub fn relu(&self) -> Self { self.op_unary(|x| x.max(0.0), |x| x.max(0.0)) }

    /// Derivative of ReLU.
    pub fn relu_deriv(&self) -> Self { self.map_elements(|x| if x > 0.0 { 1.0 } else { 0.0 }) }

    pub fn leaky_relu(&self, alpha: f64) -> Self {
        self.map_elements(|x| if x >= 0.0 { x } else { alpha * x })
    }

    pub fn leaky_relu_deriv(&self, alpha: f64) -> Self {
        self.map_elements(|x| if x >= 0.0 { 1.0 } else { alpha })
    }

    pub fn elu(&self, alpha: f64) -> Self {
        self.map_elements(|x| if x >= 0.0 { x } else { alpha * (fast_exp(x) - 1.0) })
    }

    pub fn selu(&self) -> Self {
        const ALPHA: f64 = 1.6732632423543772;
        const SCALE: f64 = 1.0507009873554805;
        self.map_elements(|x| SCALE * if x >= 0.0 { x } else { ALPHA * (fast_exp(x) - 1.0) })
    }

    /// Apply the Gaussian Error Linear Unit (GELU) activation function.
    ///
    /// This uses the standard approximation for computational efficiency.
    pub fn gelu(&self) -> Self {
        // Approximation: x * 0.5 * (1 + tanh(sqrt(2/π) * (x + 0.044715x³)))
        self.map_elements(|x| {
            let c = (2.0f64 / std::f64::consts::PI).sqrt();
            x * 0.5 * (1.0 + (c * (x + 0.044715 * x.powi(3))).tanh())
        })
    }

    pub fn swish(&self) -> Self {
        self.map_elements(|x| x / (1.0 + fast_exp(-x)))
    }

    /// Derivative of sqrt: 0.5 / sqrt(x)
    pub fn sqrt_deriv(&self) -> Self {
        self.map_elements(|x| 0.5 / (x + 1e-15).sqrt())
    }

    /// Derivative of clamp: 1 inside bounds, 0 outside
    pub fn clamp_deriv(&self, min: f64, max: f64) -> Self {
        self.map_elements(|x| if x >= min && x <= max { 1.0 } else { 0.0 })
    }

    /// Derivative of GELU (approximation)
    pub fn gelu_deriv(&self) -> Self {
        let k = (2.0f64 / std::f64::consts::PI).sqrt();
        self.map_elements(|x| {
            let inner = k * (x + 0.044715 * x.powi(3));
            let tanh_inner = inner.tanh();
            let sech2 = 1.0 - tanh_inner * tanh_inner;
            let d_inner = k * (1.0 + 3.0 * 0.044715 * x * x);
            0.5 * (1.0 + tanh_inner) + x * 0.5 * sech2 * d_inner
        })
    }

    /// Derivative of swish: swish(x) + sigmoid(x) * (1 - swish(x))
    pub fn swish_deriv(&self) -> Self {
        self.map_elements(|x| {
            let s = 1.0 / (1.0 + fast_exp(-x));
            let sw = x * s;
            sw + s * (1.0 - sw)
        })
    }

    /// Softmax Jacobian-vector product: (grad - sum(grad * softmax, dim=-1)) * softmax
    pub fn softmax_jvp(&self, grad: &Self) -> Self {
        self.map_grad_rows(grad, |sm, g, par| {
            let dot: f64 = if par {
                sm.par_iter().zip(g.par_iter()).map(|(s, gi)| s * gi).sum()
            } else {
                sm.iter().zip(g).map(|(s, gi)| s * gi).sum()
            };
            move |s: f64, gi: f64| s * (gi - dot)
        })
    }

    /// Derivative of log_softmax: grad - exp(log_softmax) * sum(grad, dim=-1)
    pub fn log_softmax_deriv(&self, grad: &Self) -> Self {
        self.map_grad_rows(grad, |_, g, par| {
            let sum_g: f64 = if par { g.par_iter().sum() } else { g.iter().sum() };
            move |l: f64, gi: f64| gi - l.exp() * sum_g
        })
    }

    pub fn mish(&self) -> Self {
        self.map_elements(|x| x * ((1.0 + fast_exp(x)).ln()).tanh())
    }

    pub fn softplus(&self) -> Self {
        self.map_elements(|x| (1.0 + fast_exp(x)).ln())
    }

    /// Apply the Softmax function along the last dimension.
    ///
    /// This rescales elements such that they are in range [0, 1] and sum to 1.
    ///
    /// Example:
    ///     >>> a = ra.Array([[1.0, 2.0, 3.0]])
    ///     >>> a.softmax()
    ///     Array([[0.0900, 0.2447, 0.6652]])
    pub fn softmax(&self) -> Self {
        if self.len() == 0 {
            return self.clone();
        }
        let (r, c) = if self.shape.len() <= 1 {
            (1, self.len())
        } else {
            let c = *self.shape.last().unwrap_or(&1);
            let r = if c > 0 { self.len() / c } else { 0 };
            (r, c)
        };

        let mut out = vec![0.0; r * c];

        if !self.is_f32() && self.is_contiguous() {
            self.with_slice_f64(|d| {
                if r == 1 {
                    crate::vector::simd_trig::softmax_batch(d, &mut out);
                } else {
                    out.par_chunks_exact_mut(c)
                        .zip(d.par_chunks_exact(c))
                        .for_each(|(out_row, in_row)| {
                            let max_val = in_row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                            let mut sum = 0.0;
                            for (o, &x) in out_row.iter_mut().zip(in_row.iter()) {
                                let e = fast_exp(x - max_val);
                                *o = e;
                                sum += e;
                            }
                            let inv_sum = 1.0 / sum;
                            for o in out_row.iter_mut() {
                                *o *= inv_sum;
                            }
                        });
                }
            });
        } else {
            self.with_slice_f64(|d| {
                if r == 1 {
                    let max_val = d.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let mut sum = 0.0;
                    for (o, &x) in out.iter_mut().zip(d.iter()) {
                        let e = fast_exp(x - max_val);
                        *o = e;
                        sum += e;
                    }
                    let inv_sum = 1.0 / sum;
                    for o in out.iter_mut() {
                        *o *= inv_sum;
                    }
                } else if c > 0 {
                    out.par_chunks_exact_mut(c)
                        .zip(d.par_chunks_exact(c))
                        .for_each(|(out_row, in_row)| {
                            let max_val = in_row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                            let mut sum = 0.0;
                            for (o, &x) in out_row.iter_mut().zip(in_row.iter()) {
                                let e = fast_exp(x - max_val);
                                *o = e;
                                sum += e;
                            }
                            let inv_sum = 1.0 / sum;
                            for o in out_row.iter_mut() {
                                *o *= inv_sum;
                            }
                        });
                }
            });
        }

        let res = Self::from_flat(out, self.shape.clone());
        if self.is_f32() { res.to_f32().unwrap() } else { res }
    }

    pub fn log_softmax(&self) -> Self {
        if self.len() == 0 {
            return self.clone();
        }
        let (r, c) = if self.shape.len() <= 1 {
            (1, self.len())
        } else {
            let c = *self.shape.last().unwrap_or(&1);
            let r = if c > 0 { self.len() / c } else { 0 };
            (r, c)
        };

        let mut out = vec![0.0; r * c];
        self.with_slice_f64(|d| {
            if r == 1 {
                let max_val = if c >= 8192 {
                    d.par_iter().cloned().reduce(|| f64::NEG_INFINITY, f64::max)
                } else {
                    d.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
                };
                let sum_exp: f64 = if c >= 8192 {
                    d.par_iter().map(|&x| fast_exp(x - max_val)).sum()
                } else {
                    d.iter().map(|&x| fast_exp(x - max_val)).sum()
                };
                let log_sum = sum_exp.ln();
                if c >= 8192 {
                    out.par_chunks_mut(8192)
                        .zip(d.par_chunks(8192))
                        .for_each(|(o_c, d_c)| {
                            for i in 0..o_c.len() {
                                o_c[i] = (d_c[i] - max_val) - log_sum;
                            }
                        });
                } else {
                    for (o, &x) in out.iter_mut().zip(d.iter()) {
                        *o = (x - max_val) - log_sum;
                    }
                }
            } else if c > 0 {
                out.par_chunks_exact_mut(c)
                    .zip(d.par_chunks_exact(c))
                    .for_each(|(out_row, in_row)| {
                        let max_val = in_row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                        let mut sum_exp = 0.0;
                        for &x in in_row.iter() {
                            sum_exp += fast_exp(x - max_val);
                        }
                        let log_sum = sum_exp.ln();
                        for (o, &x) in out_row.iter_mut().zip(in_row.iter()) {
                            *o = (x - max_val) - log_sum;
                        }
                    });
            }
        });

        let res = Self::from_flat(out, self.shape.clone());
        if self.is_f32() { res.to_f32().unwrap() } else { res }
    }

    pub fn hardswish(&self) -> Self {
        self.map_elements(|x| x * ((x + 3.0).clamp(0.0, 6.0) / 6.0))
    }

    // ── Loss functions ────────────────────────────────────────────────────
    //
    // All losses accept reduction="mean"|"sum"|"none" (torch naming; mean
    // keeps the historical default). mean/sum return a float; "none" returns
    // a per-element (per-row for CE/NLL) loss Array. Targets broadcast to
    // the prediction shape where numpy rules allow.

    /// Compute the Mean Squared Error (MSE) loss between this array and Target.
    #[pyo3(signature = (target, reduction = "mean"))]
    pub fn mse_loss(&self, py: Python<'_>, target: &Array, reduction: &str) -> PyResult<Py<PyAny>> {
        let red = Reduction::parse(reduction)?;
        let t = self.loss_target_arr(target)?;
        let n = self.len() as f64;
        if !red.is_none()
            && self.shape == t.shape
            && !self.is_f32()
            && self.is_contiguous()
            && t.is_contiguous()
        {
            let mean = crate::vector::simd_trig::mse_loss_batch(&self.data(), &t.data());
            return match red {
                Reduction::Mean => Ok(mean.into_pyobject(py)?.into_any().unbind()),
                _ => Ok((mean * n).into_pyobject(py)?.into_any().unbind()),
            };
        }
        let (sum, per_elem) = if red.is_none() {
            let v = self.with_slice_f64(|sd| {
                t.with_slice_f64(|td| {
                    sd.par_iter().zip(td.par_iter()).map(|(&p, &ti)| {
                        let d = p - ti;
                        d * d
                    }).collect::<Vec<f64>>()
                })
            });
            (0.0, Some(Array::from_flat(v, self.shape.clone())))
        } else {
            (self.with_slice_f64(|sd| {
                t.with_slice_f64(|td| {
                    sd.par_iter().zip(td.par_iter()).map(|(&p, &ti)| {
                        let d = p - ti;
                        d * d
                    }).sum::<f64>()
                })
            }), None)
        };
        finish_loss(py, red, sum, n, per_elem)
    }

    /// Mean Absolute Error
    #[pyo3(signature = (target, reduction = "mean"))]
    pub fn mae_loss(&self, py: Python<'_>, target: &Array, reduction: &str) -> PyResult<Py<PyAny>> {
        let red = Reduction::parse(reduction)?;
        let t = self.loss_target_arr(target)?;
        let n = self.len() as f64;
        let (sum, per_elem) = if red.is_none() {
            let v = self.with_slice_f64(|sd| {
                t.with_slice_f64(|td| {
                    sd.par_iter().zip(td.par_iter()).map(|(&p, &ti)| (p - ti).abs()).collect::<Vec<f64>>()
                })
            });
            (0.0, Some(Array::from_flat(v, self.shape.clone())))
        } else {
            (self.with_slice_f64(|sd| {
                t.with_slice_f64(|td| {
                    sd.par_iter().zip(td.par_iter()).map(|(&p, &ti)| (p - ti).abs()).sum::<f64>()
                })
            }), None)
        };
        finish_loss(py, red, sum, n, per_elem)
    }

    /// Torch-style alias of `mae_loss`.
    #[pyo3(signature = (target, reduction = "mean"))]
    pub fn l1_loss(&self, py: Python<'_>, target: &Array, reduction: &str) -> PyResult<Py<PyAny>> {
        self.mae_loss(py, target, reduction)
    }

    /// Huber loss (smooth L1)
    #[pyo3(signature = (target, delta = 1.0, reduction = "mean"))]
    pub fn huber_loss(&self, py: Python<'_>, target: &Array, delta: f64, reduction: &str) -> PyResult<Py<PyAny>> {
        let red = Reduction::parse(reduction)?;
        let t = self.loss_target_arr(target)?;
        let n = self.len() as f64;
        let f = move |p: f64, ti: f64| {
            let e = (p - ti).abs();
            // PyTorch convention: 0.5*e^2/delta inside the quadratic region,
            // |e| - 0.5*delta outside.  (Keras scales the quadratic branch by
            // delta instead of dividing, which differs by a factor of delta.)
            if e <= delta { 0.5 * e * e / delta } else { e - 0.5 * delta }
        };
        let (sum, per_elem) = if red.is_none() {
            let v = self.with_slice_f64(|sd| {
                t.with_slice_f64(|td| {
                    sd.par_iter().zip(td.par_iter()).map(|(&p, &ti)| f(p, ti)).collect::<Vec<f64>>()
                })
            });
            (0.0, Some(Array::from_flat(v, self.shape.clone())))
        } else {
            (self.with_slice_f64(|sd| {
                t.with_slice_f64(|td| {
                    sd.par_iter().zip(td.par_iter()).map(|(&p, &ti)| f(p, ti)).sum::<f64>()
                })
            }), None)
        };
        finish_loss(py, red, sum, n, per_elem)
    }

    /// Torch-style alias of `huber_loss` (beta plays delta's role).
    #[pyo3(signature = (target, beta = 1.0, reduction = "mean"))]
    pub fn smooth_l1_loss(&self, py: Python<'_>, target: &Array, beta: f64, reduction: &str) -> PyResult<Py<PyAny>> {
        self.huber_loss(py, target, beta, reduction)
    }

    /// Binary cross-entropy (predictions must be probabilities)
    #[pyo3(signature = (target, reduction = "mean"))]
    pub fn binary_cross_entropy(&self, py: Python<'_>, target: &Array, reduction: &str) -> PyResult<Py<PyAny>> {
        let red = Reduction::parse(reduction)?;
        let t = self.loss_target_arr(target)?;
        let n = self.len() as f64;
        let eps = 1e-15;
        let (sum, per_elem) = if red.is_none() {
            let v = self.with_slice_f64(|sd| {
                t.with_slice_f64(|td| {
                    sd.par_iter().zip(td.par_iter()).map(|(&p, &ti)| {
                        let pc = p.clamp(eps, 1.0 - eps);
                        -(ti * pc.ln() + (1.0 - ti) * (1.0 - pc).ln())
                    }).collect::<Vec<f64>>()
                })
            });
            (0.0, Some(Array::from_flat(v, self.shape.clone())))
        } else {
            (self.with_slice_f64(|sd| {
                t.with_slice_f64(|td| {
                    sd.par_iter().zip(td.par_iter()).map(|(&p, &ti)| {
                        let pc = p.clamp(eps, 1.0 - eps);
                        -(ti * pc.ln() + (1.0 - ti) * (1.0 - pc).ln())
                    }).sum::<f64>()
                })
            }), None)
        };
        finish_loss(py, red, sum, n, per_elem)
    }

    /// Binary cross-entropy with logits (fused sigmoid — stable for any logits)
    #[pyo3(signature = (target, reduction = "mean"))]
    pub fn binary_cross_entropy_with_logits(&self, py: Python<'_>, target: &Array, reduction: &str) -> PyResult<Py<PyAny>> {
        let red = Reduction::parse(reduction)?;
        let t = self.loss_target_arr(target)?;
        let n = self.len() as f64;
        let f = |x: f64, y: f64| x.max(0.0) - x * y + (1.0 + (-x.abs()).exp()).ln();
        let (sum, per_elem) = if red.is_none() {
            let v = self.with_slice_f64(|sd| {
                t.with_slice_f64(|td| {
                    sd.par_iter().zip(td.par_iter()).map(|(&x, &y)| f(x, y)).collect::<Vec<f64>>()
                })
            });
            (0.0, Some(Array::from_flat(v, self.shape.clone())))
        } else {
            (self.with_slice_f64(|sd| {
                t.with_slice_f64(|td| {
                    sd.par_iter().zip(td.par_iter()).map(|(&x, &y)| f(x, y)).sum::<f64>()
                })
            }), None)
        };
        finish_loss(py, red, sum, n, per_elem)
    }

    /// Torch-style alias of `binary_cross_entropy_with_logits`.
    #[pyo3(signature = (target, reduction = "mean"))]
    pub fn bce_with_logits_loss(&self, py: Python<'_>, target: &Array, reduction: &str) -> PyResult<Py<PyAny>> {
        self.binary_cross_entropy_with_logits(py, target, reduction)
    }

    /// Compute the Cross-Entropy loss (raw logits input, torch-style).
    ///
    /// `target` is either integer class labels (one per row) or a matrix of
    /// soft probability targets with the same shape as the logits. For
    /// log-probability inputs use `nll_loss`.
    ///
    /// Examples:
    ///     >>> import rmath.array as ra
    ///     >>> logits = ra.Array([[-0.1, -2.3, -4.5]])
    ///     >>> logits.cross_entropy_loss([0])
    #[pyo3(signature = (target, reduction = "mean", ignore_index = -100, weight = None))]
    pub fn cross_entropy_loss(
        &self,
        py: Python<'_>,
        target: &Bound<'_, PyAny>,
        reduction: &str,
        ignore_index: i64,
        weight: Option<Vec<f64>>,
    ) -> PyResult<Py<PyAny>> {
        let red = Reduction::parse(reduction)?;
        match crate::array::ml::nn::normalize_cross_entropy_target(target, &self.shape)? {
            crate::array::ml::nn::CrossEntropyTarget::Labels(labels) => {
                let r = self.nrows();
                let c = self.ncols();
                if labels.len() != r {
                    return Err(pyo3::exceptions::PyValueError::new_err("labels len mismatch"));
                }
                if let Some(w) = &weight {
                    if w.len() != c {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "weight len must equal number of classes",
                        ));
                    }
                }
                for &label in &labels {
                    if label != ignore_index && (label < 0 || label as usize >= c) {
                        return Err(pyo3::exceptions::PyValueError::new_err("label out of range"));
                    }
                }
                let (row_losses, valid, weight_sum) = self.with_slice_f64(|data| {
                    let losses: Vec<f64> = (0..r).into_par_iter().map(|i| {
                        let label = labels[i];
                        if label == ignore_index {
                            0.0
                        } else {
                            let start = i * c;
                            let row = &data[start..start + c];
                            let row_max = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                            let log_sum_exp = row_max
                                + row.iter().map(|&x| (x - row_max).exp()).sum::<f64>().ln();
                            let class_weight = weight.as_ref().map_or(1.0, |w| w[label as usize]);
                            class_weight * (log_sum_exp - data[start + label as usize])
                        }
                    }).collect();
                    let valid = labels.iter().filter(|&&label| label != ignore_index).count();
                    let weight_sum = labels.iter()
                        .map(|&label| {
                            if label == ignore_index {
                                0.0
                            } else {
                                weight.as_ref().map_or(1.0, |w| w[label as usize])
                            }
                        })
                        .sum::<f64>();
                    (losses, valid, weight_sum)
                });
                let total: f64 = row_losses.iter().sum();
                let divisor = match red {
                    Reduction::Mean => {
                        if weight.is_some() { weight_sum.max(1e-300) } else { valid.max(1) as f64 }
                    }
                    _ => 1.0,
                };
                let none_out = red.is_none().then(|| Array::from_flat(row_losses, vec![r]));
                finish_loss(py, red, total, divisor, none_out)
            }
            crate::array::ml::nn::CrossEntropyTarget::Soft(target_array) => {
                if weight.is_some() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "weight is only supported with integer-label targets",
                    ));
                }
                let r = self.nrows();
                let c = self.ncols();
                let per_row: Vec<f64> = self.with_slice_f64(|data| {
                    target_array.with_slice_f64(|target_data| {
                        (0..r).into_par_iter().map(|i| {
                            let start = i * c;
                            let row = &data[start..start + c];
                            let row_max = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                            let log_sum_exp = row_max
                                + row.iter().map(|&x| (x - row_max).exp()).sum::<f64>().ln();
                            let mut loss = 0.0;
                            for j in 0..c {
                                let probability = target_data[start + j];
                                if probability != 0.0 {
                                    loss += probability * (log_sum_exp - data[start + j]);
                                }
                            }
                            loss
                        }).collect()
                    })
                });
                let total: f64 = per_row.iter().sum();
                let divisor = if r == 0 { 1.0 } else { r as f64 };
                let none_out = red.is_none().then(|| Array::from_flat(per_row, vec![r]));
                finish_loss(py, red, total, divisor, none_out)
            }
        }
    }

    /// Negative log-likelihood on log-probabilities; `labels` are class
    /// indices, one per row.
    #[pyo3(signature = (labels, ignore_index = -100, weight = None, reduction = "mean"))]
    pub fn nll_loss(
        &self,
        py: Python<'_>,
        labels: Vec<i64>,
        ignore_index: i64,
        weight: Option<Vec<f64>>,
        reduction: &str,
    ) -> PyResult<Py<PyAny>> {
        let red = Reduction::parse(reduction)?;
        let r = self.nrows();
        let c = self.ncols();
        if labels.len() != r {
            return Err(pyo3::exceptions::PyValueError::new_err("labels len mismatch"));
        }
        if let Some(w) = &weight {
            if w.len() != c {
                return Err(pyo3::exceptions::PyValueError::new_err("weight len must equal number of classes"));
            }
        }
        for &l in &labels {
            if l != ignore_index && (l < 0 || l as usize >= c) {
                return Err(pyo3::exceptions::PyValueError::new_err("label out of range"));
            }
        }
        let row_losses: Vec<f64> = self.with_slice_f64(|d| {
            (0..r).into_par_iter().map(|i| {
                let lbl = labels[i];
                if lbl == ignore_index {
                    0.0
                } else {
                    let w = weight.as_ref().map_or(1.0, |wv| wv[lbl as usize]);
                    -w * d[i * c + lbl as usize]
                }
            }).collect()
        });
        let total: f64 = row_losses.iter().sum();
        let wsum: f64 = labels.iter()
            .map(|&l| if l == ignore_index { 0.0 } else { weight.as_ref().map_or(1.0, |wv| wv[l as usize]) })
            .sum();
        let divisor = match red {
            Reduction::Mean => {
                if weight.is_some() { wsum.max(1e-300) } else { labels.iter().filter(|&&l| l != ignore_index).count().max(1) as f64 }
            }
            _ => 1.0,
        };
        let none_out = red.is_none().then(|| Array::from_flat(row_losses, vec![r]));
        finish_loss(py, red, total, divisor, none_out)
    }

    /// Kullback–Leibler divergence. `self` holds log-probs of q; `target`
    /// holds probs of p. element = p * (log p - log q).
    #[pyo3(signature = (target, reduction = "batchmean"))]
    pub fn kl_div(&self, py: Python<'_>, target: &Array, reduction: &str) -> PyResult<Py<PyAny>> {
        let divisor = match reduction {
            "none" | "sum" => 1.0,
            "mean" => self.len() as f64,
            "batchmean" => {
                let b = if self.ndim() >= 2 { self.nrows() } else { self.len() };
                b as f64
            }
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "reduction must be 'none', 'mean', 'sum', or 'batchmean'",
                ))
            }
        };
        let red = match reduction {
            "none" => Reduction::None_,
            "sum" => Reduction::Sum,
            _ => Reduction::Mean,
        };
        let none_out = reduction == "none";
        let t = self.loss_target_arr(target)?;
        let (total, per_elem) = if none_out {
            let v = self.with_slice_f64(|sd| {
                t.with_slice_f64(|td| {
                    sd.par_iter().zip(td.par_iter()).map(|(&xi, &pi)| {
                        if pi == 0.0 { 0.0 } else { pi * (pi.ln() - xi) }
                    }).collect::<Vec<f64>>()
                })
            });
            (0.0, Some(Array::from_flat(v, self.shape.clone())))
        } else {
            (self.with_slice_f64(|sd| {
                t.with_slice_f64(|td| {
                    sd.par_iter().zip(td.par_iter()).map(|(&xi, &pi)| {
                        if pi == 0.0 { 0.0 } else { pi * (pi.ln() - xi) }
                    }).sum::<f64>()
                })
            }), None)
        };
        finish_loss(py, red, total, divisor, per_elem)
    }

    /// Broadcast a loss target to this array's shape (cheap Arc clone if
    /// shapes already match).
    fn loss_target_arr(&self, target: &Array) -> PyResult<Array> {
        if self.shape == target.shape {
            Ok(target.clone())
        } else {
            target.broadcast_to(self.shape.clone())
        }
    }

    // ── Normalization ─────────────────────────────────────────────────────

    /// Batch normalization (inference mode): (x - mu) / sigma * gamma + beta
    pub fn batch_norm(&self, mu: &Vector, sigma: &Vector, gamma: &Vector, beta: &Vector) -> PyResult<Self> {
        let c = *self.shape.last().unwrap_or(&1);
        if mu.len_internal() != c || sigma.len_internal() != c
            || gamma.len_internal() != c || beta.len_internal() != c {
            return Err(pyo3::exceptions::PyValueError::new_err("Param dim mismatch"));
        }
        let r = if c > 0 { self.len() / c } else { 0 };
        let mut scale = vec![0.0; c];
        let mut bias = vec![0.0; c];
        mu.with_slice(|ms| {
            sigma.with_slice(|ss| {
                gamma.with_slice(|gs| {
                    beta.with_slice(|bs| {
                        for j in 0..c {
                            let s = gs[j] / (ss[j] + 1e-15);
                            scale[j] = s;
                            bias[j] = bs[j] - ms[j] * s;
                        }
                    })
                })
            })
        });

        let mut out = vec![0.0; r * c];
        if c > 0 {
            self.with_slice_f64(|d| {
                out.par_chunks_exact_mut(c)
                    .zip(d.par_chunks_exact(c))
                    .for_each(|(out_row, in_row)| {
                        for j in 0..c {
                            out_row[j] = in_row[j] * scale[j] + bias[j];
                        }
                    });
            });
        }
        let res = Self::from_flat(out, self.shape.clone());
        if self.is_f32() { Ok(res.to_f32().unwrap()) } else { Ok(res) }
    }

    /// Layer normalization (normalize each row independently)
    pub fn layer_norm(&self, eps: f64) -> Self {
        let c = *self.shape.last().unwrap_or(&1);
        let r = if c > 0 { self.len() / c } else { 0 };
        let mut out = vec![0.0; r * c];
        if c > 0 {
            let inv_c = 1.0 / c as f64;
            self.with_slice_f64(|d| {
                out.par_chunks_exact_mut(c)
                    .zip(d.par_chunks_exact(c))
                    .for_each(|(out_row, in_row)| {
                        let mu: f64 = in_row.iter().sum::<f64>() * inv_c;
                        let var: f64 = in_row.iter().map(|&x| {
                            let diff = x - mu;
                            diff * diff
                        }).sum::<f64>() * inv_c;
                        let inv_std = 1.0 / (var + eps).sqrt();
                        for (o, &x) in out_row.iter_mut().zip(in_row.iter()) {
                            *o = (x - mu) * inv_std;
                        }
                    });
            });
        }
        let res = Self::from_flat(out, self.shape.clone());
        if self.is_f32() { res.to_f32().unwrap() } else { res }
    }

    // ── Dropout ───────────────────────────────────────────────────────────

    /// Apply dropout during training.
    ///
    /// Zeroes out elements with probability `p` and scales remaining elements by `1/(1-p)`.
    pub fn dropout(&self, p: f64) -> PyResult<Self> {
        if !(0.0..1.0).contains(&p) {
            return Err(pyo3::exceptions::PyValueError::new_err("p must be in [0,1)"));
        }
        use rand::Rng;
        let scale = 1.0 / (1.0 - p);
        if let Some(seed) = crate::rng::next_global_seed() {
            let u = crate::rng::fill_f64(self.len(), &crate::rng::Dist::Uniform01, Some(seed));
            return Ok(if self.is_f32() {
                let data = self.to_vec_f32().into_iter().zip(u)
                    .map(|(x, u)| if u > p { x * scale as f32 } else { 0.0 })
                    .collect();
                Self::from_flat_f32(data, self.shape.clone())
            } else {
                let data = self.to_vec_f64().into_iter().zip(u)
                    .map(|(x, u)| if u > p { x * scale } else { 0.0 })
                    .collect();
                Self::from_flat(data, self.shape.clone())
            });
        }
        if self.is_f32() {
            let data: Vec<f32> = self.to_vec_f32().into_par_iter()
                .map_init(rand::thread_rng, |rng, x| if rng.r#gen::<f32>() > p as f32 { x * scale as f32 } else { 0.0 })
                .collect();
            Ok(Self::from_flat_f32(data, self.shape.clone()))
        } else {
            let data: Vec<f64> = self.to_vec_f64().into_par_iter()
                .map_init(rand::thread_rng, |rng, x| if rng.r#gen::<f64>() > p { x * scale } else { 0.0 })
                .collect();
            Ok(Self::from_flat(data, self.shape.clone()))
        }
    }

    // ── Padding ───────────────────────────────────────────────────────────

    /// Pad rows/cols with a constant value: (top, bottom, left, right)
    pub fn pad(&self, top: usize, bottom: usize, left: usize, right: usize, val: f64) -> Self {
        let (r, c) = (self.nrows(), self.ncols());
        let new_r = r + top + bottom;
        let new_c = c + left + right;
        let d = self.to_vec_f64();
        let mut out = vec![val; new_r * new_c];
        for i in 0..r {
            for j in 0..c {
                out[(i+top)*new_c + (j+left)] = d[i*c+j];
            }
        }
        let res = Self::from_flat(out, vec![new_r, new_c]);
        if self.is_f32() { res.to_f32().unwrap() } else { res }
    }

    // ── Pooling (over the last two axes) ────────────────────────────────

    /// Perform 2D Max Pooling over the last two axes, stride = kernel_size.
    /// Leading axes are kept, so NCHW input gives (N, C, H/k, W/k).
    ///
    /// Args:
    ///     kernel_size: Size of the square pooling window.
    pub fn max_pool2d(&self, kernel_size: usize) -> PyResult<Self> {
        self.pool2d(kernel_size, "max_pool2d", f64::NEG_INFINITY, |m, v| if v > m { v } else { m }, |m| m)
    }

    /// Average pooling over the last two axes with a kernel_size × kernel_size
    /// window, stride = kernel_size. Leading axes are kept (NCHW supported).
    pub fn avg_pool2d(&self, kernel_size: usize) -> PyResult<Self> {
        let area = (kernel_size * kernel_size) as f64;
        self.pool2d(kernel_size, "avg_pool2d", 0.0, |sum, v| sum + v, move |sum| sum / area)
    }

    // ── Gradient helpers ─────────────────────────────────────────────────

    /// MSE gradient w.r.t. predictions: 2(pred - target) / n
    pub fn mse_grad(&self, target: &Array) -> PyResult<Self> {
        if self.shape != target.shape {
            return Err(pyo3::exceptions::PyValueError::new_err("Shape mismatch"));
        }
        let n = self.len() as f64;
        let s_d = self.to_vec_f64();
        let t_d = target.to_vec_f64();
        let data: Vec<f64> = s_d.par_iter().zip(t_d.par_iter())
            .map(|(&p, &t)| 2.0 * (p - t) / n).collect();
        let res = Self::from_flat(data, self.shape.clone());
        if self.is_f32() { Ok(res.to_f32().unwrap()) } else { Ok(res) }
    }

    /// Softmax + cross-entropy combined gradient: softmax(x) - one_hot(labels)
    pub fn softmax_ce_grad(&self, labels: Vec<usize>) -> PyResult<Self> {
        let r = self.nrows();
        if labels.len() != r {
            return Err(pyo3::exceptions::PyValueError::new_err("labels len mismatch"));
        }
        let mut sm = self.softmax();
        sm.make_owned();
        let c = sm.ncols();
        match &mut sm.storage {
            crate::array::core::ArrayStorage::Inline(d, _) => {
                for (i, &lbl) in labels.iter().enumerate() { d[i*c+lbl] -= 1.0; }
            }
            crate::array::core::ArrayStorage::Heap(arc) => {
                let data = std::sync::Arc::get_mut(arc).unwrap();
                for (i, &lbl) in labels.iter().enumerate() { data[i*c+lbl] -= 1.0; }
            }
            crate::array::core::ArrayStorage::InlineF32(d, _) => {
                for (i, &lbl) in labels.iter().enumerate() { d[i*c+lbl] -= 1.0_f32; }
            }
            crate::array::core::ArrayStorage::HeapF32(arc) => {
                let data = std::sync::Arc::get_mut(arc).unwrap();
                for (i, &lbl) in labels.iter().enumerate() { data[i*c+lbl] -= 1.0_f32; }
            }
        }
        Ok(sm)
    }
}

// ── Functional API ───────────────────────────────────────────────────────────

/// Apply the rectified linear unit activation, `max(0, x)`, to an Array or Tensor.
#[pyfunction]
pub fn relu(a: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    let py = a.py();
    if let Ok(arr) = a.extract::<PyRef<Array>>() {
        Ok(arr.relu().into_pyobject(py)?.into_any().unbind())
    } else if let Ok(tensor) = a.extract::<PyRef<Tensor>>() {
        Ok(tensor.relu().into_pyobject(py)?.into_any().unbind())
    } else {
        Err(pyo3::exceptions::PyTypeError::new_err("Expected Array or Tensor"))
    }
}

/// Apply the logistic sigmoid activation to an Array or Tensor.
#[pyfunction]
pub fn sigmoid(a: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    let py = a.py();
    if let Ok(arr) = a.extract::<PyRef<Array>>() {
        Ok(arr.sigmoid().into_pyobject(py)?.into_any().unbind())
    } else if let Ok(tensor) = a.extract::<PyRef<Tensor>>() {
        Ok(tensor.sigmoid().into_pyobject(py)?.into_any().unbind())
    } else {
        Err(pyo3::exceptions::PyTypeError::new_err("Expected Array or Tensor"))
    }
}

/// Apply Leaky ReLU to an Array or Tensor. Negative values are scaled by `alpha` (default `0.01`).
#[pyfunction]
#[pyo3(signature = (a, alpha=0.01))]
pub fn leaky_relu(a: &Bound<'_, PyAny>, alpha: f64) -> PyResult<PyObject> {
    let py = a.py();
    if let Ok(arr) = a.extract::<PyRef<Array>>() {
        Ok(arr.leaky_relu(alpha).into_pyobject(py)?.into_any().unbind())
    } else if let Ok(tensor) = a.extract::<PyRef<Tensor>>() {
        Ok(tensor.leaky_relu(alpha).into_pyobject(py)?.into_any().unbind())
    } else {
        Err(pyo3::exceptions::PyTypeError::new_err("Expected Array or Tensor"))
    }
}

/// Apply the Gaussian Error Linear Unit (GELU) activation to an Array or Tensor.
#[pyfunction]
pub fn gelu(a: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    let py = a.py();
    if let Ok(arr) = a.extract::<PyRef<Array>>() {
        Ok(arr.gelu().into_pyobject(py)?.into_any().unbind())
    } else if let Ok(tensor) = a.extract::<PyRef<Tensor>>() {
        Ok(tensor.gelu().into_pyobject(py)?.into_any().unbind())
    } else {
        Err(pyo3::exceptions::PyTypeError::new_err("Expected Array or Tensor"))
    }
}

/// Apply softmax along the final dimension of an Array or Tensor, converting values to normalized probabilities.
#[pyfunction]
pub fn softmax(a: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    let py = a.py();
    if let Ok(arr) = a.extract::<PyRef<Array>>() {
        Ok(arr.softmax().into_pyobject(py)?.into_any().unbind())
    } else if let Ok(tensor) = a.extract::<PyRef<Tensor>>() {
        Ok(tensor.softmax(None)?.into_pyobject(py)?.into_any().unbind())
    } else {
        Err(pyo3::exceptions::PyTypeError::new_err("Expected Array or Tensor"))
    }
}

// ── Loss module functions (accept Array or Tensor) ─────────────────────
//
// Tensor path → differentiable scalar/per-element Tensor; Array path →
// float (mean/sum) or per-element Array (none).

/// Compute mean squared error between predictions and targets. `reduction` is `mean`, `sum`, or `none`.
#[pyfunction]
#[pyo3(signature = (a, target, reduction = "mean"))]
pub fn mse_loss(py: Python<'_>, a: &Bound<'_, PyAny>, target: &Bound<'_, PyAny>, reduction: &str) -> PyResult<Py<PyAny>> {
    if let Ok(t) = a.extract::<PyRef<Tensor>>() {
        return Ok(t.mse_loss(target, reduction)?.into_pyobject(py)?.into_any().unbind());
    }
    if let Ok(arr_a) = a.extract::<PyRef<Array>>() {
        if let Ok(arr_t) = target.extract::<PyRef<Array>>() {
            return arr_a.mse_loss(py, &arr_t, reduction);
        }
    }
    Err(pyo3::exceptions::PyTypeError::new_err("Expected Array or Tensor"))
}

/// Compute mean absolute error between predictions and targets. `reduction` is `mean`, `sum`, or `none`.
#[pyfunction]
#[pyo3(signature = (a, target, reduction = "mean"))]
pub fn mae_loss(py: Python<'_>, a: &Bound<'_, PyAny>, target: &Bound<'_, PyAny>, reduction: &str) -> PyResult<Py<PyAny>> {
    if let Ok(t) = a.extract::<PyRef<Tensor>>() {
        return Ok(t.mae_loss(target, reduction)?.into_pyobject(py)?.into_any().unbind());
    }
    if let Ok(arr_a) = a.extract::<PyRef<Array>>() {
        if let Ok(arr_t) = target.extract::<PyRef<Array>>() {
            return arr_a.mae_loss(py, &arr_t, reduction);
        }
    }
    Err(pyo3::exceptions::PyTypeError::new_err("Expected Array or Tensor"))
}

/// Compute mean absolute error. Alias of `mae_loss`; `reduction` is `mean`, `sum`, or `none`.
#[pyfunction]
#[pyo3(signature = (a, target, reduction = "mean"))]
pub fn l1_loss(py: Python<'_>, a: &Bound<'_, PyAny>, target: &Bound<'_, PyAny>, reduction: &str) -> PyResult<Py<PyAny>> {
    mae_loss(py, a, target, reduction)
}

/// Compute Huber loss between predictions and targets. `delta` sets the quadratic region; `reduction` is `mean`, `sum`, or `none`.
#[pyfunction]
#[pyo3(signature = (a, target, delta = 1.0, reduction = "mean"))]
pub fn huber_loss(py: Python<'_>, a: &Bound<'_, PyAny>, target: &Bound<'_, PyAny>, delta: f64, reduction: &str) -> PyResult<Py<PyAny>> {
    if let Ok(t) = a.extract::<PyRef<Tensor>>() {
        return Ok(t.huber_loss(target, delta, reduction)?.into_pyobject(py)?.into_any().unbind());
    }
    if let Ok(arr_a) = a.extract::<PyRef<Array>>() {
        if let Ok(arr_t) = target.extract::<PyRef<Array>>() {
            return arr_a.huber_loss(py, &arr_t, delta, reduction);
        }
    }
    Err(pyo3::exceptions::PyTypeError::new_err("Expected Array or Tensor"))
}

/// Compute Smooth L1 loss. Alias of `huber_loss`; `beta` sets the transition point and `reduction` is `mean`, `sum`, or `none`.
#[pyfunction]
#[pyo3(signature = (a, target, beta = 1.0, reduction = "mean"))]
pub fn smooth_l1_loss(py: Python<'_>, a: &Bound<'_, PyAny>, target: &Bound<'_, PyAny>, beta: f64, reduction: &str) -> PyResult<Py<PyAny>> {
    huber_loss(py, a, target, beta, reduction)
}

/// Compute binary cross-entropy from probability predictions, not logits. `a` and `target` must be compatible Arrays or Tensors; `reduction` is `mean`, `sum`, or `none`.
#[pyfunction]
#[pyo3(signature = (a, target, reduction = "mean"))]
pub fn binary_cross_entropy(py: Python<'_>, a: &Bound<'_, PyAny>, target: &Bound<'_, PyAny>, reduction: &str) -> PyResult<Py<PyAny>> {
    if let Ok(t) = a.extract::<PyRef<Tensor>>() {
        return Ok(t.binary_cross_entropy(target, reduction)?.into_pyobject(py)?.into_any().unbind());
    }
    if let Ok(arr_a) = a.extract::<PyRef<Array>>() {
        if let Ok(arr_t) = target.extract::<PyRef<Array>>() {
            return arr_a.binary_cross_entropy(py, &arr_t, reduction);
        }
    }
    Err(pyo3::exceptions::PyTypeError::new_err("Expected Array or Tensor"))
}

/// Compute numerically stable binary cross-entropy from logits. This is an alias of `bce_with_logits_loss`.
#[pyfunction]
#[pyo3(signature = (a, target, reduction = "mean"))]
pub fn binary_cross_entropy_with_logits(py: Python<'_>, a: &Bound<'_, PyAny>, target: &Bound<'_, PyAny>, reduction: &str) -> PyResult<Py<PyAny>> {
    if let Ok(t) = a.extract::<PyRef<Tensor>>() {
        return Ok(t.binary_cross_entropy_with_logits(target, reduction)?.into_pyobject(py)?.into_any().unbind());
    }
    if let Ok(arr_a) = a.extract::<PyRef<Array>>() {
        if let Ok(arr_t) = target.extract::<PyRef<Array>>() {
            return arr_a.binary_cross_entropy_with_logits(py, &arr_t, reduction);
        }
    }
    Err(pyo3::exceptions::PyTypeError::new_err("Expected Array or Tensor"))
}

/// Compute numerically stable binary cross-entropy from logits. `a` and `target` must be compatible Arrays or Tensors; `reduction` is `mean`, `sum`, or `none`.
#[pyfunction]
#[pyo3(signature = (a, target, reduction = "mean"))]
pub fn bce_with_logits_loss(py: Python<'_>, a: &Bound<'_, PyAny>, target: &Bound<'_, PyAny>, reduction: &str) -> PyResult<Py<PyAny>> {
    binary_cross_entropy_with_logits(py, a, target, reduction)
}

/// Compute multiclass cross-entropy from logits and integer class labels. Supports `mean`, `sum`, or `none` reduction, `ignore_index`, and optional class weights.
#[pyfunction]
#[pyo3(signature = (a, target, reduction = "mean", ignore_index = -100, weight = None))]
pub fn cross_entropy_loss(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    reduction: &str,
    ignore_index: i64,
    weight: Option<Vec<f64>>,
) -> PyResult<Py<PyAny>> {
    if let Ok(t) = a.extract::<PyRef<Tensor>>() {
        return Ok(t.cross_entropy_loss(target, reduction, ignore_index, weight)?
            .into_pyobject(py)?.into_any().unbind());
    }
    if let Ok(arr) = a.extract::<PyRef<Array>>() {
        return arr.cross_entropy_loss(py, target, reduction, ignore_index, weight);
    }
    Err(pyo3::exceptions::PyTypeError::new_err("Expected Array or Tensor"))
}

/// Compute negative log-likelihood from log-probabilities and integer class labels. Supports `ignore_index`, optional class weights, and `mean`, `sum`, or `none` reduction.
#[pyfunction]
#[pyo3(signature = (a, labels, ignore_index = -100, weight = None, reduction = "mean"))]
pub fn nll_loss(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    labels: Vec<i64>,
    ignore_index: i64,
    weight: Option<Vec<f64>>,
    reduction: &str,
) -> PyResult<Py<PyAny>> {
    if let Ok(t) = a.extract::<PyRef<Tensor>>() {
        return Ok(t.nll_loss(labels, ignore_index, weight, reduction)?
            .into_pyobject(py)?.into_any().unbind());
    }
    if let Ok(arr) = a.extract::<PyRef<Array>>() {
        return arr.nll_loss(py, labels, ignore_index, weight, reduction);
    }
    Err(pyo3::exceptions::PyTypeError::new_err("Expected Array or Tensor"))
}

/// Compute Kullback-Leibler divergence from log-probabilities `a` and target probabilities. Supports `none`, `sum`, `mean`, and `batchmean` reductions.
#[pyfunction]
#[pyo3(signature = (a, target, reduction = "batchmean"))]
pub fn kl_div(py: Python<'_>, a: &Bound<'_, PyAny>, target: &Bound<'_, PyAny>, reduction: &str) -> PyResult<Py<PyAny>> {
    if let Ok(t) = a.extract::<PyRef<Tensor>>() {
        return Ok(t.kl_div(target, reduction)?.into_pyobject(py)?.into_any().unbind());
    }
    if let Ok(arr_a) = a.extract::<PyRef<Array>>() {
        if let Ok(arr_t) = target.extract::<PyRef<Array>>() {
            return arr_a.kl_div(py, &arr_t, reduction);
        }
    }
    Err(pyo3::exceptions::PyTypeError::new_err("Expected Array or Tensor"))
}

/// Apply inference-mode batch normalization to an Array. `mu`, `sigma`, `gamma`, and `beta` are feature vectors matching the final dimension.
#[pyfunction]
pub fn batch_norm(a: &Array, mu: &Vector, sigma: &Vector, gamma: &Vector, beta: &Vector) -> PyResult<Array> {
    a.batch_norm(mu, sigma, gamma, beta)
}

/// Normalize each row of an Array independently along its final dimension. `eps` is the stabilizing term added to the variance.
#[pyfunction]
#[pyo3(signature = (a, eps=1e-5))]
pub fn layer_norm(a: &Array, eps: f64) -> Array { a.layer_norm(eps) }

/// Apply inverted dropout during training, zeroing elements with probability `p` and scaling retained values by `1 / (1 - p)`. Requires `0 <= p < 1`.
#[pyfunction]
pub fn dropout(a: &Array, p: f64) -> PyResult<Array> { a.dropout(p) }

impl Array {
    /// Reduce each `k` x `k` window of the last two axes, keeping the leading
    /// axes. Reads the input in its own dtype and allocates only the output.
    fn pool2d(
        &self,
        k: usize,
        name: &str,
        init: f64,
        step: impl Fn(f64, f64) -> f64 + Sync + Send,
        finish: impl Fn(f64) -> f64 + Sync + Send,
    ) -> PyResult<Self> {
        let err = |msg: String| Err(pyo3::exceptions::PyValueError::new_err(msg));
        let ndim = self.shape.len();
        if ndim < 2 {
            return err(format!("{name} needs at least 2 dimensions, got {ndim}"));
        }
        let (h, w) = (self.shape[ndim - 2], self.shape[ndim - 1]);
        if k == 0 || h % k != 0 || w % k != 0 {
            return err(format!(
                "{name} pools the last two axes: ({h}, {w}) is not divisible by kernel_size {k}"
            ));
        }
        let mut shape = self.shape.clone();
        shape[ndim - 2] = h / k;
        shape[ndim - 1] = w / k;

        let contig = self.to_contiguous();
        Ok(if contig.is_f32() {
            let out = pool_windows(contig.data_f32(), &shape, (h, w), k, init, step, |a| finish(a) as f32);
            Self::from_flat_f32(out, shape)
        } else {
            let out = pool_windows(contig.data(), &shape, (h, w), k, init, step, finish);
            Self::from_flat(out, shape)
        })
    }

    /// Apply a per-row gradient rule, rows being the last dimension (a 1-D array
    /// is one row). `prepare` reduces a row and returns the element-wise rule.
    /// f64 inputs are borrowed, so the output is the only allocation.
    fn map_grad_rows<P, F>(&self, grad: &Self, prepare: P) -> Self
    where
        P: Fn(&[f64], &[f64], bool) -> F + Sync,
        F: Fn(f64, f64) -> f64 + Sync + Send,
    {
        let threshold = crate::vector::kernels::PAR_THRESHOLD;
        let c = self.shape.last().copied().unwrap_or(1).max(1);
        let a = self.flat_f64();
        let g = grad.flat_f64();
        let mut out = vec![0.0; a.len()];
        // A long row is split across threads; short rows are split between threads.
        let split_row = c >= threshold;
        let row = |o: &mut [f64], a: &[f64], g: &[f64]| {
            let rule = prepare(a, g, split_row);
            if split_row {
                o.par_iter_mut()
                    .zip(a.par_iter().zip(g.par_iter()))
                    .for_each(|(o, (&x, &y))| *o = rule(x, y));
            } else {
                for (o, (&x, &y)) in o.iter_mut().zip(a.iter().zip(g)) {
                    *o = rule(x, y);
                }
            }
        };
        if !split_row && out.len() >= threshold {
            out.par_chunks_mut(c)
                .zip(a.par_chunks(c).zip(g.par_chunks(c)))
                .with_min_len((threshold / c).max(1))
                .for_each(|(o, (a, g))| row(o, a, g));
        } else {
            for ((o, a), g) in out.chunks_mut(c).zip(a.chunks(c)).zip(g.chunks(c)) {
                row(o, a, g);
            }
        }
        Self::from_flat(out, self.shape.clone())
    }
}

/// Kernel behind `max_pool2d` / `avg_pool2d`; `shape` is the output shape.
fn pool_windows<T, O>(
    data: &[T],
    shape: &[usize],
    (h, w): (usize, usize),
    k: usize,
    init: f64,
    step: impl Fn(f64, f64) -> f64 + Sync + Send,
    finish: impl Fn(f64) -> O + Sync + Send,
) -> Vec<O>
where
    T: Copy + Into<f64> + Sync,
    O: Clone + Default + Send,
{
    let (out_h, out_w) = (shape[shape.len() - 2], shape[shape.len() - 1]);
    let mut out = vec![O::default(); shape.iter().product()];
    if out.is_empty() {
        return out;
    }
    let row = |(i, out_row): (usize, &mut [O])| {
        let base = (i / out_h) * h * w + (i % out_h) * k * w;
        for (j, o) in out_row.iter_mut().enumerate() {
            let mut acc = init;
            for ki in 0..k {
                for &v in &data[base + ki * w + j * k..][..k] {
                    acc = step(acc, v.into());
                }
            }
            *o = finish(acc);
        }
    };
    let threshold = crate::vector::kernels::PAR_THRESHOLD;
    if data.len() >= threshold {
        out.par_chunks_mut(out_w)
            .enumerate()
            .with_min_len((threshold / (w * k)).max(1))
            .for_each(row);
    } else {
        out.chunks_mut(out_w).enumerate().for_each(row);
    }
    out
}
