use pyo3::prelude::*;
use crate::array::core::Array;
use crate::array::autograd::Tensor;
use crate::vector::kernels::fast_exp;
use crate::vector::Vector;
use rayon::prelude::*;
use rand::{Rng, SeedableRng};

pub fn register_nn(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.setattr(
        "__doc__",
        "rmath.nn — Neural Network building blocks.\n\n\
        Provides high-performance, SIMD-accelerated activation functions, \
        loss functions, normalization layers, and weight initializers.\n\n\
        Activations: relu, sigmoid, leaky_relu, gelu, softmax\n\
        Loss: mse_loss, cross_entropy_loss\n\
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
    m.add_function(wrap_pyfunction!(cross_entropy_loss, m)?)?;
    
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
    let data = match seed {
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
    let data = match seed {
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
    let data = match seed {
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
pub fn he_normal(shape: Vec<usize>, seed: Option<u64>) -> Array {
    let (fan_in, _) = get_fan_in_out(&shape);
    let std = (2.0 / fan_in as f64).sqrt();
    let n: usize = shape.iter().product();
    let data = match seed {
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

    /// Softmax Jacobian-vector product: grad - sum(grad * softmax, dim=-1) * softmax
    pub fn softmax_jvp(&self, grad: &Self) -> Self {
        let (r, c) = (self.nrows(), self.ncols());
        let sm = self.to_vec_f64();
        let g = grad.to_vec_f64();
        let out: Vec<f64> = (0..r).into_par_iter().map(|i| {
            let row_sm = &sm[i*c..(i+1)*c];
            let row_g = &g[i*c..(i+1)*c];
            let dot: f64 = row_sm.iter().zip(row_g.iter()).map(|(s, gi)| s * gi).sum();
            row_sm.iter().zip(row_g.iter()).map(|(s, gi)| s * (gi - dot)).collect::<Vec<f64>>()
        }).flatten().collect();
        Self::from_flat(out, vec![r, c])
    }

    /// Derivative of log_softmax: grad - exp(log_softmax) * sum(grad, dim=-1)
    pub fn log_softmax_deriv(&self, grad: &Self) -> Self {
        let (r, c) = (self.nrows(), self.ncols());
        let ls = self.to_vec_f64();
        let g = grad.to_vec_f64();
        let out: Vec<f64> = (0..r).into_par_iter().map(|i| {
            let row_ls = &ls[i*c..(i+1)*c];
            let row_g = &g[i*c..(i+1)*c];
            let sum_g: f64 = row_g.iter().sum();
            row_ls.iter().zip(row_g.iter()).map(|(l, gi)| gi - l.exp() * sum_g).collect::<Vec<f64>>()
        }).flatten().collect();
        Self::from_flat(out, vec![r, c])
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

    /// Compute the Mean Squared Error (MSE) loss between this array and Target.
    pub fn mse_loss(&self, target: &Array) -> PyResult<f64> {
        if self.shape != target.shape {
            return Err(pyo3::exceptions::PyValueError::new_err("Shape mismatch"));
        }
        if !self.is_f32() && self.is_contiguous() && target.is_contiguous() {
            let s_d = self.data();
            let t_d = target.data();
            return Ok(crate::vector::simd_trig::mse_loss_batch(&s_d, &t_d));
        }
        let n = self.len() as f64;
        let loss = self.with_slice_f64(|s_d| {
            target.with_slice_f64(|t_d| {
                s_d.par_iter().zip(t_d.par_iter())
                    .map(|(&p, &t)| {
                        let diff = p - t;
                        diff * diff
                    }).sum::<f64>() / n
            })
        });
        Ok(loss)
    }

    /// Mean Absolute Error
    pub fn mae_loss(&self, target: &Array) -> PyResult<f64> {
        if self.shape != target.shape {
            return Err(pyo3::exceptions::PyValueError::new_err("Shape mismatch"));
        }
        let n = self.len() as f64;
        let loss = self.with_slice_f64(|s_d| {
            target.with_slice_f64(|t_d| {
                s_d.par_iter().zip(t_d.par_iter())
                    .map(|(&p, &t)| (p - t).abs()).sum::<f64>() / n
            })
        });
        Ok(loss)
    }

    /// Huber loss (smooth L1)
    pub fn huber_loss(&self, target: &Array, delta: f64) -> PyResult<f64> {
        if self.shape != target.shape {
            return Err(pyo3::exceptions::PyValueError::new_err("Shape mismatch"));
        }
        let n = self.len() as f64;
        let loss = self.with_slice_f64(|s_d| {
            target.with_slice_f64(|t_d| {
                s_d.par_iter().zip(t_d.par_iter()).map(|(&p, &t)| {
                    let e = (p - t).abs();
                    if e <= delta { 0.5 * e * e } else { delta * (e - 0.5 * delta) }
                }).sum::<f64>() / n
            })
        });
        Ok(loss)
    }

    /// Binary cross-entropy (predictions must be probabilities)
    pub fn binary_cross_entropy(&self, target: &Array) -> PyResult<f64> {
        if self.shape != target.shape {
            return Err(pyo3::exceptions::PyValueError::new_err("Shape mismatch"));
        }
        let eps = 1e-15;
        let n = self.len() as f64;
        let loss = self.with_slice_f64(|s_d| {
            target.with_slice_f64(|t_d| {
                s_d.par_iter().zip(t_d.par_iter()).map(|(&p, &t)| {
                    let p = p.clamp(eps, 1.0 - eps);
                    -(t * p.ln() + (1.0 - t) * (1.0 - p).ln())
                }).sum::<f64>() / n
            })
        });
        Ok(loss)
    }

    /// Compute the Cross-Entropy loss.
    ///
    /// Requires that this array contains log-probabilities (e.g., from `log_softmax`).
    /// Labels should be a list of integer class indices.
    ///
    /// Examples:
    ///     >>> import rmath.array as ra
    ///     >>> log_probs = ra.Array([[-0.1, -2.3, -4.5]])
    ///     >>> log_probs.cross_entropy_loss([0])
    ///     0.1
    pub fn cross_entropy_loss(&self, labels: Vec<usize>) -> PyResult<f64> {
        let r = self.nrows();
        if labels.len() != r {
            return Err(pyo3::exceptions::PyValueError::new_err("labels len mismatch"));
        }
        let c = self.ncols();
        let loss: f64 = self.with_slice_f64(|d| {
            labels.iter().enumerate()
                .map(|(i, &lbl)| -d[i*c + lbl]).sum::<f64>() / r as f64
        });
        Ok(loss)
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

    // ── Pooling (for 2-D feature maps) ────────────────────────────────────

    /// Perform 2D Max Pooling.
    ///
    /// Args:
    ///     kernel_size: Size of the square pooling window.
    pub fn max_pool2d(&self, kernel_size: usize) -> PyResult<Self> {
        let (r, c) = (self.nrows(), self.ncols());
        if r % kernel_size != 0 || c % kernel_size != 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "rows and cols must be divisible by kernel_size"));
        }
        let out_r = r / kernel_size;
        let out_c = c / kernel_size;
        let d = self.to_vec_f64();
        let out: Vec<f64> = (0..out_r).into_par_iter().map(|oi| {
            let mut row = Vec::with_capacity(out_c);
            for oj in 0..out_c {
                let mut m = f64::NEG_INFINITY;
                for ki in 0..kernel_size { for kj in 0..kernel_size {
                    let v = d[(oi*kernel_size+ki)*c + (oj*kernel_size+kj)];
                    if v > m { m = v; }
                }}
                row.push(m);
            }
            row
        }).flatten().collect();
        let res = Self::from_flat(out, vec![out_r, out_c]);
        if self.is_f32() { Ok(res.to_f32().unwrap()) } else { Ok(res) }
    }

    /// Average pooling with kernel_size × kernel_size, stride = kernel_size
    pub fn avg_pool2d(&self, kernel_size: usize) -> PyResult<Self> {
        let (r, c) = (self.nrows(), self.ncols());
        if r % kernel_size != 0 || c % kernel_size != 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "rows and cols must be divisible by kernel_size"));
        }
        let out_r = r / kernel_size;
        let out_c = c / kernel_size;
        let k2 = (kernel_size * kernel_size) as f64;
        let d = self.to_vec_f64();
        let out: Vec<f64> = (0..out_r).into_par_iter().map(|oi| {
            let mut row = Vec::with_capacity(out_c);
            for oj in 0..out_c {
                let mut s = 0.0;
                for ki in 0..kernel_size { for kj in 0..kernel_size {
                    s += d[(oi*kernel_size+ki)*c + (oj*kernel_size+kj)];
                }}
                row.push(s / k2);
            }
            row
        }).flatten().collect();
        let res = Self::from_flat(out, vec![out_r, out_c]);
        if self.is_f32() { Ok(res.to_f32().unwrap()) } else { Ok(res) }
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

#[pyfunction]
pub fn mse_loss(a: &Bound<'_, PyAny>, target: &Bound<'_, PyAny>) -> PyResult<f64> {
    if let Ok(arr_a) = a.extract::<PyRef<Array>>() {
        if let Ok(arr_t) = target.extract::<PyRef<Array>>() {
            return arr_a.mse_loss(&arr_t);
        }
    }
    Err(pyo3::exceptions::PyTypeError::new_err("Expected Array or Tensor"))
}

#[pyfunction]
pub fn cross_entropy_loss(a: &Bound<'_, PyAny>, labels: Vec<usize>) -> PyResult<f64> {
    if let Ok(arr) = a.extract::<PyRef<Array>>() {
        return arr.cross_entropy_loss(labels);
    }
    Err(pyo3::exceptions::PyTypeError::new_err("Expected Array or Tensor"))
}

#[pyfunction]
pub fn batch_norm(a: &Array, mu: &Vector, sigma: &Vector, gamma: &Vector, beta: &Vector) -> PyResult<Array> {
    a.batch_norm(mu, sigma, gamma, beta)
}

#[pyfunction]
#[pyo3(signature = (a, eps=1e-5))]
pub fn layer_norm(a: &Array, eps: f64) -> Array { a.layer_norm(eps) }

#[pyfunction]
pub fn dropout(a: &Array, p: f64) -> PyResult<Array> { a.dropout(p) }