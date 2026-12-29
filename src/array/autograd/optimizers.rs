use pyo3::prelude::*;
use rayon::prelude::*;
use super::tensor::Tensor;
use crate::array::core::Array;

/// Register optimizers into an `optim` submodule.
pub fn register_optim(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.setattr("__doc__", "rmath.nn.optim — Optimizers (SGD, Adam, AdamW), learning-rate schedulers and gradient clipping.")?;
    m.add_class::<SGD>()?;
    m.add_class::<Adam>()?;
    m.add_class::<AdamW>()?;
    m.add_class::<StepLR>()?;
    m.add_class::<ExponentialLR>()?;
    m.add_class::<CosineAnnealingLR>()?;
    m.add_function(wrap_pyfunction!(clip_grad_norm_, m)?)?;
    m.add_function(wrap_pyfunction!(clip_grad_value_, m)?)?;
    Ok(())
}

/// Stochastic Gradient Descent (SGD) optimizer.
///
/// Supports momentum, Nesterov momentum and L2 weight decay (PyTorch semantics).
/// `lr` can be read and assigned at any time, which is what the learning-rate
/// schedulers do.
///
/// Example:
///     >>> optimizer = ra.SGD(model.parameters(), lr=0.01, momentum=0.9)
///     >>> optimizer.step()
#[pyclass(module = "rmath.array")]
pub struct SGD {
    pub params: Vec<Tensor>,
    #[pyo3(get, set)]
    pub lr: f64,
    #[pyo3(get, set)]
    pub momentum: f64,
    #[pyo3(get, set)]
    pub weight_decay: f64,
    #[pyo3(get, set)]
    pub nesterov: bool,
    pub velocities: Vec<Option<Array>>,
}

fn check_lr(lr: f64) -> PyResult<()> {
    if !(lr >= 0.0 && lr.is_finite()) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "lr must be a finite number >= 0, got {}", lr
        )));
    }
    Ok(())
}

#[pymethods]
impl SGD {
    #[new]
    #[pyo3(signature = (params, lr, momentum = 0.0, weight_decay = 0.0, nesterov = false))]
    pub fn new(params: Vec<Tensor>, lr: f64, momentum: f64, weight_decay: f64, nesterov: bool) -> PyResult<Self> {
        if nesterov && momentum <= 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Nesterov momentum requires a momentum greater than zero",
            ));
        }
        check_lr(lr)?;
        let n = params.len();
        Ok(SGD { params, lr, momentum, weight_decay, nesterov, velocities: vec![None; n] })
    }

    pub fn step(&mut self) -> PyResult<()> {
        let lr = self.lr;
        let momentum = self.momentum;
        let wd = self.weight_decay;
        let nesterov = self.nesterov;

        for i in 0..self.params.len() {
            let param = &mut self.params[i];
            let grad_opt = param.grad();
            if let Some(grad) = grad_opt {
                let mut p_lock = param.data_ptr.write().unwrap();
                param.bump_version();
                let is_f32 = p_lock.is_f32();
                if is_f32 {
                    let g_data = grad.to_vec_f32();
                    let p_data = p_lock.storage_slice_mut_f32();
                    let lr_f32 = lr as f32;
                    let mom_f32 = momentum as f32;
                    let wd_f32 = wd as f32;

                    if momentum > 0.0 {
                        if self.velocities[i].is_none() {
                            self.velocities[i] = Some(Array::zeros_internal_f32(&grad.shape));
                        }
                        let v_arr = self.velocities[i].as_mut().unwrap();
                        let v_data = v_arr.storage_slice_mut_f32();

                        p_data.par_iter_mut().zip(v_data.par_iter_mut()).zip(g_data.par_iter()).for_each(|((p, v), &g)| {
                            let g = g + wd_f32 * *p;
                            *v = mom_f32 * (*v) + g;
                            let step = if nesterov { g + mom_f32 * (*v) } else { *v };
                            *p -= lr_f32 * step;
                        });
                    } else {
                        p_data.par_iter_mut().zip(g_data.par_iter()).for_each(|(p, &g)| {
                            *p -= lr_f32 * (g + wd_f32 * *p);
                        });
                    }
                } else {
                    let g_data = grad.to_vec_f64();
                    let p_data = p_lock.storage_slice_mut();

                    if momentum > 0.0 {
                        if self.velocities[i].is_none() {
                            self.velocities[i] = Some(Array::zeros_internal(&grad.shape));
                        }
                        let v_arr = self.velocities[i].as_mut().unwrap();
                        let v_data = v_arr.storage_slice_mut();

                        p_data.par_iter_mut().zip(v_data.par_iter_mut()).zip(g_data.par_iter()).for_each(|((p, v), &g)| {
                            let g = g + wd * *p;
                            *v = momentum * (*v) + g;
                            let step = if nesterov { g + momentum * (*v) } else { *v };
                            *p -= lr * step;
                        });
                    } else {
                        p_data.par_iter_mut().zip(g_data.par_iter()).for_each(|(p, &g)| {
                            *p -= lr * (g + wd * *p);
                        });
                    }
                }
            }
        }
        Ok(())
    }

    pub fn zero_grad(&self) {
        for param in &self.params {
            param.zero_grad();
        }
    }
}

/// Adam Optimizer: The industry standard for deep learning.
///
/// Implements the Adam algorithm with bias correction and fused parameter updates.
///
/// Example:
///     >>> optimizer = ra.Adam(model.parameters(), lr=1e-3)
///     >>> optimizer.step()
#[pyclass(module = "rmath.array")]
pub struct Adam {
    params: Vec<Tensor>,
    #[pyo3(get, set)]
    pub lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    #[pyo3(get, set)]
    pub weight_decay: f64,
    /// true: decoupled weight decay (AdamW); false: L2 penalty added to the gradient (Adam)
    decoupled: bool,
    m: Vec<Array>,
    v: Vec<Array>,
    /// Steps taken by each parameter; one without a gradient does not advance.
    t: Vec<usize>,
}

impl Adam {
    fn build(params: Vec<Tensor>, lr: f64, beta1: f64, beta2: f64, eps: f64, weight_decay: f64, decoupled: bool) -> Self {
        let zeros = |p: &Tensor| {
            let d = p.data();
            if d.is_f32() { Array::zeros_internal_f32(&d.shape) } else { Array::zeros_internal(&d.shape) }
        };
        let m = params.iter().map(zeros).collect();
        let v = params.iter().map(zeros).collect();
        let t = vec![0; params.len()];
        Adam { params, lr, beta1, beta2, eps, weight_decay, decoupled, m, v, t }
    }
}

#[pymethods]
impl Adam {
    #[new]
    #[pyo3(signature = (params, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, betas=None))]
    pub fn new(
        params: Vec<Tensor>,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
        betas: Option<(f64, f64)>,
    ) -> PyResult<Self> {
        let (beta1, beta2) = betas.unwrap_or((beta1, beta2));
        check_lr(lr)?;
        Ok(Adam::build(params, lr, beta1, beta2, eps, weight_decay, false))
    }

    pub fn step(&mut self) -> PyResult<()> {
        let beta1 = self.beta1;
        let beta2 = self.beta2;
        let eps = self.eps;
        let lr = self.lr;
        let wd = self.weight_decay;
        let decoupled = self.decoupled;

        for i in 0..self.params.len() {
            let param = &mut self.params[i];
            let grad_opt = param.grad();
            if let Some(grad) = grad_opt {
                // Bias correction as in PyTorch: eps is added after v is corrected.
                self.t[i] += 1;
                let t = i32::try_from(self.t[i]).unwrap_or(i32::MAX);
                let step_size = lr / (1.0 - beta1.powi(t));
                let v_scale = 1.0 / (1.0 - beta2.powi(t)).sqrt();

                let mut p_lock = param.data_ptr.write().unwrap();
                param.bump_version();
                let is_f32 = p_lock.is_f32();
                if is_f32 {
                    let g_data = grad.to_vec_f32();
                    let p_data = p_lock.storage_slice_mut_f32();
                    let m_data = self.m[i].storage_slice_mut_f32();
                    let v_data = self.v[i].storage_slice_mut_f32();

                    let b1 = beta1 as f32;
                    let b2 = beta2 as f32;
                    let ep = eps as f32;
                    let lt = step_size as f32;
                    let vs = v_scale as f32;
                    let wd32 = wd as f32;
                    let lr32 = lr as f32;

                    p_data.par_iter_mut()
                        .zip(m_data.par_iter_mut())
                        .zip(v_data.par_iter_mut())
                        .zip(g_data.par_iter())
                        .for_each(|(((p, m), v), &g)| {
                            let g = if decoupled { g } else { g + wd32 * *p };
                            if decoupled { *p *= 1.0 - lr32 * wd32; }
                            *m = b1 * (*m) + (1.0 - b1) * g;
                            *v = b2 * (*v) + (1.0 - b2) * g * g;
                            *p -= lt * (*m) / ((*v).sqrt() * vs + ep);
                        });
                } else {
                    let g_data = grad.to_vec_f64();
                    let p_data = p_lock.storage_slice_mut();
                    let m_data = self.m[i].storage_slice_mut();
                    let v_data = self.v[i].storage_slice_mut();

                    // ONE PASS FUSION: m, v, and param update in one loop
                    p_data.par_iter_mut()
                        .zip(m_data.par_iter_mut())
                        .zip(v_data.par_iter_mut())
                        .zip(g_data.par_iter())
                        .for_each(|(((p, m), v), &g)| {
                            let g = if decoupled { g } else { g + wd * *p };
                            if decoupled { *p *= 1.0 - lr * wd; }
                            *m = beta1 * (*m) + (1.0 - beta1) * g;
                            *v = beta2 * (*v) + (1.0 - beta2) * g * g;
                            *p -= step_size * (*m) / ((*v).sqrt() * v_scale + eps);
                        });
                }
            }
        }
        Ok(())
    }

    pub fn zero_grad(&self) {
        for param in &self.params {
            param.zero_grad();
        }
    }
}

/// AdamW: Adam with decoupled weight decay (Loshchilov & Hutter).
///
/// Example:
///     >>> optimizer = ra.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
#[pyclass(module = "rmath.array")]
pub struct AdamW {
    inner: Adam,
}

#[pymethods]
impl AdamW {
    #[new]
    #[pyo3(signature = (params, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01, betas=None))]
    pub fn new(
        params: Vec<Tensor>,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
        betas: Option<(f64, f64)>,
    ) -> PyResult<Self> {
        let (beta1, beta2) = betas.unwrap_or((beta1, beta2));
        check_lr(lr)?;
        Ok(AdamW { inner: Adam::build(params, lr, beta1, beta2, eps, weight_decay, true) })
    }

    #[getter]
    pub fn lr(&self) -> f64 { self.inner.lr }
    #[setter]
    pub fn set_lr(&mut self, lr: f64) { self.inner.lr = lr; }
    #[getter]
    pub fn weight_decay(&self) -> f64 { self.inner.weight_decay }
    #[setter]
    pub fn set_weight_decay(&mut self, wd: f64) { self.inner.weight_decay = wd; }

    pub fn step(&mut self) -> PyResult<()> { self.inner.step() }

    pub fn zero_grad(&self) { self.inner.zero_grad() }
}

// ── Gradient clipping ────────────────────────────────────────────────────────────────────────

fn rebuild_grad(template: &Array, values: Vec<f64>) -> PyResult<Array> {
    let out = Array::from_flat(values, template.shape.clone());
    if template.is_f32() { out.to_f32() } else { Ok(out) }
}

/// Scale the gradients of `params` in place so their combined norm is at most `max_norm`.
///
/// Returns the total norm of the gradients before clipping (a float). `norm_type` is the p of
/// the p-norm (default 2); use `float("inf")` for the largest absolute value. Parameters
/// without a gradient are skipped.
///
/// Example:
///     >>> loss.backward()
///     >>> ra.nn.optim.clip_grad_norm_(model.parameters(), max_norm=1.0)
///     >>> optimizer.step()
#[pyfunction]
#[pyo3(signature = (params, max_norm, norm_type = 2.0))]
pub fn clip_grad_norm_(params: Vec<Tensor>, max_norm: f64, norm_type: f64) -> PyResult<f64> {
    if norm_type <= 0.0 || norm_type.is_nan() {
        return Err(pyo3::exceptions::PyValueError::new_err("norm_type must be positive"));
    }
    let grads: Vec<(usize, Array)> = params
        .iter()
        .enumerate()
        .filter_map(|(i, p)| p.grad().map(|g| (i, g)))
        .collect();
    let values: Vec<Vec<f64>> = grads.iter().map(|(_, g)| g.to_vec_f64()).collect();
    let total = if norm_type.is_infinite() {
        values.iter().flat_map(|v| v.iter()).fold(0.0_f64, |m, &x| if x.is_nan() { f64::NAN } else { m.max(x.abs()) })
    } else if norm_type == 2.0 {
        values.iter().flat_map(|v| v.iter()).map(|&x| x * x).sum::<f64>().sqrt()
    } else {
        values.iter().flat_map(|v| v.iter()).map(|&x| x.abs().powf(norm_type)).sum::<f64>().powf(1.0 / norm_type)
    };
    // Same rule as PyTorch: coefficient = max_norm / (total + 1e-6), applied only when below 1.
    let coef = max_norm / (total + 1e-6);
    if coef < 1.0 {
        for ((i, template), v) in grads.iter().zip(values) {
            let scaled: Vec<f64> = v.into_iter().map(|x| x * coef).collect();
            params[*i].set_grad(Some(rebuild_grad(template, scaled)?));
        }
    }
    Ok(total)
}

/// Clamp every gradient element of `params` to `[-clip_value, clip_value]`, in place.
#[pyfunction]
pub fn clip_grad_value_(params: Vec<Tensor>, clip_value: f64) -> PyResult<()> {
    if clip_value < 0.0 || clip_value.is_nan() {
        return Err(pyo3::exceptions::PyValueError::new_err("clip_value must be non-negative"));
    }
    for p in &params {
        if let Some(g) = p.grad() {
            let v: Vec<f64> = g.to_vec_f64().into_iter().map(|x| x.max(-clip_value).min(clip_value)).collect();
            p.set_grad(Some(rebuild_grad(&g, v)?));
        }
    }
    Ok(())
}

// ── Learning-rate schedulers ─────────────────────────────────────────────────────────────────

/// State shared by the schedulers: they read the optimizer's `lr` once and then set it on every step.
struct SchedulerCore {
    optimizer: PyObject,
    base_lr: f64,
    epoch: i64,
    last_lr: f64,
}

impl SchedulerCore {
    fn new(py: Python<'_>, optimizer: PyObject) -> PyResult<Self> {
        let base_lr: f64 = optimizer.bind(py).getattr("lr")?.extract()?;
        Ok(SchedulerCore { optimizer, base_lr, epoch: 0, last_lr: base_lr })
    }

    fn set(&mut self, py: Python<'_>, lr: f64) -> PyResult<()> {
        self.optimizer.bind(py).setattr("lr", lr)?;
        self.last_lr = lr;
        Ok(())
    }
}

/// Multiply the learning rate by `gamma` every `step_size` epochs.
///
/// Example:
///     >>> scheduler = ra.nn.optim.StepLR(optimizer, step_size=10, gamma=0.1)
///     >>> for epoch in range(30):
///     ...     train_one_epoch()
///     ...     scheduler.step()
#[pyclass(module = "rmath.array")]
pub struct StepLR {
    core: SchedulerCore,
    step_size: i64,
    gamma: f64,
}

#[pymethods]
impl StepLR {
    #[new]
    #[pyo3(signature = (optimizer, step_size, gamma = 0.1))]
    pub fn new(py: Python<'_>, optimizer: PyObject, step_size: i64, gamma: f64) -> PyResult<Self> {
        if step_size <= 0 {
            return Err(pyo3::exceptions::PyValueError::new_err("step_size must be positive"));
        }
        Ok(StepLR { core: SchedulerCore::new(py, optimizer)?, step_size, gamma })
    }

    /// Advance one epoch and update the optimizer's learning rate.
    pub fn step(&mut self, py: Python<'_>) -> PyResult<()> {
        self.core.epoch += 1;
        let lr = self.core.base_lr * self.gamma.powi((self.core.epoch / self.step_size) as i32);
        self.core.set(py, lr)
    }

    pub fn get_last_lr(&self) -> Vec<f64> { vec![self.core.last_lr] }

    #[getter]
    pub fn last_epoch(&self) -> i64 { self.core.epoch }
}

/// Multiply the learning rate by `gamma` every epoch.
#[pyclass(module = "rmath.array")]
pub struct ExponentialLR {
    core: SchedulerCore,
    gamma: f64,
}

#[pymethods]
impl ExponentialLR {
    #[new]
    pub fn new(py: Python<'_>, optimizer: PyObject, gamma: f64) -> PyResult<Self> {
        Ok(ExponentialLR { core: SchedulerCore::new(py, optimizer)?, gamma })
    }

    /// Advance one epoch and update the optimizer's learning rate.
    pub fn step(&mut self, py: Python<'_>) -> PyResult<()> {
        self.core.epoch += 1;
        let lr = self.core.base_lr * self.gamma.powi(self.core.epoch as i32);
        self.core.set(py, lr)
    }

    pub fn get_last_lr(&self) -> Vec<f64> { vec![self.core.last_lr] }

    #[getter]
    pub fn last_epoch(&self) -> i64 { self.core.epoch }
}

/// Cosine annealing from the starting learning rate down to `eta_min` over `t_max` epochs.
#[pyclass(module = "rmath.array")]
pub struct CosineAnnealingLR {
    core: SchedulerCore,
    t_max: i64,
    eta_min: f64,
}

#[pymethods]
impl CosineAnnealingLR {
    #[new]
    #[pyo3(signature = (optimizer, t_max, eta_min = 0.0))]
    pub fn new(py: Python<'_>, optimizer: PyObject, t_max: i64, eta_min: f64) -> PyResult<Self> {
        if t_max <= 0 {
            return Err(pyo3::exceptions::PyValueError::new_err("t_max must be positive"));
        }
        Ok(CosineAnnealingLR { core: SchedulerCore::new(py, optimizer)?, t_max, eta_min })
    }

    /// Advance one epoch and update the optimizer's learning rate.
    pub fn step(&mut self, py: Python<'_>) -> PyResult<()> {
        self.core.epoch += 1;
        let progress = (self.core.epoch as f64 / self.t_max as f64) * std::f64::consts::PI;
        let lr = self.eta_min + (self.core.base_lr - self.eta_min) * (1.0 + progress.cos()) / 2.0;
        self.core.set(py, lr)
    }

    pub fn get_last_lr(&self) -> Vec<f64> { vec![self.core.last_lr] }

    #[getter]
    pub fn last_epoch(&self) -> i64 { self.core.epoch }
}
