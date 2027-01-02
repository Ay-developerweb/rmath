use pyo3::prelude::*;
use crate::array::core::Array;
use crate::array::numeric::ops::{reduce_nd_axis, resolve_axis};
use crate::vector::Vector;
use crate::vector::core::bool_vector::Cmp;
use rayon::prelude::*;
use std::sync::{Arc, Mutex, RwLock};
use std::sync::atomic::{AtomicU64, Ordering};
use std::cell::Cell;

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

pub fn is_grad_enabled_internal() -> bool {
    GRAD_ENABLED.with(|g| g.get())
}

pub fn set_grad_enabled_internal(enabled: bool) {
    GRAD_ENABLED.with(|g| g.set(enabled));
}

#[pyfunction]
pub fn is_grad_enabled() -> bool {
    is_grad_enabled_internal()
}

#[pyfunction]
pub fn set_grad_enabled(enabled: bool) {
    set_grad_enabled_internal(enabled);
}

/// OpType tracks the operation that created this tensor for the backward pass.

#[derive(Clone)]
pub enum OpType {
    Add,
    Sub,
    Mul,
    MatMul,
    Sigmoid,
    ReLU,
    Div,
    Sum,
    Exp,
    Log,
    Tanh,
    Neg,
    Abs,
    Mean,
    Sqrt,
    Clamp(f64, f64),
    LeakyReLU(f64),
    GELU,
    Swish,
    Softmax,
    LogSoftmax,
    Sin,
    Cos,
    MseLoss(Reduction),
    MaeLoss(Reduction),
    HuberLoss(f64, Reduction),
    BinaryCrossEntropyLoss(Reduction),
    BinaryCrossEntropyWithLogitsLoss(Reduction),
    CrossEntropyLoss {
        labels: Vec<i64>,
        ignore_index: i64,
        weight: Option<Vec<f64>>,
        reduction: Reduction,
    },
    SoftCrossEntropyLoss(Reduction),
    NllLoss {
        labels: Vec<i64>,
        ignore_index: i64,
        weight: Option<Vec<f64>>,
        reduction: Reduction,
    },
    KlDivLoss(f64),
    Transpose,
    Reshape,
    /// Reduction over one axis (or over everything when `axis` is None).
    /// kind: 0 sum, 1 mean, 2 std, 3 var, 4 max, 5 min (sample statistics, ddof = 1).
    Reduce { kind: u8, axis: Option<usize>, keepdims: bool },
    /// x ** e for a scalar exponent e.
    Pow(f64),
    /// base ** x for a scalar base.
    RPow(f64),
    PowTensor,
    /// Gradient passes through unchanged, cast back to the input dtype.
    Identity,
    /// Piecewise-constant ops: the gradient is zero everywhere it exists.
    ZeroGrad,
    Log2,
    /// Full axis reversal (`.T` on 3-D and higher).
    ReverseAxes,
    /// Indexing; holds the flat source position of each selected element.
    Index(Arc<Vec<usize>>),
    Trace,
    /// L2 / Frobenius norm of all elements.
    Norm,
    Inv,
    /// Inputs are (A, b) of the system A x = b.
    Solve,
    Det,
    /// The log|det(A)| half of `slogdet`.
    LogAbsDet,
    Cholesky,
    None, // For leaf nodes
}

/// Loss reduction mode (torch naming): elementwise, mean, or sum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reduction {
    None_,
    Mean,
    Sum,
}

impl Reduction {
    pub fn parse(s: &str) -> PyResult<Self> {
        match s {
            "none" => Ok(Reduction::None_),
            "mean" => Ok(Reduction::Mean),
            "sum" => Ok(Reduction::Sum),
            _ => Err(pyo3::exceptions::PyValueError::new_err(
                "reduction must be 'none', 'mean', or 'sum'",
            )),
        }
    }

    /// Multiplier converting an elementwise sum into the reduced loss.
    pub fn scale(&self, n: f64) -> f64 {
        match self {
            Reduction::Mean => 1.0 / n,
            _ => 1.0,
        }
    }

    pub fn is_none(&self) -> bool {
        matches!(self, Reduction::None_)
    }
}

/// A node in the computation graph.
pub struct GraphNode {
    pub op: OpType,
    pub inputs: Vec<Tensor>,
    /// Set once `backward()` has run from this node, so a second call can be refused.
    pub consumed: std::sync::atomic::AtomicBool,
    /// Data version of each input when the node was built.
    versions: Vec<u64>,
}

impl GraphNode {
    fn new(op: OpType, inputs: Vec<Tensor>) -> Self {
        let versions = inputs.iter().map(Tensor::version).collect();
        GraphNode { op, inputs, consumed: Default::default(), versions }
    }
}

/// Tensor wraps rmath::Array with Autograd capabilities.
/// 
/// `Tensor` supports automatic differentiation by tracking operations 
/// and building a dynamic computation graph. This allows for seamless 
/// gradient computation for deep learning and optimization.
///
/// Examples:
///     >>> import rmath.array as ra
///     >>> x = ra.Tensor([1.0, 2.0], requires_grad=True)
///     >>> y = x * 2 + 5
///     >>> z = y.sum()
///     >>> z.backward()
///     >>> x.grad
///     Array([2.0, 2.0])
#[pyclass(module = "rmath.array")]
#[derive(Clone)]
pub struct Tensor {
    pub data_ptr: Arc<RwLock<Array>>,
    pub grad: Arc<Mutex<Option<Array>>>,
    #[pyo3(get, set)]
    pub requires_grad: bool,
    pub node: Option<Arc<GraphNode>>,
    /// Counts in-place changes to the data; shared by handles to the same data.
    version: Arc<AtomicU64>,
}

/// Operands of `**` that are not plain numbers. Checked before `f64`, because a
/// one-element `Tensor` also converts to a float.
fn is_elementwise_operand(other: &Bound<'_, PyAny>) -> bool {
    other.extract::<PyRef<Tensor>>().is_ok()
        || other.extract::<PyRef<Array>>().is_ok()
        || other.extract::<f64>().is_err()
}

#[pymethods]
impl Tensor {
    #[new]
    #[pyo3(signature = (data, requires_grad = false, **kwargs))]
    pub fn new(data: Bound<'_, PyAny>, requires_grad: bool, kwargs: Option<&Bound<'_, pyo3::types::PyDict>>) -> PyResult<Self> {
        let mut arr = Tensor::extract_array_from_any(&data)?;
        if let Some(kw) = kwargs {
            if let Ok(Some(dt)) = kw.get_item("dtype") {
                if let Ok(dt_str) = dt.extract::<String>() {
                    arr = arr.apply_dtype(Some(&dt_str))?;
                }
            }
        }
        Ok(Tensor {
            version: Default::default(),
            data_ptr: Arc::new(RwLock::new(arr)),
            grad: Arc::new(Mutex::new(None)),
            requires_grad,
            node: None,
        })
    }

    /// Internal wrapper to instantiate Tensor with an existing array safely
    #[staticmethod]
    fn from_array(arr: Array, requires_grad: bool) -> Self {
        Tensor {
            version: Default::default(),
            data_ptr: Arc::new(RwLock::new(arr)),
            grad: Arc::new(Mutex::new(None)),
            requires_grad,
            node: None,
        }
    }

    /// Access the underlying Array data
    #[getter]
    pub fn data(&self) -> Array {
        self.data_ptr.read().unwrap().clone()
    }

    /// Access the gradient as an Array (returns None if not computed)
    #[getter]
    pub fn grad(&self) -> Option<Array> {
        self.grad.lock().unwrap().clone()
    }

    #[setter]
    pub fn set_grad(&self, grad: Option<Array>) {
        let mut g = self.grad.lock().unwrap();
        *g = grad;
    }

    /// Zero the gradient
    pub fn zero_grad(&self) {
        let mut g = self.grad.lock().unwrap();
        *g = None;
    }

    /// Detach from computation graph (no gradient tracking)
    pub fn detach(&self) -> Self {
        Tensor {
            version: Default::default(),
            data_ptr: Arc::new(RwLock::new(self.data_ptr.read().unwrap().clone())),
            grad: Arc::new(Mutex::new(None)),
            requires_grad: false,
            node: None,
        }
    }

    /// Deep clone of tensor data and graph
    pub fn clone_tensor(&self) -> Self {
        let data = self.data_ptr.read().unwrap().clone();
        let out = self.record(data, OpType::Identity);
        *out.grad.lock().unwrap() = self.grad.lock().unwrap().clone();
        out
    }

    /// Set requires_grad in place (Torch alias). Bare call defaults to True.
    #[pyo3(name = "requires_grad_")]
    #[pyo3(signature = (requires_grad = true))]
    pub fn requires_grad_(&mut self, requires_grad: bool) -> Self {
        self.requires_grad = requires_grad;
        self.clone()
    }

    /// Update the underlying data (used by optimizers)
    pub fn update_data(&mut self, new_data: Array) {
        let mut data = self.data_ptr.write().unwrap();
        *data = new_data;
        self.bump_version();
    }

    #[getter]
    pub fn shape<'py>(&self, py: Python<'py>) -> Bound<'py, pyo3::types::PyTuple> {
        pyo3::types::PyTuple::new(py, &self.data_ptr.read().unwrap().shape).unwrap()
    }

    #[getter]
    pub fn dtype(&self) -> String {
        self.data_ptr.read().unwrap().dtype.clone()
    }

    /// Cast this Tensor to another dtype ("float32" / "float64").
    pub fn astype(&self, dtype: &str) -> PyResult<Self> {
        let arr = self.data_ptr.read().unwrap().cast_numeric(dtype)?;
        Ok(self.record(arr, OpType::Identity))
    }

    /// Convert Tensor to 32-bit single precision.
    pub fn to_f32(&self) -> PyResult<Self> {
        self.astype("float32")
    }

    /// Convert Tensor to 64-bit double precision.
    pub fn to_f64(&self) -> PyResult<Self> {
        self.astype("float64")
    }

    #[getter]
    #[pyo3(name = "ndim")]
    pub fn ndim_py(&self) -> usize {
        self.data_ptr.read().unwrap().shape.len()
    }

    /// Return the scalar value of a single-element Tensor (like PyTorch's `.item()`).
    pub fn item(&self) -> PyResult<f64> {
        let data = self.data_ptr.read().unwrap();
        if data.len() != 1 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "only a one-element Tensor can be converted to a scalar",
            ));
        }
        Ok(data.to_vec_f64()[0])
    }

    /// Support float(tensor) for single-element tensors.
    pub fn __float__(&self) -> PyResult<f64> {
        self.item()
    }

    /// Index or slice like an Array. Always returns a Tensor that stays in
    /// the autograd graph.
    pub fn __getitem__(&self, py: Python<'_>, index: Bound<'_, PyAny>) -> PyResult<Self> {
        let data = self.data();
        let picked = data.__getitem__(py, index.clone())?;
        let mut out = Tensor::extract_tensor(picked.bind(py))?.data();
        if data.is_f32() && !out.is_f32() {
            out = out.to_f32()?;
        }
        if !(self.requires_grad && is_grad_enabled_internal()) {
            return Ok(Tensor::from_op(out, false));
        }
        // Apply the same index to an array of positions to learn where each
        // value came from, whatever kind of index it is.
        let positions = Array::from_flat((0..data.len()).map(|i| i as f64).collect(), data.shape.clone());
        let picked = positions.__getitem__(py, index)?;
        let positions = Tensor::extract_tensor(picked.bind(py))?
            .data()
            .to_vec_f64()
            .into_iter()
            .map(|p| p as usize)
            .collect();
        Ok(self.record(out, OpType::Index(Arc::new(positions))))
    }

    /// The truth of a one-element Tensor. Any other size, empty included,
    /// raises, as it does for an Array.
    pub fn __bool__(&self) -> PyResult<bool> {
        let d = self.data_ptr.read().unwrap();
        if d.len() == 1 {
            Ok(d.to_vec_f64()[0] != 0.0)
        } else {
            Err(pyo3::exceptions::PyValueError::new_err(format!(
                "The truth value of a Tensor with {} element(s) is ambiguous; use `is not None` to test that it exists, or t.data.size for emptiness",
                d.len()
            )))
        }
    }

    /// `int(t)` for a one-element Tensor.
    pub fn __int__(&self, py: Python<'_>) -> PyResult<PyObject> {
        if self.data_ptr.read().unwrap().len() != 1 {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "only a one-element Tensor can be converted to int"));
        }
        Ok(pyo3::types::PyFloat::new(py, self.item()?).call_method0("__int__")?.unbind())
    }

    /// Lets f-strings format a one-element Tensor, e.g. `f"{t[0]:.3f}"`.
    pub fn __format__(&self, py: Python<'_>, spec: &str) -> PyResult<PyObject> {
        if spec.is_empty() {
            return Ok(pyo3::types::PyString::new(py, &self.__repr__()).into_any().unbind());
        }
        if self.data_ptr.read().unwrap().len() != 1 {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "only a one-element Tensor accepts a format spec"));
        }
        let value = pyo3::types::PyFloat::new(py, self.item()?);
        Ok(value.call_method1("__format__", (spec,))?.unbind())
    }

    /// Topological sort to get all nodes in execution order
    pub fn build_topo(&self) -> Vec<Tensor> {
        let mut topo = Vec::new();
        let mut visited = std::collections::HashSet::new();
        
        fn walk(tensor: &Tensor, topo: &mut Vec<Tensor>, visited: &mut std::collections::HashSet<usize>) {
            let ptr = Arc::as_ptr(&tensor.data_ptr) as usize;
            if visited.contains(&ptr) { return; }
            visited.insert(ptr);
            
            if let Some(node) = &tensor.node {
                for input in &node.inputs {
                    walk(input, topo, visited);
                }
            }
            topo.push(tensor.clone());
        }
        
        walk(self, &mut topo, &mut visited);
        topo
    }

    /// Compute gradients using backpropagation.
    ///
    /// This will traverse the computation graph from this tensor back to the leaves,
    /// accumulating gradients in each tensor that has `requires_grad=True`.
    ///
    /// Example:
    ///     >>> loss = (model(x) - y).pow(2).mean()
    ///     >>> loss.backward()
    #[pyo3(signature = (retain_graph=false))]
    pub fn backward(&self, retain_graph: bool) -> PyResult<()> {
        if !self.requires_grad {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "backward() called on a Tensor that does not require grad; build it from a Tensor created \
                 with requires_grad=True (results of argmax/argmin and of operations run under \
                 no_grad() or set_grad_enabled(False) are not differentiable)"));
        }
        // Torch rule: an implicit root gradient (ones) exists only for
        // scalar outputs. Silently backpropagating ones through a
        // non-scalar result produces wrong gradients.
        let numel = self.data_ptr.read().unwrap().len();
        if numel > 1 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "backward can be implicitly created only for scalar outputs; \
                 reduce the output (e.g. .sum().mean()) before calling backward()"));
        }
        
        // Gradients are computed from the inputs' current data, so refuse to run
        // if any of it changed since the graph was built.
        let topo = self.build_topo();
        let stale = topo.iter().filter_map(|t| t.node.as_ref()).any(|node| {
            node.inputs.iter().zip(&node.versions).any(|(input, &seen)| input.version() != seen)
        });
        if stale {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "a Tensor needed for backward() was modified in place (add_, update_data, an \
                 optimizer step, ...) after the graph was built; run the forward pass again, or \
                 call backward() before modifying it"));
        }

        // A second backward() through the same graph would add the same gradients again.
        if let Some(node) = &self.node {
            let done = if retain_graph {
                false
            } else {
                node.consumed.swap(true, std::sync::atomic::Ordering::SeqCst)
            };
            if done {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(
                    "Trying to backward through the graph a second time: gradients would be added \
                     again. Rebuild the computation (run the forward pass again) before calling \
                     backward(), or pass retain_graph=True if you want the accumulation."));
            }
        }

        // When retain_graph=True, intermediate gradient buffers must be reset
        // before replaying the graph: only leaf gradients are persistent
        // accumulators. Otherwise a second pass propagates the previous pass's
        // intermediate gradients again (e.g. 3x instead of 2x for (x * x).sum()).
        // Preserve visible intermediate .grad values, but do not feed them back
        // into this pass. Leaf gradients stay in place and accumulate normally.
        let saved_intermediate_grads: Vec<(Tensor, Option<Array>)> = topo
            .iter()
            .filter(|tensor| tensor.node.is_some())
            .map(|tensor| {
                let saved = tensor.grad.lock().unwrap().take();
                (tensor.clone(), saved)
            })
            .collect();

        // Seed this pass with d(output)/d(output) = 1.0.
        {
            let d = self.data_ptr.read().unwrap();
            let shape = d.shape.clone();
            let is_f32 = d.is_f32();
            drop(d);
            *self.grad.lock().unwrap() = Some(if is_f32 {
                Array::full_internal_f32(&shape, 1.0)
            } else {
                Array::full_internal(&shape, 1.0)
            });
        }

        // Traverse in reverse topological order (sink to sources).
        for tensor in topo.iter().rev() {
            tensor.backward_step();
        }

        // Restore prior intermediate gradients after this pass has finished
        // propagating, preserving the public accumulation behavior.
        for (tensor, saved) in saved_intermediate_grads {
            if let Some(previous) = saved {
                let mut current = tensor.grad.lock().unwrap();
                if let Some(current) = current.as_mut() {
                    current.add_assign_array(&previous).unwrap();
                } else {
                    *current = Some(previous);
                }
            }
        }
        Ok(())
    }

    // ── Arithmetic Operators ─────────────────────────────────────────────

    pub fn __add__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Self> {
        let other_tensor = Self::extract_tensor(other)?;
        let self_data = self.data_ptr.read().unwrap();
        let other_data = other_tensor.data_ptr.read().unwrap();
        let res_data = self_data.add_array(&other_data)?;
        drop(self_data); drop(other_data);
        let requires_grad = self.requires_grad || other_tensor.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Add, vec![self.clone(), other_tensor])));
        }
        Ok(res)
    }

    pub fn add<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Self> {
        self.__add__(other)
    }

    pub fn __radd__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Self> {
        self.__add__(other)
    }

    pub fn __sub__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Self> {
        let other_tensor = Self::extract_tensor(other)?;
        let self_data = self.data_ptr.read().unwrap();
        let other_data = other_tensor.data_ptr.read().unwrap();
        let res_data = self_data.sub_array(&other_data)?;
        drop(self_data); drop(other_data);
        let requires_grad = self.requires_grad || other_tensor.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Sub, vec![self.clone(), other_tensor])));
        }
        Ok(res)
    }

    pub fn sub<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Self> {
        self.__sub__(other)
    }

    pub fn __rsub__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Self> {
        let other_tensor = Self::extract_tensor(other)?;
        let other_data = other_tensor.data_ptr.read().unwrap();
        let self_data = self.data_ptr.read().unwrap();
        let res_data = other_data.sub_array(&self_data)?;
        drop(other_data); drop(self_data);
        let requires_grad = self.requires_grad || other_tensor.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Sub, vec![other_tensor, self.clone()])));
        }
        Ok(res)
    }

    pub fn __mul__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Self> {
        let other_tensor = Self::extract_tensor(other)?;
        let self_data = self.data_ptr.read().unwrap();
        let other_data = other_tensor.data_ptr.read().unwrap();
        let res_data = self_data.mul_array_elementwise(&other_data)?;
        drop(self_data); drop(other_data);
        let requires_grad = self.requires_grad || other_tensor.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Mul, vec![self.clone(), other_tensor])));
        }
        Ok(res)
    }

    pub fn mul<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Self> {
        self.__mul__(other)
    }

    pub fn __rmul__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Self> {
        self.__mul__(other)
    }

    pub fn __truediv__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Self> {
        let other_tensor = Self::extract_tensor(other)?;
        let self_data = self.data_ptr.read().unwrap();
        let other_data = other_tensor.data_ptr.read().unwrap();
        // Pure Rust elementwise division — no Python dispatch
        let res_data = self_data.div_array_elementwise(&other_data)?;
        drop(self_data); drop(other_data);
        let requires_grad = self.requires_grad || other_tensor.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Div, vec![self.clone(), other_tensor])));
        }
        Ok(res)
    }

    pub fn div<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Self> {
        self.__truediv__(other)
    }

    pub fn truediv<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Self> {
        self.__truediv__(other)
    }

    pub fn __rtruediv__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Self> {
        let other_tensor = Self::extract_tensor(other)?;
        let other_data = other_tensor.data_ptr.read().unwrap();
        let self_data = self.data_ptr.read().unwrap();
        let res_data = other_data.div_array_elementwise(&self_data)?;
        drop(other_data); drop(self_data);
        let requires_grad = self.requires_grad || other_tensor.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Div, vec![other_tensor, self.clone()])));
        }
        Ok(res)
    }

    pub fn __matmul__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Self> {
        let other_tensor = Self::extract_tensor(other)?;
        let self_data = self.data_ptr.read().unwrap();
        let other_data = other_tensor.data_ptr.read().unwrap();
        let res_data = self_data.matmul_array(&other_data)?;
        drop(self_data); drop(other_data);
        let requires_grad = self.requires_grad || other_tensor.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::MatMul, vec![self.clone(), other_tensor])));
        }
        Ok(res)
    }

    pub fn matmul<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Self> {
        self.__matmul__(other)
    }

    // In-place operations for O(1) memory allocation during training updates

    pub fn add_<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Self> {
        let other_tensor = Self::extract_tensor(other)?;
        let other_data = other_tensor.data_ptr.read().unwrap();
        let mut self_data = self.data_ptr.write().unwrap();
        self_data.add_assign_array(&other_data)?;
        self.bump_version();
        Ok(self.clone())
    }

    pub fn sub_<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Self> {
        let other_tensor = Self::extract_tensor(other)?;
        let other_data = other_tensor.data_ptr.read().unwrap();
        let mut self_data = self.data_ptr.write().unwrap();
        self_data.sub_assign_array(&other_data)?;
        self.bump_version();
        Ok(self.clone())
    }

    pub fn mul_<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Self> {
        let other_tensor = Self::extract_tensor(other)?;
        let other_data = other_tensor.data_ptr.read().unwrap();
        let mut self_data = self.data_ptr.write().unwrap();
        self_data.mul_assign_array(&other_data)?;
        self.bump_version();
        Ok(self.clone())
    }

    pub fn div_<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Self> {
        let other_tensor = Self::extract_tensor(other)?;
        let other_data = other_tensor.data_ptr.read().unwrap();
        let mut self_data = self.data_ptr.write().unwrap();
        self_data.div_assign_array(&other_data)?;
        self.bump_version();
        Ok(self.clone())
    }

    pub fn __neg__(&self) -> Self {
        let res_data = self.data_ptr.read().unwrap().map_elements(|x| -x);
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Neg, vec![self.clone()])));
        }
        res
    }

    pub fn __pow__<'py>(&self, other: &Bound<'py, PyAny>, _modulo: &Bound<'py, PyAny>) -> PyResult<Self> {
        if is_elementwise_operand(other) {
            return Self::pow_tensor(self.clone(), Self::extract_tensor(other)?);
        }
        let arr = self.data_ptr.read().unwrap();
        let result_py = arr.__pow__(other, _modulo)?;
        let result: PyRef<Array> = result_py.extract(other.py())?;
        let result = result.clone();
        drop(arr);
        let e = other.extract::<f64>()?;
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(result, requires_grad);
        if is_grad_enabled_internal() && requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Pow(e), vec![self.clone()])));
        }
        Ok(res)
    }

    pub fn __rpow__<'py>(&self, other: &Bound<'py, PyAny>, _modulo: &Bound<'py, PyAny>) -> PyResult<Self> {
        if is_elementwise_operand(other) {
            return Self::pow_tensor(Self::extract_tensor(other)?, self.clone());
        }
        let b = other.extract::<f64>()?;
        let self_data = self.data();
        let base = Array::from_flat(vec![b; self_data.len()], self_data.shape_ref().to_vec());
        let result = other.py().allow_threads(|| base.broadcast_op(&self_data, |a, b| a.powf(b), "**"))?;
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(result, requires_grad);
        if is_grad_enabled_internal() && requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::RPow(b), vec![self.clone()])));
        }
        Ok(res)
    }


    // ── Activation / Math Ops (with autograd) ────────────────────────────

    pub fn sigmoid(&self) -> Self {
        let res_data = self.data_ptr.read().unwrap().sigmoid();
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Sigmoid, vec![self.clone()])));
        }
        res
    }

    pub fn relu(&self) -> Self {
        let res_data = self.data_ptr.read().unwrap().relu();
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::ReLU, vec![self.clone()])));
        }
        res
    }

    /// Element-wise exponential with autograd support.
    pub fn exp(&self) -> Self {
        let res_data = self.data_ptr.read().unwrap().exp();
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Exp, vec![self.clone()])));
        }
        res
    }

    /// Element-wise natural logarithm with autograd support.
    pub fn log(&self) -> Self {
        let res_data = self.data_ptr.read().unwrap().log();
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Log, vec![self.clone()])));
        }
        res
    }

    /// Element-wise tanh with autograd support.
    pub fn tanh(&self) -> Self {
        let res_data = self.data_ptr.read().unwrap().tanh();
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Tanh, vec![self.clone()])));
        }
        res
    }

    /// Element-wise sine with autograd support.
    pub fn sin(&self) -> Self {
        let res_data = self.data_ptr.read().unwrap().sin();
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Sin, vec![self.clone()])));
        }
        res
    }

    /// Element-wise cosine with autograd support.
    pub fn cos(&self) -> Self {
        let res_data = self.data_ptr.read().unwrap().cos();
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Cos, vec![self.clone()])));
        }
        res
    }

    /// Element-wise absolute value with autograd support.
    pub fn abs(&self) -> Self {
        let res_data = self.data_ptr.read().unwrap().abs();
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Abs, vec![self.clone()])));
        }
        res
    }

    /// Element-wise square root with autograd support.
    pub fn sqrt(&self) -> Self {
        let res_data = self.data_ptr.read().unwrap().sqrt();
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Sqrt, vec![self.clone()])));
        }
        res
    }

    /// Clamp values between min and max.
    pub fn clamp(&self, min: f64, max: f64) -> Self {
        let res_data = self.data_ptr.read().unwrap().clamp(min, max);
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Clamp(min, max), vec![self.clone()])));
        }
        res
    }

    /// Leaky ReLU activation (torch default alpha = 0.01).
    #[pyo3(signature = (alpha = 0.01))]
    pub fn leaky_relu(&self, alpha: f64) -> Self {
        let res_data = self.data_ptr.read().unwrap().leaky_relu(alpha);
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::LeakyReLU(alpha), vec![self.clone()])));
        }
        res
    }

    /// GELU activation.
    pub fn gelu(&self) -> Self {
        let res_data = self.data_ptr.read().unwrap().gelu();
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::GELU, vec![self.clone()])));
        }
        res
    }

    /// Swish activation.
    pub fn swish(&self) -> Self {
        let res_data = self.data_ptr.read().unwrap().swish();
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Swish, vec![self.clone()])));
        }
        res
    }

    /// Softmax activation. Default: last axis (torch/numpy). `axis=0` on a
    /// 2-D Tensor is supported; non-last-axis use is not grad-tracked.
    #[pyo3(signature = (axis = None))]
    pub fn softmax(&self, axis: Option<isize>) -> PyResult<Self> {
        let d = self.data_ptr.read().unwrap().clone();
        let nd = d.ndim();
        let resolved = resolve_axis(axis, nd)?;
        let default_axis = nd.saturating_sub(1);
        let res_data = match resolved {
            Some(a) if a != default_axis => {
                if nd == 2 && a == 0 {
                    return Ok(self.transpose().softmax(None)?.transpose());
                } else {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "softmax axis must be the last axis (or 0 on 2-D)"));
                }
            }
            _ => d.softmax(),
        };
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Softmax, vec![self.clone()])));
        }
        Ok(res)
    }

    /// Log Softmax activation. Default: last axis; `axis=0` on 2-D supported.
    #[pyo3(signature = (axis = None))]
    pub fn log_softmax(&self, axis: Option<isize>) -> PyResult<Self> {
        let d = self.data_ptr.read().unwrap().clone();
        let nd = d.ndim();
        let resolved = resolve_axis(axis, nd)?;
        let default_axis = nd.saturating_sub(1);
        let res_data = match resolved {
            Some(a) if a != default_axis => {
                if nd == 2 && a == 0 {
                    return Ok(self.transpose().log_softmax(None)?.transpose());
                } else {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "log_softmax axis must be the last axis (or 0 on 2-D)"));
                }
            }
            _ => d.log_softmax(),
        };
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::LogSoftmax, vec![self.clone()])));
        }
        Ok(res)
    }

    // ── Differentiable Loss Functions ───────────────────────────────────

    /// Mean Squared Error loss (differentiable).
    #[pyo3(signature = (target, reduction = "mean"))]
    pub fn mse_loss(&self, target: &Bound<'_, PyAny>, reduction: &str) -> PyResult<Self> {
        let red = Reduction::parse(reduction)?;
        let target_t = self.loss_target(target)?;
        let p = self.data_ptr.read().unwrap();
        let t = target_t.data_ptr.read().unwrap();
        let diff = p.sub_array(&t)?;
        let n = diff.len() as f64;
        let sq = diff.mul_array_elementwise(&diff)?;
        let total: f64 = sq.sum_all();
        drop(p); drop(t);
        let out = if red.is_none() {
            sq
        } else {
            scalar_out(total * red.scale(n), self.is_f32_data())
        };
        let requires_grad = self.requires_grad || target_t.requires_grad;
        let mut res = Tensor::from_op(out, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::MseLoss(red), vec![self.clone(), target_t])));
        }
        Ok(res)
    }

    /// Mean Absolute Error loss (differentiable).
    #[pyo3(signature = (target, reduction = "mean"))]
    pub fn mae_loss(&self, target: &Bound<'_, PyAny>, reduction: &str) -> PyResult<Self> {
        let red = Reduction::parse(reduction)?;
        let target_t = self.loss_target(target)?;
        let p = self.data_ptr.read().unwrap();
        let t = target_t.data_ptr.read().unwrap();
        let diff = p.sub_array(&t)?;
        let n = diff.len() as f64;
        let abs_diff = diff.map_elements(|x| x.abs());
        let total: f64 = abs_diff.sum_all();
        drop(p); drop(t);
        let out = if red.is_none() {
            abs_diff
        } else {
            scalar_out(total * red.scale(n), self.is_f32_data())
        };
        let requires_grad = self.requires_grad || target_t.requires_grad;
        let mut res = Tensor::from_op(out, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::MaeLoss(red), vec![self.clone(), target_t])));
        }
        Ok(res)
    }

    /// Torch-style alias of `mae_loss`.
    #[pyo3(signature = (target, reduction = "mean"))]
    pub fn l1_loss(&self, target: &Bound<'_, PyAny>, reduction: &str) -> PyResult<Self> {
        self.mae_loss(target, reduction)
    }

    /// Huber loss (differentiable). `delta` controls the transition point.
    #[pyo3(signature = (target, delta = 1.0, reduction = "mean"))]
    pub fn huber_loss(&self, target: &Bound<'_, PyAny>, delta: f64, reduction: &str) -> PyResult<Self> {
        let red = Reduction::parse(reduction)?;
        let target_t = self.loss_target(target)?;
        let p = self.data_ptr.read().unwrap();
        let t = target_t.data_ptr.read().unwrap();
        let diff = p.sub_array(&t)?;
        let n = diff.len() as f64;
        let loss_data = diff.map_elements(|e| {
            let ae = e.abs();
            // PyTorch convention (matches the backward pass below):
            // 0.5*e^2/delta inside the quadratic region, |e| - 0.5*delta outside.
            if ae <= delta { 0.5 * e * e / delta } else { ae - 0.5 * delta }
        });
        let loss_total: f64 = loss_data.sum_all();
        drop(p); drop(t);
        let out = if red.is_none() {
            loss_data
        } else {
            scalar_out(loss_total * red.scale(n), self.is_f32_data())
        };
        let requires_grad = self.requires_grad || target_t.requires_grad;
        let mut res = Tensor::from_op(out, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::HuberLoss(delta, red), vec![self.clone(), target_t])));
        }
        Ok(res)
    }

    /// Torch-style alias of `huber_loss` (beta plays delta's role).
    #[pyo3(signature = (target, beta = 1.0, reduction = "mean"))]
    pub fn smooth_l1_loss(&self, target: &Bound<'_, PyAny>, beta: f64, reduction: &str) -> PyResult<Self> {
        self.huber_loss(target, beta, reduction)
    }

    /// Binary Cross-Entropy loss (differentiable). Predictions must be probabilities in (0,1).
    #[pyo3(signature = (target, reduction = "mean"))]
    pub fn binary_cross_entropy(&self, target: &Bound<'_, PyAny>, reduction: &str) -> PyResult<Self> {
        let red = Reduction::parse(reduction)?;
        let target_t = self.loss_target(target)?;
        let p = self.data_ptr.read().unwrap();
        let t = target_t.data_ptr.read().unwrap();
        let eps = 1e-15;
        let n = p.len() as f64;
        let shape = p.shape.clone();
        let out = if red.is_none() {
            let v = p.with_slice_f64(|pd| {
                t.with_slice_f64(|td| {
                    pd.par_iter().zip(td.par_iter()).map(|(&pi, &ti)| {
                        let pc = pi.clamp(eps, 1.0 - eps);
                        -(ti * pc.ln() + (1.0 - ti) * (1.0 - pc).ln())
                    }).collect::<Vec<f64>>()
                })
            });
            Array::from_flat(v, shape)
        } else {
            let total = p.with_slice_f64(|pd| {
                t.with_slice_f64(|td| {
                    pd.par_iter().zip(td.par_iter()).map(|(&pi, &ti)| {
                        let pc = pi.clamp(eps, 1.0 - eps);
                        -(ti * pc.ln() + (1.0 - ti) * (1.0 - pc).ln())
                    }).sum::<f64>()
                })
            });
            scalar_out(total * red.scale(n), self.is_f32_data())
        };
        drop(p); drop(t);
        let requires_grad = self.requires_grad || target_t.requires_grad;
        let mut res = Tensor::from_op(out, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::BinaryCrossEntropyLoss(red), vec![self.clone(), target_t])));
        }
        Ok(res)
    }

    /// Binary Cross-Entropy with logits (differentiable, fused sigmoid — fully
    /// numerically stable even for saturating logits).
    #[pyo3(signature = (target, reduction = "mean"))]
    pub fn binary_cross_entropy_with_logits(&self, target: &Bound<'_, PyAny>, reduction: &str) -> PyResult<Self> {
        let red = Reduction::parse(reduction)?;
        let target_t = self.loss_target(target)?;
        let p = self.data_ptr.read().unwrap();
        let t = target_t.data_ptr.read().unwrap();
        let n = p.len() as f64;
        let shape = p.shape.clone();
        // stable form: max(x,0) - x*y + log(1 + exp(-|x|))
        let out = if red.is_none() {
            let v = p.with_slice_f64(|pd| {
                t.with_slice_f64(|td| {
                    pd.par_iter().zip(td.par_iter()).map(|(&xi, &yi)| {
                        xi.max(0.0) - xi * yi + (1.0 + (-xi.abs()).exp()).ln()
                    }).collect::<Vec<f64>>()
                })
            });
            Array::from_flat(v, shape)
        } else {
            let total = p.with_slice_f64(|pd| {
                t.with_slice_f64(|td| {
                    pd.par_iter().zip(td.par_iter()).map(|(&xi, &yi)| {
                        xi.max(0.0) - xi * yi + (1.0 + (-xi.abs()).exp()).ln()
                    }).sum::<f64>()
                })
            });
            scalar_out(total * red.scale(n), self.is_f32_data())
        };
        drop(p); drop(t);
        let requires_grad = self.requires_grad || target_t.requires_grad;
        let mut res = Tensor::from_op(out, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::BinaryCrossEntropyWithLogitsLoss(red), vec![self.clone(), target_t])));
        }
        Ok(res)
    }

    /// Torch-style alias of `binary_cross_entropy_with_logits`.
    #[pyo3(signature = (target, reduction = "mean"))]
    pub fn bce_with_logits_loss(&self, target: &Bound<'_, PyAny>, reduction: &str) -> PyResult<Self> {
        self.binary_cross_entropy_with_logits(target, reduction)
    }

    /// Cross-Entropy loss (differentiable).
    ///
    /// `target` is either integer class labels (one per row) or a matrix of
    /// soft probability targets with the same shape as the logits.
    #[pyo3(signature = (target, reduction = "mean", ignore_index = -100, weight = None))]
    pub fn cross_entropy_loss(
        &self,
        target: &Bound<'_, PyAny>,
        reduction: &str,
        ignore_index: i64,
        weight: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        let red = Reduction::parse(reduction)?;
        let logits_shape = self.data_ptr.read().unwrap().shape.clone();
        match crate::array::ml::nn::normalize_cross_entropy_target(target, &logits_shape)? {
            crate::array::ml::nn::CrossEntropyTarget::Labels(labels) => {
                self.cross_entropy_index(labels, red, ignore_index, weight)
            }
            crate::array::ml::nn::CrossEntropyTarget::Soft(target_array) => {
                if weight.is_some() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "weight is only supported with integer-label targets",
                    ));
                }
                // Preserve target autograd when the soft target is already a Tensor.
                let target_tensor = if let Ok(tensor) = target.extract::<PyRef<Tensor>>() {
                    tensor.clone()
                } else {
                    Tensor::from_op(target_array, false)
                };
                self.cross_entropy_soft(target_tensor, red)
            }
        }
    }

}

impl Tensor {
    fn cross_entropy_index(
        &self,
        labels: Vec<i64>,
        red: Reduction,
        ignore_index: i64,
        weight: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        let p = self.data_ptr.read().unwrap();
        let (rows, cols) = (p.nrows(), p.ncols());
        if labels.len() != rows {
            drop(p);
            return Err(pyo3::exceptions::PyValueError::new_err("labels len mismatch"));
        }
        if let Some(w) = &weight {
            if w.len() != cols {
                drop(p);
                return Err(pyo3::exceptions::PyValueError::new_err("weight len must equal number of classes"));
            }
        }
        for &l in &labels {
            if l != ignore_index && (l < 0 || l as usize >= cols) {
                drop(p);
                return Err(pyo3::exceptions::PyValueError::new_err("label out of range"));
            }
        }
        let (row_losses, valid, wsum) = p.with_slice_f64(|d| {
            let per_row: Vec<f64> = (0..rows).into_par_iter().map(|i| {
                let lbl = labels[i];
                if lbl == ignore_index {
                    0.0
                } else {
                    let s = i * cols;
                    let row = &d[s..s + cols];
                    let row_max = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let lse = row_max + row.iter().map(|&x| (x - row_max).exp()).sum::<f64>().ln();
                    let w = weight.as_ref().map_or(1.0, |wv| wv[lbl as usize]);
                    w * (lse - d[s + lbl as usize])
                }
            }).collect();
            let valid = labels.iter().filter(|&&l| l != ignore_index).count();
            let wsum: f64 = labels.iter()
                .map(|&l| if l == ignore_index { 0.0 } else { weight.as_ref().map_or(1.0, |wv| wv[l as usize]) })
                .sum();
            (per_row, valid, wsum)
        });
        drop(p);
        let total: f64 = row_losses.iter().sum();
        let divisor = match red {
            Reduction::Mean => {
                if weight.is_some() { wsum } else { valid as f64 }
            }
            _ => 1.0,
        };
        let out = if red.is_none() {
            Array::from_flat(row_losses, vec![rows])
        } else {
            scalar_out(total / divisor.max(1e-300), self.is_f32_data())
        };
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(out, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::CrossEntropyLoss { labels, ignore_index, weight, reduction: red }, vec![self.clone()])));
        }
        Ok(res)
    }

    fn cross_entropy_soft(&self, target_t: Tensor, red: Reduction) -> PyResult<Self> {
        {
            let p = self.data_ptr.read().unwrap();
            let td = target_t.data_ptr.read().unwrap();
            if p.shape != td.shape {
                drop(p); drop(td);
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "soft-target cross entropy requires target shape == logits shape",
                ));
            }
        }
        let p = self.data_ptr.read().unwrap();
        let t = target_t.data_ptr.read().unwrap();
        let (rows, cols) = (p.nrows(), p.ncols());
        let per_row: Vec<f64> = p.with_slice_f64(|d| {
            t.with_slice_f64(|td| {
                (0..rows).into_par_iter().map(|i| {
                    let s = i * cols;
                    let row = &d[s..s + cols];
                    let row_max = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let lse = row_max + row.iter().map(|&x| (x - row_max).exp()).sum::<f64>().ln();
                    let mut acc = 0.0;
                    for j in 0..cols {
                        let ptj = td[s + j];
                        if ptj != 0.0 {
                            acc += ptj * (lse - d[s + j]);
                        }
                    }
                    acc
                }).collect::<Vec<f64>>()
            })
        });
        drop(p); drop(t);
        let total: f64 = per_row.iter().sum();
        let out = if red.is_none() {
            Array::from_flat(per_row, vec![rows])
        } else {
            Array::from_flat(vec![total * red.scale(rows as f64)], vec![1])
        };
        let requires_grad = self.requires_grad || target_t.requires_grad;
        let mut res = Tensor::from_op(out, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::SoftCrossEntropyLoss(red), vec![self.clone(), target_t])));
        }
        Ok(res)
    }

}

#[pymethods]
impl Tensor {
    /// Negative log-likelihood on log-probabilities (differentiable).
    /// `labels` are integer class indices, one per row.
    #[pyo3(signature = (labels, ignore_index = -100, weight = None, reduction = "mean"))]
    pub fn nll_loss(&self, labels: Vec<i64>, ignore_index: i64, weight: Option<Vec<f64>>, reduction: &str) -> PyResult<Self> {
        let red = Reduction::parse(reduction)?;
        let p = self.data_ptr.read().unwrap();
        let (rows, cols) = (p.nrows(), p.ncols());
        if labels.len() != rows {
            drop(p);
            return Err(pyo3::exceptions::PyValueError::new_err("labels len mismatch"));
        }
        if let Some(w) = &weight {
            if w.len() != cols {
                drop(p);
                return Err(pyo3::exceptions::PyValueError::new_err("weight len must equal number of classes"));
            }
        }
        for &l in &labels {
            if l != ignore_index && (l < 0 || l as usize >= cols) {
                drop(p);
                return Err(pyo3::exceptions::PyValueError::new_err("label out of range"));
            }
        }
        let row_losses: Vec<f64> = p.with_slice_f64(|d| {
            (0..rows).into_par_iter().map(|i| {
                let lbl = labels[i];
                if lbl == ignore_index {
                    0.0
                } else {
                    let w = weight.as_ref().map_or(1.0, |wv| wv[lbl as usize]);
                    -w * d[i * cols + lbl as usize]
                }
            }).collect()
        });
        drop(p);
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
        let out = if red.is_none() {
            Array::from_flat(row_losses, vec![rows])
        } else {
            scalar_out(total / divisor, self.is_f32_data())
        };
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(out, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::NllLoss { labels, ignore_index, weight, reduction: red }, vec![self.clone()])));
        }
        Ok(res)
    }

    /// Kullback–Leibler divergence (differentiable). `self` holds log-probs
    /// of q; `target` holds probs of p. loss element = p * (log p - log q).
    #[pyo3(signature = (target, reduction = "batchmean"))]
    pub fn kl_div(&self, target: &Bound<'_, PyAny>, reduction: &str) -> PyResult<Self> {
        let divisor = match reduction {
            "none" | "sum" => 1.0,
            "mean" => {
                let p = self.data_ptr.read().unwrap();
                p.len() as f64
            }
            "batchmean" => {
                let p = self.data_ptr.read().unwrap();
                let b = if p.ndim() >= 2 { p.nrows() } else { p.len() };
                b as f64
            }
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "reduction must be 'none', 'mean', 'sum', or 'batchmean'",
                ))
            }
        };
        let none_out = reduction == "none";
        let target_t = self.loss_target(target)?;
        let p = self.data_ptr.read().unwrap();
        let t = target_t.data_ptr.read().unwrap();
        let shape = p.shape.clone();
        let out = if none_out {
            let v = p.with_slice_f64(|pd| {
                t.with_slice_f64(|td| {
                    pd.par_iter().zip(td.par_iter()).map(|(&xi, &pi)| {
                        if pi == 0.0 { 0.0 } else { pi * (pi.ln() - xi) }
                    }).collect::<Vec<f64>>()
                })
            });
            Array::from_flat(v, shape)
        } else {
            let total = p.with_slice_f64(|pd| {
                t.with_slice_f64(|td| {
                    pd.par_iter().zip(td.par_iter()).map(|(&xi, &pi)| {
                        if pi == 0.0 { 0.0 } else { pi * (pi.ln() - xi) }
                    }).sum::<f64>()
                })
            });
            scalar_out(total / divisor, self.is_f32_data())
        };
        drop(p); drop(t);
        let requires_grad = self.requires_grad || target_t.requires_grad;
        let mut res = Tensor::from_op(out, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::KlDivLoss(divisor), vec![self.clone(), target_t])));
        }
        Ok(res)
    }

}

impl Tensor {
    /// Resolve a loss target into a Tensor with the same shape as `self`
    /// (broadcasting the target up where numpy rules allow).
    fn loss_target(&self, target: &Bound<'_, PyAny>) -> PyResult<Self> {
        let t = Self::extract_tensor(target)?;
        let (same, self_shape) = {
            let p = self.data_ptr.read().unwrap();
            let td = t.data_ptr.read().unwrap();
            (p.shape == td.shape, p.shape.clone())
        };
        if same {
            return Ok(t);
        }
        let expanded = t.data_ptr.read().unwrap().broadcast_to(self_shape)?;
        let track = t.requires_grad && is_grad_enabled_internal();
        let mut out = Tensor::from_op(expanded, track);
        if track {
            // `Add` with a constant zero reduces the gradient back to the target's shape.
            let zero = Tensor::from_op(Array::from_flat(vec![0.0], vec![1]), false);
            out.node = Some(Arc::new(GraphNode::new(OpType::Add, vec![t, zero])));
        }
        Ok(out)
    }
}

#[pymethods]
impl Tensor {

    // ── Reduction Ops ────────────────────────────────────────────────────

    /// Sum all elements, returning a scalar Tensor with autograd support.
    /// `axis=` (numpy) and `dim=` (torch) are accepted aliases.
    #[pyo3(signature = (axis = None, dim = None, keepdims = false))]
    pub fn sum(&self, _py: Python<'_>, axis: Option<isize>, dim: Option<isize>, keepdims: bool) -> PyResult<Self> {
        let dim = merge_axis_dim(axis, dim)?;
        match dim {
            Some(axis) => self.reduce_axis(axis, keepdims, 0),
            None => {
                let d = self.data_ptr.read().unwrap();
                let total: f64 = d.sum_all();
                drop(d);
                let res_data = scalar_out(total, self.is_f32_data());
                let res_data = self.apply_keepdims(res_data, None, keepdims)?;
                let requires_grad = self.requires_grad;
                let mut res = Tensor::from_op(res_data, requires_grad);
                if is_grad_enabled_internal() && res.requires_grad {
                    res.node = Some(Arc::new(GraphNode::new(OpType::Sum, vec![self.clone()])));
                }
                Ok(res)
            }
        }
    }

    /// Mean of all elements, returning a scalar Tensor.
    /// `axis=` (numpy) and `dim=` (torch) are accepted aliases.
    #[pyo3(signature = (axis = None, dim = None, keepdims = false))]
    pub fn mean(&self, _py: Python<'_>, axis: Option<isize>, dim: Option<isize>, keepdims: bool) -> PyResult<Self> {
        let dim = merge_axis_dim(axis, dim)?;
        match dim {
            Some(axis) => self.reduce_axis(axis, keepdims, 1),
            None => {
                let d = self.data_ptr.read().unwrap();
                let n = d.len() as f64;
                let total: f64 = d.sum_all();
                drop(d);
                let res_data = scalar_out(total / n, self.is_f32_data());
                let res_data = self.apply_keepdims(res_data, None, keepdims)?;
                let requires_grad = self.requires_grad;
                let mut res = Tensor::from_op(res_data, requires_grad);
                if is_grad_enabled_internal() && res.requires_grad {
                    res.node = Some(Arc::new(GraphNode::new(OpType::Mean, vec![self.clone()])));
                }
                Ok(res)
            }
        }
    }

    /// Minimum value across all elements.
    /// `axis=` (numpy) and `dim=` (torch) are accepted aliases.
    #[pyo3(signature = (axis = None, dim = None, keepdims = false))]
    pub fn min(&self, _py: Python<'_>, axis: Option<isize>, dim: Option<isize>, keepdims: bool) -> PyResult<Self> {
        let dim = merge_axis_dim(axis, dim)?;
        match dim {
            Some(axis) => self.reduce_axis(axis, keepdims, 5),
            None => {
                let d = self.data_ptr.read().unwrap();
                if d.len() == 0 {
                    return Err(pyo3::exceptions::PyValueError::new_err("min: cannot operate on empty array"));
                }
                let val = d.min_no_axis();
                drop(d);
                let res_data = Array::from_flat(vec![val], vec![1]);
                let res_data = self.apply_keepdims(res_data, None, keepdims)?;
                self.finish_reduction(res_data, 5, None, keepdims)
            }
        }
    }

    /// Maximum value across all elements.
    /// `axis=` (numpy) and `dim=` (torch) are accepted aliases.
    #[pyo3(signature = (axis = None, dim = None, keepdims = false))]
    pub fn max(&self, _py: Python<'_>, axis: Option<isize>, dim: Option<isize>, keepdims: bool) -> PyResult<Self> {
        let dim = merge_axis_dim(axis, dim)?;
        match dim {
            Some(axis) => self.reduce_axis(axis, keepdims, 4),
            None => {
                let d = self.data_ptr.read().unwrap();
                if d.len() == 0 {
                    return Err(pyo3::exceptions::PyValueError::new_err("max: cannot operate on empty array"));
                }
                let val = d.max_no_axis();
                drop(d);
                let res_data = Array::from_flat(vec![val], vec![1]);
                let res_data = self.apply_keepdims(res_data, None, keepdims)?;
                self.finish_reduction(res_data, 4, None, keepdims)
            }
        }
    }


    /// Standard deviation of all elements.
    /// `axis=` (numpy) and `dim=` (torch) are accepted aliases.
    #[pyo3(signature = (axis = None, dim = None, keepdims = false))]
    pub fn std_dev(&self, _py: Python<'_>, axis: Option<isize>, dim: Option<isize>, keepdims: bool) -> PyResult<Self> {
        let dim = merge_axis_dim(axis, dim)?;
        match dim {
            Some(axis) => self.reduce_axis(axis, keepdims, 2),
            None => {
                let d = self.data_ptr.read().unwrap();
                let val = d.std_no_axis();
                drop(d);
                let res_data = Array::from_flat(vec![val], vec![1]);
                let res_data = self.apply_keepdims(res_data, None, keepdims)?;
                self.finish_reduction(res_data, 2, None, keepdims)
            }
        }
    }

    /// Variance of all elements.
    /// `axis=` (numpy) and `dim=` (torch) are accepted aliases.
    #[pyo3(signature = (axis = None, dim = None, keepdims = false))]
    pub fn variance(&self, _py: Python<'_>, axis: Option<isize>, dim: Option<isize>, keepdims: bool) -> PyResult<Self> {
        let dim = merge_axis_dim(axis, dim)?;
        match dim {
            Some(axis) => self.reduce_axis(axis, keepdims, 3),
            None => {
                let d = self.data_ptr.read().unwrap();
                let val = d.var_no_axis();
                drop(d);
                let res_data = Array::from_flat(vec![val], vec![1]);
                let res_data = self.apply_keepdims(res_data, None, keepdims)?;
                self.finish_reduction(res_data, 3, None, keepdims)
            }
        }
    }

    /// Index of maximum value along axis.
    /// `axis=` (numpy) and `dim=` (torch) are accepted aliases.
    #[pyo3(signature = (axis = None, dim = None, keepdims = false))]
    pub fn argmax(&self, _py: Python<'_>, axis: Option<isize>, dim: Option<isize>, keepdims: bool) -> PyResult<Self> {
        let dim = merge_axis_dim(axis, dim)?;
        match dim {
            Some(axis) => {
                let d = self.data_ptr.read().unwrap();
                if d.len() == 0 {
                    return Err(pyo3::exceptions::PyValueError::new_err("argmax: cannot operate on empty array"));
                }
                let resolved = resolve_axis(Some(axis), d.ndim())?;
                if let Some(axis_index) = resolved.filter(|_| d.ndim() > 2) {
                    let arr = reduce_nd_axis(&d, axis_index, keepdims, 6)?;
                    return Ok(Tensor::from_op(arr, false));
                }
                let vec_result = match resolved {
                    Some(0) => d.argmax_axis0()?,
                    Some(1) => d.argmax_axis1()?,
                    _ => return Err(pyo3::exceptions::PyValueError::new_err("axis must be 0 or 1")),
                };
                drop(d);
                let arr = self.apply_keepdims(vec_result.to_f64().into_array(), resolved, keepdims)?;
                Ok(Tensor::from_op(arr, false))
            }
            None => {
                let d = self.data_ptr.read().unwrap();
                if d.len() == 0 {
                    return Err(pyo3::exceptions::PyValueError::new_err("argmax: cannot operate on empty array"));
                }
                let val = d.argmax_no_axis();
                drop(d);
                let res_data = Array::from_flat(vec![val as f64], vec![1]);
                let res_data = self.apply_keepdims(res_data, None, keepdims)?;
                Ok(Tensor::from_op(res_data, false))
            }
        }
    }

    /// Index of minimum value along axis.
    /// `axis=` (numpy) and `dim=` (torch) are accepted aliases.
    #[pyo3(signature = (axis = None, dim = None, keepdims = false))]
    pub fn argmin(&self, _py: Python<'_>, axis: Option<isize>, dim: Option<isize>, keepdims: bool) -> PyResult<Self> {
        let dim = merge_axis_dim(axis, dim)?;
        match dim {
            Some(axis) => {
                let d = self.data_ptr.read().unwrap();
                if d.len() == 0 {
                    return Err(pyo3::exceptions::PyValueError::new_err("argmin: cannot operate on empty array"));
                }
                let resolved = resolve_axis(Some(axis), d.ndim())?;
                if let Some(axis_index) = resolved.filter(|_| d.ndim() > 2) {
                    let arr = reduce_nd_axis(&d, axis_index, keepdims, 7)?;
                    return Ok(Tensor::from_op(arr, false));
                }
                let vec_result = match resolved {
                    Some(0) => d.argmin_axis0()?,
                    Some(1) => d.argmin_axis1()?,
                    _ => return Err(pyo3::exceptions::PyValueError::new_err("axis must be 0 or 1")),
                };
                drop(d);
                let arr = self.apply_keepdims(vec_result.to_f64().into_array(), resolved, keepdims)?;
                Ok(Tensor::from_op(arr, false))
            }
            None => {
                let d = self.data_ptr.read().unwrap();
                if d.len() == 0 {
                    return Err(pyo3::exceptions::PyValueError::new_err("argmin: cannot operate on empty array"));
                }
                let val = d.argmin_no_axis();
                drop(d);
                let res_data = Array::from_flat(vec![val as f64], vec![1]);
                let res_data = self.apply_keepdims(res_data, None, keepdims)?;
                Ok(Tensor::from_op(res_data, false))
            }
        }
    }


    // ── Shape Ops ────────────────────────────────────────────────────────

    /// Reshape the tensor (zero-copy view for contiguous input).
    pub fn reshape(&self, new_shape: Vec<isize>) -> PyResult<Self> {
        let reshaped = self.data_ptr.read().unwrap().reshape(new_shape)?;
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(reshaped, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Reshape, vec![self.clone()])));
        }
        Ok(res)
    }

    /// Flatten to 1D (zero-copy view for contiguous input). Returns a Tensor.
    pub fn flatten(&self) -> PyResult<Self> {
        self.reshape(vec![-1])
    }

    /// Top-k elements. Returns (values_vector, indices). Torch default: largest=True.
    #[pyo3(signature = (k, largest = true))]
    pub fn topk(&self, k: usize, largest: bool) -> PyResult<(Vector, Vec<usize>)> {
        let d = self.data_ptr.read().unwrap();
        let (vals, idxs) = d.topk(k, largest)?;
        drop(d);
        Ok((Vector::new(vals), idxs))
    }

    /// Unique elements (sorted).
    pub fn unique(&self) -> Self {
        let d = self.data_ptr.read().unwrap();
        let result = d.unique();
        drop(d);
        Tensor::from_op(result, false)
    }

    /// Clamp values to minimum.
    pub fn clamp_min(&self, min: f64) -> Self {
        let result = self.data_ptr.read().unwrap().clamp(min, f64::INFINITY);
        self.record(result, OpType::Clamp(min, f64::INFINITY))
    }

    /// Clamp values to maximum.
    pub fn clamp_max(&self, max: f64) -> Self {
        let result = self.data_ptr.read().unwrap().clamp(f64::NEG_INFINITY, max);
        self.record(result, OpType::Clamp(f64::NEG_INFINITY, max))
    }

    /// Sign of each element (-1, 0, 1).
    pub fn sign(&self) -> Self {
        let signed = self.data_ptr.read().unwrap().map_elements(|x| x.signum());
        self.record(signed, OpType::ZeroGrad)
    }

    /// Negate all elements.
    pub fn neg(&self) -> Self {
        self.__neg__()
    }

    /// Reciprocal square root (1/sqrt(x)).
    pub fn rsqrt(&self) -> Self {
        let result = self.data_ptr.read().unwrap().map_elements(|x| 1.0 / x.sqrt());
        self.record(result, OpType::Pow(-0.5))
    }

    /// Elementwise remainder (fmod).
    pub fn fmod(&self, divisor: f64) -> Self {
        // d(x % c)/dx = 1 between the jumps.
        let result = self.data_ptr.read().unwrap().map_elements(|x| x % divisor);
        self.record(result, OpType::Identity)
    }

    /// Elementwise remainder (alias for fmod).
    pub fn remainder(&self, divisor: f64) -> Self {
        self.fmod(divisor)
    }

    /// Logical AND (elementwise, treats nonzero as true).
    pub fn logical_and(&self, other: &Tensor) -> Self {
        let a = self.data_ptr.read().unwrap();
        let b = other.data_ptr.read().unwrap();
        let a_flat = a.to_contiguous();
        let b_flat = b.to_contiguous();
        let ad = a_flat.flat_f64();
        let bd = b_flat.flat_f64();
        let result: Vec<f64> = ad.iter().zip(bd.iter()).map(|(&x, &y)| if x != 0.0 && y != 0.0 { 1.0 } else { 0.0 }).collect();
        let arr = Array::from_flat(result, a.shape_ref().to_vec());
        drop(a); drop(b);
        Tensor::from_op(arr, false)
    }

    /// Logical OR (elementwise).
    pub fn logical_or(&self, other: &Tensor) -> Self {
        let a = self.data_ptr.read().unwrap();
        let b = other.data_ptr.read().unwrap();
        let a_flat = a.to_contiguous();
        let b_flat = b.to_contiguous();
        let ad = a_flat.flat_f64();
        let bd = b_flat.flat_f64();
        let result: Vec<f64> = ad.iter().zip(bd.iter()).map(|(&x, &y)| if x != 0.0 || y != 0.0 { 1.0 } else { 0.0 }).collect();
        let arr = Array::from_flat(result, a.shape_ref().to_vec());
        drop(a); drop(b);
        Tensor::from_op(arr, false)
    }

    /// Logical NOT (elementwise).
    pub fn logical_not(&self) -> Self {
        let d = self.data_ptr.read().unwrap();
        let result = d.map_elements(|x| if x == 0.0 { 1.0 } else { 0.0 });
        drop(d);
        Tensor::from_op(result, false)
    }

    /// All elements nonzero.
    pub fn all(&self) -> bool {
        let d = self.data_ptr.read().unwrap();
        let result = d.to_contiguous().flat_f64().iter().all(|&x| x != 0.0);
        drop(d);
        result
    }

    /// Any element nonzero.
    pub fn any(&self) -> bool {
        let d = self.data_ptr.read().unwrap();
        let result = d.to_contiguous().flat_f64().iter().any(|&x| x != 0.0);
        drop(d);
        result
    }

    /// Flat indices of the non-zero elements, as a `VectorInt`.
    pub fn nonzero(&self) -> crate::vector::core::VectorInt {
        let d = self.data_ptr.read().unwrap();
        let result = d.nonzero();
        drop(d);
        result
    }

    /// Transpose the last two dimensions (zero-copy view).
    pub fn transpose(&self) -> Self {
        let t = self.data_ptr.read().unwrap().transpose_internal();
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(t, requires_grad);
        if is_grad_enabled_internal() && res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Transpose, vec![self.clone()])));
        }
        res
    }

    /// Alias for transpose (PyTorch-style).
    #[pyo3(name = "t")]
    pub fn t_py(&self) -> Self {
        self.transpose()
    }

    // ── Display ──────────────────────────────────────────────────────────

    pub fn __repr__(&self) -> String {
        let arr_repr = self.data_ptr.read().unwrap().__repr__();
        let grad_suffix = if self.requires_grad { ", requires_grad=true" } else { "" };
        // Strip "Array(" prefix and ")" suffix
        let inner = arr_repr.strip_prefix("Array(").unwrap_or(&arr_repr);
        let inner = if inner.ends_with(')') { &inner[..inner.len()-1] } else { inner };
        // For scalar (no brackets in inner), show as tensor(0.0)
        // For arrays (has brackets), show as tensor([...])
        if inner.starts_with('[') {
            format!("tensor({}{})", inner, grad_suffix)
        } else {
            format!("tensor({}{})", inner, grad_suffix)
        }
    }

    // ── Static Constructors ──────────────────────────────────────────────

    #[staticmethod]
    #[pyo3(signature = (*shape, requires_grad = false, **kwargs))]
    pub fn zeros(shape: Vec<usize>, requires_grad: bool, kwargs: Option<&Bound<'_, pyo3::types::PyDict>>) -> PyResult<Self> {
        crate::alloc::checked_len(&shape)?;
        let mut arr = Array::zeros_internal(&shape);
        if let Some(kw) = kwargs {
            if let Ok(Some(dt)) = kw.get_item("dtype") {
                arr = arr.apply_dtype(Some(&dt.extract::<String>()?))?;
            }
        }
        Ok(Tensor::from_op(arr, requires_grad))
    }

    #[staticmethod]
    #[pyo3(signature = (*shape, requires_grad = false, **kwargs))]
    pub fn ones(shape: Vec<usize>, requires_grad: bool, kwargs: Option<&Bound<'_, pyo3::types::PyDict>>) -> PyResult<Self> {
        crate::alloc::checked_len(&shape)?;
        let mut arr = Array::ones_internal(&shape);
        if let Some(kw) = kwargs {
            if let Ok(Some(dt)) = kw.get_item("dtype") {
                arr = arr.apply_dtype(Some(&dt.extract::<String>()?))?;
            }
        }
        Ok(Tensor::from_op(arr, requires_grad))
    }

    #[staticmethod]
    #[pyo3(signature = (*shape, requires_grad = false, **kwargs))]
    pub fn randn(shape: Vec<usize>, requires_grad: bool, kwargs: Option<&Bound<'_, pyo3::types::PyDict>>) -> PyResult<Self> {
        let seed = kwargs
            .and_then(|kw| kw.get_item("seed").ok().flatten())
            .and_then(|v| v.extract::<u64>().ok());
        let mut arr = match seed {
            Some(s) => Array::randn_seeded(shape, s)?,
            None => Array::randn(shape, None)?,
        };
        if let Some(kw) = kwargs {
            if let Ok(Some(dt)) = kw.get_item("dtype") {
                arr = arr.apply_dtype(Some(&dt.extract::<String>()?))?;
            }
        }
        Ok(Tensor::from_op(arr, requires_grad))
    }

    /// Trace of a square matrix (sum of diagonal elements).
    ///
    /// A float, or a differentiable one-element Tensor when this Tensor tracks gradients.
    pub fn trace(&self, py: Python<'_>) -> PyResult<PyObject> {
        let value = self.data_ptr.read().unwrap().trace()?;
        self.scalar_result(py, value, OpType::Trace)
    }

    /// Determinant of a square matrix.
    ///
    /// A float, or a differentiable one-element Tensor when this Tensor tracks gradients.
    /// The gradient at a singular matrix is reported as NaN.
    pub fn det(&self, py: Python<'_>) -> PyResult<PyObject> {
        let a = self.data();
        let value = py.allow_threads(|| a.det_internal())?;
        self.scalar_result(py, value, OpType::Det)
    }

    // Reject operations that currently return detached Array/scalar values.
    // A valid backward rule is required before exposing them to autograd.
    fn require_linalg_no_grad(&self, operation: &str) -> PyResult<()> {
        if self.requires_grad && is_grad_enabled_internal() {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
                "Tensor.{} does not support autograd; detach the Tensor before calling it",
                operation
            )));
        }
        Ok(())
    }

    /// Frobenius norm: sqrt of the sum of squares of all elements.
    ///
    /// A float, or a differentiable one-element Tensor when this Tensor tracks gradients.
    pub fn norm_frobenius(&self, py: Python<'_>) -> PyResult<PyObject> {
        let value = self.data_ptr.read().unwrap().norm_frobenius();
        self.scalar_result(py, value, OpType::Norm)
    }

    /// L2 norm of the flattened elements.
    ///
    /// A float, or a differentiable one-element Tensor when this Tensor tracks gradients.
    pub fn norm(&self, py: Python<'_>) -> PyResult<PyObject> {
        let value = self.data_ptr.read().unwrap().norm();
        self.scalar_result(py, value, OpType::Norm)
    }

    /// Population standard deviation of all elements.
    pub fn pop_std_dev(&self) -> f64 {
        self.data_ptr.read().unwrap().pop_std_dev()
    }

    /// Population variance of all elements.
    pub fn pop_variance(&self) -> f64 {
        self.data_ptr.read().unwrap().pop_variance()
    }

    /// Element-wise base-2 logarithm.
    pub fn log2(&self) -> Self {
        let result = self.data_ptr.read().unwrap().log2();
        self.record(result, OpType::Log2)
    }

    /// Matrix inverse (releases the GIL while computing).
    ///
    /// An Array, or a differentiable Tensor when this Tensor tracks gradients.
    pub fn inv(&self, py: Python<'_>) -> PyResult<PyObject> {
        let a = self.data();
        let out = py.allow_threads(|| a.inv_internal())?;
        if self.tracks_grad() {
            Ok(self.record(out, OpType::Inv).into_pyobject(py)?.into_any().unbind())
        } else {
            Ok(out.into_pyobject(py)?.into_any().unbind())
        }
    }

    /// Sign and natural log of the absolute value of the determinant.
    ///
    /// When this Tensor tracks gradients, the log is a differentiable Tensor.
    pub fn slogdet(&self, py: Python<'_>) -> PyResult<(f64, PyObject)> {
        let a = self.data();
        let (sign, logabs) = py.allow_threads(|| a.slogdet_internal())?;
        Ok((sign, self.scalar_result(py, logabs, OpType::LogAbsDet)?))
    }

    /// Solve the linear system Ax = b for x.
    ///
    /// Returns a differentiable Tensor when `self` or `b` tracks gradients.
    pub fn solve<'py>(&self, b: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = b.py();
        let b_tensor = b.extract::<PyRef<Tensor>>().ok().map(|t| t.clone());
        let tracking = self.tracks_grad() || b_tensor.as_ref().is_some_and(Tensor::tracks_grad);
        let a = self.data();
        if !tracking {
            return a.solve_py(b);
        }
        let rhs = match b_tensor {
            Some(t) => t,
            None => {
                let arr = if let Ok(v) = b.extract::<PyRef<Vector>>() {
                    Array::from_flat(v.copy_to_vec(), vec![v.len_internal()])
                } else {
                    crate::array::linalg::linalg::coerce_array(b)?
                };
                Tensor::from_op(arr, false)
            }
        };
        let rhs_data = rhs.data();
        let out = py.allow_threads(|| a.solve_internal(&rhs_data))?;
        let mut res = Tensor::from_op(out, true);
        res.node = Some(Arc::new(GraphNode::new(OpType::Solve, vec![self.clone(), rhs])));
        Ok(res.into_pyobject(py)?.into_any())
    }

    /// Singular value decomposition.
    #[pyo3(signature = (full_matrices = false, compute_uv = true))]
    pub fn svd(&self, py: Python<'_>, full_matrices: bool, compute_uv: bool) -> PyResult<PyObject> {
        self.require_linalg_no_grad("svd")?;
        let guard = self.data_ptr.read().unwrap();
        let a: &Array = &*guard;
        a.svd(py, full_matrices, compute_uv)
    }

    /// Eigenvalues/eigenvectors of a symmetric matrix.
    pub fn eigh(&self, py: Python<'_>) -> PyResult<(Vector, Array)> {
        self.require_linalg_no_grad("eigh")?;
        let guard = self.data_ptr.read().unwrap();
        let a: &Array = &*guard;
        a.eigh(py)
    }

    /// QR decomposition; `mode` is "reduced" (default) or "complete".
    #[pyo3(signature = (mode = "reduced"))]
    pub fn qr(&self, py: Python<'_>, mode: &str) -> PyResult<(Array, Array)> {
        self.require_linalg_no_grad("qr")?;
        let guard = self.data_ptr.read().unwrap();
        let a: &Array = &*guard;
        a.qr(py, mode)
    }

    /// Cholesky decomposition of a positive-definite symmetric matrix.
    ///
    /// An Array, or a differentiable Tensor when this Tensor tracks gradients.
    /// Only the lower triangle of the input is read; its gradient is symmetric.
    pub fn cholesky(&self, py: Python<'_>) -> PyResult<PyObject> {
        let a = self.data();
        let out = py.allow_threads(|| a.cholesky_internal())?;
        if self.tracks_grad() {
            Ok(self.record(out, OpType::Cholesky).into_pyobject(py)?.into_any().unbind())
        } else {
            Ok(out.into_pyobject(py)?.into_any().unbind())
        }
    }

    // ── Comparison operators → ArrayBool ─────────────────────────────────
    // Python resolves operator dunders on the *type*, so __getattr__ never
    // catches them. Named methods (tensor.gt) already delegate via __getattr__;
    // these wire the operators (tensor > 0.5) to the same ArrayBool kernels.

    fn __gt__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.compare(rhs, Cmp::Gt)
    }

    fn __lt__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.compare(rhs, Cmp::Lt)
    }

    fn __ge__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.compare(rhs, Cmp::Ge)
    }

    fn __le__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.compare(rhs, Cmp::Le)
    }

    fn __eq__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.compare(rhs, Cmp::Eq)
    }

    fn __ne__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.compare(rhs, Cmp::Ne)
    }

    /// Dynamic fallback to underlying Array for utilities, layout info, and interop methods
    pub fn __getattr__<'py>(&self, py: Python<'py>, name: &str) -> PyResult<PyObject> {
        if self.tracks_grad() && DETACHING_ARRAY_METHODS.contains(&name) {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
                "Tensor.{name} does not support autograd and would silently drop the gradient; \
                 call detach() first"
            )));
        }
        let arr = self.data();
        let py_arr = Bound::new(py, arr)?;
        py_arr.getattr(name).map(|attr| attr.into_any().unbind()).map_err(|_| {
            pyo3::exceptions::PyAttributeError::new_err(
                format!("'Tensor' object has no attribute '{}'", name))
        })
    }
}


impl Tensor {
    /// Compare against a scalar / Array / Tensor / Vector, returning an
    /// ArrayBool via the same kernels Array uses. Tensor-vs-Tensor unwraps
    /// both underlying Arrays.
    fn compare(&self, rhs: &Bound<'_, PyAny>, op: Cmp) -> PyResult<PyObject> {
        let py = rhs.py();
        let arr = self.data_ptr.read().unwrap().clone();
        if let Ok(t) = rhs.extract::<PyRef<Tensor>>() {
            let other = t.data_ptr.read().unwrap().clone();
            let mask = arr.cmp_array_bool(&other, op)?;
            return Ok(mask.into_pyobject(py)?.into_any().into());
        }
        let mask = arr.cmp_any_bool(rhs, op)?;
        Ok(mask.into_pyobject(py)?.into_any().into())
    }

    /// `base ** exponent` with gradients for both operands.
    fn pow_tensor(base: Tensor, exponent: Tensor) -> PyResult<Tensor> {
        let out = base.data().broadcast_op(&exponent.data(), |x, e| x.powf(e), "**")?;
        let track = (base.requires_grad || exponent.requires_grad) && is_grad_enabled_internal();
        let mut res = Tensor::from_op(out, track);
        if track {
            res.node = Some(Arc::new(GraphNode::new(OpType::PowTensor, vec![base, exponent])));
        }
        Ok(res)
    }

    fn extract_tensor(other: &Bound<'_, PyAny>) -> PyResult<Tensor> {
        if let Ok(t) = other.extract::<PyRef<Tensor>>() {
            Ok(t.clone())
        } else if let Ok(arr) = other.extract::<PyRef<Array>>() {
            Ok(Tensor::from_op(arr.clone(), false))
        } else if let Ok(v) = other.extract::<PyRef<Vector>>() {
            let d = v.with_slice(|s| s.to_vec());
            Ok(Tensor::from_op(Array::from_flat(d, vec![v.len_internal()]), false))
        } else if let Ok(v32) = other.extract::<PyRef<crate::vector::Vector32>>() {
            let d = v32.with_slice(|s| s.to_vec());
            Ok(Tensor::from_op(Array::from_flat_f32(d, vec![v32.len_internal()]), false))
        } else if let Ok(s) = other.extract::<f64>() {
            Ok(Tensor::from_op(Array::from_flat(vec![s], vec![1]), false))
        } else if let Ok(arr) = Array::new(other.clone(), None) {
            Ok(Tensor::from_op(arr, false))
        } else {
            Err(pyo3::exceptions::PyTypeError::new_err("Expected Tensor, Array, Vector, Vector32, scalar, or sequence"))
        }
    }

    
    fn extract_array_from_any(data: &Bound<'_, PyAny>) -> PyResult<Array> {
        if let Ok(arr) = data.extract::<PyRef<Array>>() {
            Ok(arr.clone())
        } else {
            // Fallback to Array sequence parser matching
            Array::new(data.clone(), None)
        }
    }

    fn backward_step(&self) {
        let node = match &self.node {
            Some(n) => n,
            None => return,
        };

        let grad = match self.grad.lock().unwrap().clone() {
            Some(g) => g,
            None => return,
        };

        match node.op {
            OpType::Add => {
                for input in &node.inputs {
                    if input.requires_grad {
                        input.accumulate_grad(&grad);
                    }
                }
            }
            OpType::Sub => {
                if node.inputs[0].requires_grad {
                    node.inputs[0].accumulate_grad(&grad);
                }
                if node.inputs[1].requires_grad {
                    let neg_grad = grad.map_elements(|x| -x);
                    node.inputs[1].accumulate_grad(&neg_grad);
                }
            }
            OpType::Mul => {
                if node.inputs[0].requires_grad {
                    let b_data = node.inputs[1].data_ptr.read().unwrap();
                    let ig = grad.mul_array_elementwise(&b_data).unwrap();
                    drop(b_data);
                    node.inputs[0].accumulate_grad(&ig);
                }
                if node.inputs[1].requires_grad {
                    let a_data = node.inputs[0].data_ptr.read().unwrap();
                    let ig = grad.mul_array_elementwise(&a_data).unwrap();
                    drop(a_data);
                    node.inputs[1].accumulate_grad(&ig);
                }
            }
            OpType::Div => {
                let a = &node.inputs[0];
                let b = &node.inputs[1];
                if a.requires_grad {
                    let b_data = b.data_ptr.read().unwrap();
                    let da = grad.div_array_elementwise(&b_data).unwrap();
                    drop(b_data);
                    a.accumulate_grad(&da);
                }
                if b.requires_grad {
                    let a_data = a.data_ptr.read().unwrap();
                    let b_data = b.data_ptr.read().unwrap();
                    let b_sq = b_data.mul_array_elementwise(&b_data).unwrap();
                    let b_sq_eps = b_sq.map_elements(|x| x + 1e-15);
                    let neg_grad_a = grad.map_elements(|x| -x).mul_array_elementwise(&a_data).unwrap();
                    let db = neg_grad_a.div_array_elementwise(&b_sq_eps).unwrap();
                    drop(a_data); drop(b_data);
                    b.accumulate_grad(&db);
                }
            }
            OpType::MatMul => {
                let a = &node.inputs[0];
                let b = &node.inputs[1];
                let a_nd = a.data_ptr.read().unwrap().ndim();
                let b_nd = b.data_ptr.read().unwrap().ndim();
                if a.requires_grad {
                    let res: PyResult<Array> = (|| {
                        if a_nd == 1 && b_nd == 1 {
                            let bd = b.data_ptr.read().unwrap();
                            let g = grad.to_vec_f64()[0];
                            let scale = if bd.is_f32() {
                                Array::full_internal_f32(&bd.shape, g as f32)
                            } else {
                                Array::full_internal(&bd.shape, g)
                            };
                            bd.mul_array_elementwise(&scale)
                        } else if b_nd == 1 && a_nd == 2 {
                            // grad_a = outer(grad, b): (m,1) @ (1,n)
                            let bd = b.data_ptr.read().unwrap();
                            let gc = grad.reshape(vec![grad.len() as isize, 1])?;
                            let br = bd.reshape(vec![1, bd.shape[0] as isize])?;
                            gc.matmul_array(&br)
                        } else {
                            let bd = b.data_ptr.read().unwrap();
                            grad.matmul_array(&bd.transpose_internal())
                        }
                    })();
                    if let Ok(ig) = res {
                        a.accumulate_grad(&ig);
                    }
                }
                if b.requires_grad {
                    let res: PyResult<Array> = (|| {
                        if a_nd == 1 && b_nd == 1 {
                            let ad = a.data_ptr.read().unwrap();
                            let g = grad.to_vec_f64()[0];
                            let scale = if ad.is_f32() {
                                Array::full_internal_f32(&ad.shape, g as f32)
                            } else {
                                Array::full_internal(&ad.shape, g)
                            };
                            ad.mul_array_elementwise(&scale)
                        } else if a_nd == 1 && b_nd == 2 {
                            // grad_b = outer(a, grad): (n,1) @ (1,m)
                            let ad = a.data_ptr.read().unwrap();
                            let ac = ad.reshape(vec![ad.shape[0] as isize, 1])?;
                            let gr = grad.reshape(vec![1, grad.len() as isize])?;
                            ac.matmul_array(&gr)
                        } else {
                            let ad = a.data_ptr.read().unwrap();
                            ad.transpose_internal().matmul_array(&grad)
                        }
                    })();
                    if let Ok(ig) = res {
                        b.accumulate_grad(&ig);
                    }
                }
            }
            OpType::Sigmoid => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let d = input.data_ptr.read().unwrap();
                    let deriv = d.sigmoid_deriv();
                    drop(d);
                    let ig = grad.mul_array_elementwise(&deriv).unwrap();
                    input.accumulate_grad(&ig);
                }
            }
            OpType::ReLU => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let d = input.data_ptr.read().unwrap();
                    let deriv = d.relu_deriv();
                    drop(d);
                    let ig = grad.mul_array_elementwise(&deriv).unwrap();
                    input.accumulate_grad(&ig);
                }
            }
            OpType::Sum => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let grad_val = grad.to_vec_f64()[0];
                    let d = input.data_ptr.read().unwrap();
                    let shape = d.shape.clone();
                    let is_f32 = d.is_f32();
                    drop(d);
                    let ig = if is_f32 {
                        Array::full_internal_f32(&shape, grad_val as f32)
                    } else {
                        Array::full_internal(&shape, grad_val)
                    };
                    input.accumulate_grad(&ig);
                }
            }
            OpType::Mean => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let d = input.data_ptr.read().unwrap();
                    let n = d.len() as f64;
                    let shape = d.shape.clone();
                    let is_f32 = d.is_f32();
                    drop(d);
                    let grad_val = grad.to_vec_f64()[0] / n;
                    let ig = if is_f32 {
                        Array::full_internal_f32(&shape, grad_val as f32)
                    } else {
                        Array::full_internal(&shape, grad_val)
                    };
                    input.accumulate_grad(&ig);
                }
            }
            OpType::Exp => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let d = input.data_ptr.read().unwrap();
                    let exp_x = d.exp();
                    drop(d);
                    let ig = grad.mul_array_elementwise(&exp_x).unwrap();
                    input.accumulate_grad(&ig);
                }
            }
            OpType::Log => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let d = input.data_ptr.read().unwrap();
                    let recip = d.map_elements(|x| 1.0 / (x + 1e-15));
                    drop(d);
                    let ig = grad.mul_array_elementwise(&recip).unwrap();
                    input.accumulate_grad(&ig);
                }
            }
            OpType::Tanh => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let d = input.data_ptr.read().unwrap();
                    let tanh_x = d.tanh();
                    drop(d);
                    let deriv = tanh_x.map_elements(|t| 1.0 - t * t);
                    let ig = grad.mul_array_elementwise(&deriv).unwrap();
                    input.accumulate_grad(&ig);
                }
            }
            OpType::Sin => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let d = input.data_ptr.read().unwrap();
                    let cos_x = d.cos();
                    drop(d);
                    let ig = grad.mul_array_elementwise(&cos_x).unwrap();
                    input.accumulate_grad(&ig);
                }
            }
            OpType::Cos => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let d = input.data_ptr.read().unwrap();
                    let sin_x = d.sin();
                    drop(d);
                    let neg_sin = sin_x.map_elements(|x| -x);
                    let ig = grad.mul_array_elementwise(&neg_sin).unwrap();
                    input.accumulate_grad(&ig);
                }
            }
            OpType::Identity => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let (dtype, is_f32) = {
                        let d = input.data_ptr.read().unwrap();
                        (d.dtype.clone(), d.is_f32())
                    };
                    if grad.is_f32() == is_f32 {
                        input.accumulate_grad(&grad);
                    } else {
                        input.accumulate_grad(&grad.cast_numeric(&dtype).unwrap());
                    }
                }
            }
            OpType::Index(ref positions) => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let (shape, len, is_f32) = {
                        let d = input.data_ptr.read().unwrap();
                        (d.shape.clone(), d.len(), d.is_f32())
                    };
                    let mut full = vec![0.0; len];
                    // `+=` because an index may select an element more than once.
                    for (&p, g) in positions.iter().zip(grad.to_vec_f64()) {
                        full[p] += g;
                    }
                    let full = Array::from_flat(full, shape);
                    let full = if is_f32 { full.to_f32().unwrap_or(full) } else { full };
                    input.accumulate_grad(&full);
                }
            }
            OpType::ZeroGrad => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let zeros = input.data_ptr.read().unwrap().map_elements(|_| 0.0);
                    input.accumulate_grad(&zeros);
                }
            }
            OpType::Log2 => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let x = input.data_ptr.read().unwrap().clone();
                    let local = x.map_elements(|v| 1.0 / (v * std::f64::consts::LN_2));
                    if let Ok(ig) = grad.mul_array_elementwise(&local) {
                        let ig = if x.is_f32() { ig.to_f32().unwrap_or(ig) } else { ig };
                        input.accumulate_grad(&ig);
                    }
                }
            }
            OpType::ReverseAxes => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    input.accumulate_grad(&grad.transpose_full_internal().to_contiguous());
                }
            }
            OpType::Neg => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let ig = grad.map_elements(|x| -x);
                    input.accumulate_grad(&ig);
                }
            }
            OpType::Abs => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let d = input.data_ptr.read().unwrap();
                    let sign = d.map_elements(|x| if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 });
                    drop(d);
                    let ig = grad.mul_array_elementwise(&sign).unwrap();
                    input.accumulate_grad(&ig);
                }
            }
            OpType::Sqrt => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let d = input.data_ptr.read().unwrap();
                    let deriv = d.sqrt_deriv();
                    drop(d);
                    let ig = grad.mul_array_elementwise(&deriv).unwrap();
                    input.accumulate_grad(&ig);
                }
            }
            OpType::Clamp(min, max) => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let d = input.data_ptr.read().unwrap();
                    let deriv = d.clamp_deriv(min, max);
                    drop(d);
                    let ig = grad.mul_array_elementwise(&deriv).unwrap();
                    input.accumulate_grad(&ig);
                }
            }
            OpType::LeakyReLU(alpha) => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let d = input.data_ptr.read().unwrap();
                    let deriv = d.leaky_relu_deriv(alpha);
                    drop(d);
                    let ig = grad.mul_array_elementwise(&deriv).unwrap();
                    input.accumulate_grad(&ig);
                }
            }
            OpType::GELU => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let d = input.data_ptr.read().unwrap();
                    let deriv = d.gelu_deriv();
                    drop(d);
                    let ig = grad.mul_array_elementwise(&deriv).unwrap();
                    input.accumulate_grad(&ig);
                }
            }
            OpType::Swish => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let d = input.data_ptr.read().unwrap();
                    let deriv = d.swish_deriv();
                    drop(d);
                    let ig = grad.mul_array_elementwise(&deriv).unwrap();
                    input.accumulate_grad(&ig);
                }
            }
            OpType::Softmax => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let d = input.data_ptr.read().unwrap();
                    let sm = d.softmax();
                    drop(d);
                    let ig = sm.softmax_jvp(&grad);
                    input.accumulate_grad(&ig);
                }
            }
            OpType::LogSoftmax => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let d = input.data_ptr.read().unwrap();
                    let ls = d.log_softmax();
                    drop(d);
                    let ig = ls.log_softmax_deriv(&grad);
                    input.accumulate_grad(&ig);
                }
            }
            OpType::MseLoss(red) => {
                // ∂loss/∂pred = 2*(pred - target) * scale
                // grad is scalar (upstream) for mean/sum, elementwise for none
                let pred = &node.inputs[0];
                let target = &node.inputs[1];
                if pred.requires_grad || target.requires_grad {
                    let p = pred.data_ptr.read().unwrap();
                    let t = target.data_ptr.read().unwrap();
                    let n = p.len() as f64;
                    let s = red.scale(n);
                    let diff = p.sub_array(&t).unwrap();
                    drop(p); drop(t);
                    let local_grad = diff.map_elements(|x| 2.0 * x * s);
                    let ig = grad.mul_array_elementwise(&local_grad).unwrap();
                    if pred.requires_grad {
                        pred.accumulate_grad(&ig);
                    }
                    if target.requires_grad {
                        target.accumulate_grad(&ig.map_elements(|x| -x));
                    }
                }
            }
            OpType::MaeLoss(red) => {
                // ∂loss/∂pred = sign(pred - target) * scale
                let pred = &node.inputs[0];
                let target = &node.inputs[1];
                if pred.requires_grad || target.requires_grad {
                    let p = pred.data_ptr.read().unwrap();
                    let t = target.data_ptr.read().unwrap();
                    let n = p.len() as f64;
                    let s = red.scale(n);
                    let diff = p.sub_array(&t).unwrap();
                    drop(p); drop(t);
                    let local_grad = diff.map_elements(|x| if x > 0.0 { s } else if x < 0.0 { -s } else { 0.0 });
                    let ig = grad.mul_array_elementwise(&local_grad).unwrap();
                    if pred.requires_grad {
                        pred.accumulate_grad(&ig);
                    }
                    if target.requires_grad {
                        target.accumulate_grad(&ig.map_elements(|x| -x));
                    }
                }
            }
            OpType::HuberLoss(delta, red) => {
                // ∂loss/∂pred = (pred-target)/delta*scale if |e|≤delta, else sign*scale
                // (PyTorch convention — must mirror the forward at huber_loss)
                let pred = &node.inputs[0];
                let target = &node.inputs[1];
                if pred.requires_grad || target.requires_grad {
                    let p = pred.data_ptr.read().unwrap();
                    let t = target.data_ptr.read().unwrap();
                    let n = p.len() as f64;
                    let s = red.scale(n);
                    let diff = p.sub_array(&t).unwrap();
                    drop(p); drop(t);
                    let local_grad = diff.map_elements(|e| {
                        if e.abs() <= delta { e / delta * s } else { e.signum() * s }
                    });
                    let ig = grad.mul_array_elementwise(&local_grad).unwrap();
                    if pred.requires_grad {
                        pred.accumulate_grad(&ig);
                    }
                    if target.requires_grad {
                        target.accumulate_grad(&ig.map_elements(|x| -x));
                    }
                }
            }
            OpType::BinaryCrossEntropyLoss(red) => {
                // ∂loss/∂pred = (-target/p + (1-target)/(1-p)) * scale
                let pred = &node.inputs[0];
                let target = &node.inputs[1];
                if pred.requires_grad {
                    let p = pred.data_ptr.read().unwrap();
                    let t = target.data_ptr.read().unwrap();
                    let eps = 1e-15;
                    let n = p.len() as f64;
                    let s = red.scale(n);
                    let shape = p.shape.clone();
                    let local_data: Vec<f64> = p.with_slice_f64(|pd| {
                        t.with_slice_f64(|td| {
                            pd.par_iter().zip(td.par_iter()).map(|(&pi, &ti)| {
                                let pc = pi.clamp(eps, 1.0 - eps);
                                (-ti / pc + (1.0 - ti) / (1.0 - pc)) * s
                            }).collect()
                        })
                    });
                    drop(p); drop(t);
                    let local_grad = Array::from_flat(local_data, shape);
                    let ig = grad.mul_array_elementwise(&local_grad).unwrap();
                    pred.accumulate_grad(&ig);
                }
                // ∂loss/∂target = (ln(1-p) - ln(p)) * scale
                if target.requires_grad {
                    let p = pred.data_ptr.read().unwrap();
                    let s = red.scale(p.len() as f64);
                    let local_grad = p.map_elements(move |v| {
                        let v = v.clamp(1e-15, 1.0 - 1e-15);
                        ((1.0 - v).ln() - v.ln()) * s
                    });
                    drop(p);
                    target.accumulate_grad(&grad.mul_array_elementwise(&local_grad).unwrap());
                }
            }
            OpType::BinaryCrossEntropyWithLogitsLoss(red) => {
                // ∂loss/∂logit = (sigmoid(logit) - target) * scale  (fused, stable)
                let pred = &node.inputs[0];
                let target = &node.inputs[1];
                if pred.requires_grad {
                    let p = pred.data_ptr.read().unwrap();
                    let t = target.data_ptr.read().unwrap();
                    let n = p.len() as f64;
                    let s = red.scale(n);
                    let shape = p.shape.clone();
                    let local_data: Vec<f64> = p.with_slice_f64(|pd| {
                        t.with_slice_f64(|td| {
                            pd.par_iter().zip(td.par_iter()).map(|(&xi, &yi)| {
                                let si = 1.0 / (1.0 + (-xi).exp());
                                (si - yi) * s
                            }).collect()
                        })
                    });
                    drop(p); drop(t);
                    let local_grad = Array::from_flat(local_data, shape);
                    let ig = grad.mul_array_elementwise(&local_grad).unwrap();
                    pred.accumulate_grad(&ig);
                }
                // ∂loss/∂target = -logit * scale
                if target.requires_grad {
                    let p = pred.data_ptr.read().unwrap();
                    let s = red.scale(p.len() as f64);
                    let local_grad = p.map_elements(move |x| -x * s);
                    drop(p);
                    target.accumulate_grad(&grad.mul_array_elementwise(&local_grad).unwrap());
                }
            }
            OpType::CrossEntropyLoss { ref labels, ignore_index, ref weight, reduction } => {
                // ∂loss/∂logit_ij = factor_i * w_j * (softmax_j - one_hot_j)
                // factor_i carries the upstream grad (scalar for mean/sum,
                // per-row for none) and the reduction divisor.
                let pred = &node.inputs[0];
                if pred.requires_grad {
                    let d = pred.data_ptr.read().unwrap();
                    let (rows, cols) = (d.nrows(), d.ncols());
                    let raw = d.to_vec_f64();
                    let shape = d.shape.clone();
                    drop(d);
                    let divisor = match reduction {
                        Reduction::Mean => {
                            if let Some(w) = weight {
                                labels.iter().map(|&l| if l == ignore_index { 0.0 } else { w[l as usize] })
                                    .sum::<f64>().max(1e-300)
                            } else {
                                labels.iter().filter(|&&l| l != ignore_index).count().max(1) as f64
                            }
                        }
                        _ => 1.0,
                    };
                    let gdata = grad.to_vec_f64();
                    let mut local_data = vec![0.0f64; rows * cols];
                    for (i, &lbl) in labels.iter().enumerate() {
                        if lbl == ignore_index {
                            continue;
                        }
                        let s = i * cols;
                        let row = &raw[s..s + cols];
                        let row_max = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                        let exp_sum: f64 = row.iter().map(|&x| (x - row_max).exp()).sum();
                        let w = weight.as_ref().map_or(1.0, |wv| wv[lbl as usize]);
                        let gf = match reduction {
                            Reduction::None_ => gdata[i],
                            _ => gdata[0],
                        } * w / divisor;
                        for j in 0..cols {
                            let smj = (raw[s + j] - row_max).exp() / exp_sum;
                            let target_j = if j == lbl as usize { 1.0 } else { 0.0 };
                            local_data[s + j] = gf * (smj - target_j);
                        }
                    }
                    let ig = Array::from_flat(local_data, shape);
                    pred.accumulate_grad(&ig);
                }
            }
            OpType::SoftCrossEntropyLoss(red) => {
                // ∂loss/∂logit = (softmax - target_probs) * scale.
                // ∂loss/∂target = -log_softmax(logits) * scale.
                let logits = &node.inputs[0];
                let target = &node.inputs[1];
                let p = logits.data_ptr.read().unwrap();
                let (rows, cols) = (p.nrows(), p.ncols());
                let shape = p.shape.clone();
                let scale = red.scale(rows as f64);
                let upstream = grad.to_vec_f64();

                if logits.requires_grad {
                    let t = target.data_ptr.read().unwrap();
                    let local_data: Vec<f64> = p.with_slice_f64(|d| {
                        t.with_slice_f64(|td| {
                            let mut out = vec![0.0f64; d.len()];
                            out.par_chunks_mut(cols).enumerate().for_each(|(i, chunk)| {
                                let start = i * cols;
                                let row = &d[start..start + cols];
                                let max = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                                let exp_sum: f64 = row.iter().map(|&x| (x - max).exp()).sum();
                                let grad_scale = scale
                                    * if red.is_none() { upstream[i] } else { upstream[0] };
                                for j in 0..cols {
                                    let softmax = (d[start + j] - max).exp() / exp_sum;
                                    chunk[j] = (softmax - td[start + j]) * grad_scale;
                                }
                            });
                            out
                        })
                    });
                    drop(t);
                    logits.accumulate_grad(&Array::from_flat(local_data, shape.clone()));
                }

                if target.requires_grad {
                    let target_grad: Vec<f64> = p.with_slice_f64(|d| {
                        let mut out = vec![0.0f64; d.len()];
                        out.par_chunks_mut(cols).enumerate().for_each(|(i, chunk)| {
                            let start = i * cols;
                            let row = &d[start..start + cols];
                            let max = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                            let log_sum_exp = max
                                + row.iter().map(|&x| (x - max).exp()).sum::<f64>().ln();
                            let grad_scale = scale
                                * if red.is_none() { upstream[i] } else { upstream[0] };
                            for j in 0..cols {
                                chunk[j] = (log_sum_exp - d[start + j]) * grad_scale;
                            }
                        });
                        out
                    });
                    target.accumulate_grad(&Array::from_flat(target_grad, shape));
                }
                drop(p);
            }
            OpType::NllLoss { ref labels, ignore_index, ref weight, reduction } => {
                // sparse: ∂loss/∂logp[i,lbl] = factor_i * (-w) / divisor
                let pred = &node.inputs[0];
                if pred.requires_grad {
                    let d = pred.data_ptr.read().unwrap();
                    let (rows, cols) = (d.nrows(), d.ncols());
                    let shape = d.shape.clone();
                    drop(d);
                    let divisor = match reduction {
                        Reduction::Mean => {
                            if let Some(w) = weight {
                                labels.iter().map(|&l| if l == ignore_index { 0.0 } else { w[l as usize] })
                                    .sum::<f64>().max(1e-300)
                            } else {
                                labels.iter().filter(|&&l| l != ignore_index).count().max(1) as f64
                            }
                        }
                        _ => 1.0,
                    };
                    let gdata = grad.to_vec_f64();
                    let mut local_data = vec![0.0f64; rows * cols];
                    for (i, &lbl) in labels.iter().enumerate() {
                        if lbl == ignore_index {
                            continue;
                        }
                        let w = weight.as_ref().map_or(1.0, |wv| wv[lbl as usize]);
                        let gf = match reduction {
                            Reduction::None_ => gdata[i],
                            _ => gdata[0],
                        } * (-w / divisor);
                        local_data[i * cols + lbl as usize] = gf;
                    }
                    let ig = Array::from_flat(local_data, shape);
                    pred.accumulate_grad(&ig);
                }
            }
            OpType::KlDivLoss(divisor) => {
                // ∂loss/∂logq_i = -p_i / divisor (times upstream)
                let input = &node.inputs[0];
                let target = &node.inputs[1];
                if input.requires_grad {
                    let t = target.data_ptr.read().unwrap();
                    let local_grad = t.map_elements(|pi| -pi / divisor);
                    drop(t);
                    let ig = grad.mul_array_elementwise(&local_grad).unwrap();
                    input.accumulate_grad(&ig);
                }
                // ∂loss/∂p_i = (ln p_i - logq_i + 1) / divisor, taken as 0 at p_i = 0
                if target.requires_grad {
                    let q = input.data_ptr.read().unwrap();
                    let t = target.data_ptr.read().unwrap();
                    let data: Vec<f64> = q.with_slice_f64(|qd| {
                        t.with_slice_f64(|td| {
                            qd.iter().zip(td.iter()).map(|(&x, &p)| {
                                if p == 0.0 { 0.0 } else { (p.ln() - x + 1.0) / divisor }
                            }).collect()
                        })
                    });
                    let local_grad = Array::from_flat(data, t.shape.clone());
                    drop(q); drop(t);
                    target.accumulate_grad(&grad.mul_array_elementwise(&local_grad).unwrap());
                }
            }
            OpType::Transpose => {
                // d/dX sum(f(X.T)) = grad.T — materialize contiguous so
                // later in-place grad accumulation (stride-blind) is safe.
                let input = &node.inputs[0];
                if input.requires_grad {
                    let ig = grad.transpose_internal().to_contiguous();
                    input.accumulate_grad(&ig);
                }
            }
            OpType::Pow(e) => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let x = input.data_ptr.read().unwrap().clone();
                    let local = x.map_elements(move |v| if e == 0.0 { 0.0 } else { e * v.powf(e - 1.0) });
                    if let Ok(ig) = grad.mul_array_elementwise(&local) {
                        let ig = if x.is_f32() { ig.to_f32().unwrap_or(ig) } else { ig };
                        input.accumulate_grad(&ig);
                    }
                }
            }
            OpType::PowTensor => {
                let base = &node.inputs[0];
                let exponent = &node.inputs[1];
                let x = base.data();
                let e = exponent.data();
                if base.requires_grad {
                    let local = x
                        .broadcast_op(&e, |x, e| if e == 0.0 { 0.0 } else { e * x.powf(e - 1.0) }, "**")
                        .unwrap();
                    base.accumulate_grad(&grad.mul_array_elementwise(&local).unwrap());
                }
                if exponent.requires_grad {
                    let local = x
                        .broadcast_op(&e, |x, e| if x == 0.0 && e > 0.0 { 0.0 } else { x.powf(e) * x.ln() }, "**")
                        .unwrap();
                    exponent.accumulate_grad(&grad.mul_array_elementwise(&local).unwrap());
                }
            }
            OpType::RPow(base) => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let x = input.data_ptr.read().unwrap().clone();
                    let ln = base.ln();
                    let local = x.map_elements(move |v| ln * base.powf(v));
                    if let Ok(ig) = grad.mul_array_elementwise(&local) {
                        let ig = if x.is_f32() { ig.to_f32().unwrap_or(ig) } else { ig };
                        input.accumulate_grad(&ig);
                    }
                }
            }
            OpType::Reduce { kind, axis, .. } => {
                let input = &node.inputs[0];
                if input.requires_grad {
                    let _ = input.reduce_backward(&grad, kind, axis);
                }
            }
            OpType::Trace | OpType::Norm | OpType::Inv | OpType::Solve | OpType::Det | OpType::LogAbsDet | OpType::Cholesky => {
                self.linalg_backward(node, &grad);
            }
            OpType::Reshape => {
                // Shape-only backward: grad reshaped back to input shape.
                let input = &node.inputs[0];
                if input.requires_grad {
                    let in_shape: Vec<isize> =
                        input.data_ptr.read().unwrap().shape.iter().map(|&d| d as isize).collect();
                    let ig = grad.reshape(in_shape).unwrap().to_contiguous();
                    input.accumulate_grad(&ig);
                }
            }
            _ => {}
        }
    }

    fn accumulate_grad(&self, grad: &Array) {
        let self_shape = self.data_ptr.read().unwrap().shape.clone();
        let target_grad = if grad.shape != self_shape {
            Array::sum_to_shape(grad, &self_shape)
        } else {
            grad.clone()
        };
        // A gradient has its Tensor's dtype, whatever the other operand was.
        let dtype = if self.is_f32_data() { "float32" } else { "float64" };
        let target_grad = match target_grad.cast_numeric(dtype) {
            Ok(cast) => cast,
            Err(_) => target_grad,
        };
        let mut g = self.grad.lock().unwrap();
        if let Some(existing) = g.as_mut() {
            existing.add_assign_array(&target_grad).unwrap();
        } else {
            *g = Some(target_grad);
        }
    }
}

// ── Linear algebra autograd ────────────────────────────────────────────

impl Tensor {
    fn tracks_grad(&self) -> bool {
        self.requires_grad && is_grad_enabled_internal()
    }

    /// A float, or a recorded one-element Tensor when gradients are tracked.
    fn scalar_result(&self, py: Python<'_>, value: f64, op: OpType) -> PyResult<PyObject> {
        if self.tracks_grad() {
            let out = scalar_out(value, self.is_f32_data());
            Ok(self.record(out, op).into_pyobject(py)?.into_any().unbind())
        } else {
            Ok(value.into_pyobject(py)?.into_any().unbind())
        }
    }

    /// Accumulate a gradient computed in float64, cast back to this Tensor's dtype.
    fn accumulate_f64_grad(&self, grad: Array) {
        let grad = if self.is_f32_data() { grad.to_f32().unwrap_or(grad) } else { grad };
        self.accumulate_grad(&grad);
    }

    /// Report a gradient that does not exist (singular matrix) as NaN, never as zero.
    fn accumulate_nan_grad(&self) {
        let shape = self.data_ptr.read().unwrap().shape.clone();
        self.accumulate_f64_grad(Array::full_internal(&shape, f64::NAN));
    }

    /// Backward of the linear algebra operations.
    fn linalg_backward(&self, node: &GraphNode, grad: &Array) {
        let f64_copy = |a: &Array| Array::from_flat(a.to_vec_f64(), a.shape.clone());
        let g = f64_copy(grad);
        let a_tensor = &node.inputs[0];
        let a = f64_copy(&a_tensor.data());
        // Scalar-valued ops have a one-element output gradient.
        let g0 = g.to_vec_f64()[0];

        match node.op {
            OpType::Trace => {
                let (rows, cols) = (a.shape[0], a.shape[1]);
                let mut out = vec![0.0; rows * cols];
                for i in 0..rows.min(cols) {
                    out[i * cols + i] = g0;
                }
                a_tensor.accumulate_f64_grad(Array::from_flat(out, a.shape.clone()));
            }
            OpType::Norm => {
                let norm = a.norm_frobenius();
                // The norm is not differentiable at zero; use the zero subgradient.
                let scale = if norm == 0.0 { 0.0 } else { g0 / norm };
                a_tensor.accumulate_f64_grad(a.map_elements(|x| x * scale));
            }
            OpType::Inv => {
                // B = A^-1  =>  dA = -B^T G B^T
                let bt = f64_copy(&self.data()).transpose_internal();
                match bt.matmul_array(&g).and_then(|m| m.matmul_array(&bt)) {
                    Ok(m) => a_tensor.accumulate_f64_grad(f64_copy(&m).map_elements(|x| -x)),
                    Err(_) => a_tensor.accumulate_nan_grad(),
                }
            }
            OpType::Solve => {
                // A x = b  =>  db = A^-T G,  dA = -db x^T
                let b_tensor = &node.inputs[1];
                let db = match a.transpose_internal().solve_internal(&g) {
                    Ok(db) => db,
                    Err(_) => {
                        a_tensor.accumulate_nan_grad();
                        b_tensor.accumulate_nan_grad();
                        return;
                    }
                };
                if a_tensor.requires_grad {
                    let x = f64_copy(&self.data());
                    let n = a.shape[0] as isize;
                    let k = (x.len() / a.shape[0].max(1)) as isize;
                    let da = db
                        .reshape(vec![n, k])
                        .and_then(|d| d.matmul_array(&x.reshape(vec![n, k])?.transpose_internal()));
                    match da {
                        Ok(m) => a_tensor.accumulate_f64_grad(f64_copy(&m).map_elements(|v| -v)),
                        Err(_) => a_tensor.accumulate_nan_grad(),
                    }
                }
                if b_tensor.requires_grad {
                    b_tensor.accumulate_f64_grad(db);
                }
            }
            OpType::Det | OpType::LogAbsDet => {
                // d det = det(A) A^-T,  d log|det| = A^-T
                let scale = match node.op {
                    OpType::Det => g0 * self.data().to_vec_f64()[0],
                    _ => g0,
                };
                match a.inv_internal() {
                    Ok(inv) => {
                        let inv_t = f64_copy(&inv.transpose_internal());
                        a_tensor.accumulate_f64_grad(inv_t.map_elements(|x| x * scale));
                    }
                    Err(_) => a_tensor.accumulate_nan_grad(),
                }
            }
            OpType::Cholesky => {
                // A = L L^T  =>  S = L^-T Phi(L^T G) L^-1,  dA = (S + S^T) / 2
                // where Phi keeps the lower triangle and halves the diagonal.
                let l = f64_copy(&self.data());
                let n = l.shape[0];
                let linv = Array::from_flat(lower_triangular_inverse(&l.to_vec_f64(), n), vec![n, n]);
                let mut lower_g = g.to_vec_f64();
                for i in 0..n {
                    lower_g[i * n + i + 1..(i + 1) * n].fill(0.0);
                }
                let lower_g = Array::from_flat(lower_g, vec![n, n]);
                let s = l.transpose_internal().matmul_array(&lower_g).and_then(|m| {
                    let mut phi = f64_copy(&m).to_vec_f64();
                    for i in 0..n {
                        phi[i * n + i] *= 0.5;
                        phi[i * n + i + 1..(i + 1) * n].fill(0.0);
                    }
                    f64_copy(&linv.transpose_internal())
                        .matmul_array(&Array::from_flat(phi, vec![n, n]))?
                        .matmul_array(&linv)
                });
                match s {
                    Ok(s) => {
                        let s = s.to_vec_f64();
                        let sym = (0..n * n)
                            .map(|k| 0.5 * (s[k] + s[(k % n) * n + k / n]))
                            .collect();
                        a_tensor.accumulate_f64_grad(Array::from_flat(sym, vec![n, n]));
                    }
                    Err(_) => a_tensor.accumulate_nan_grad(),
                }
            }
            _ => {}
        }
    }
}

/// Inverse of a row-major lower-triangular matrix with a non-zero diagonal.
fn lower_triangular_inverse(l: &[f64], n: usize) -> Vec<f64> {
    let mut inv = vec![0.0; n * n];
    for col in 0..n {
        inv[col * n + col] = 1.0 / l[col * n + col];
        for row in col + 1..n {
            let sum: f64 = (col..row).map(|k| l[row * n + k] * inv[k * n + col]).sum();
            inv[row * n + col] = -sum / l[row * n + row];
        }
    }
    inv
}

/// `Array` methods that compute new values from the data. Reached through
/// `Tensor.__getattr__`, their results are not connected to the graph.
const DETACHING_ARRAY_METHODS: &[&str] = &[
    "acos", "add_array", "asin", "atan", "atan2_scalar", "avg_pool2d", "batch_norm",
    "broadcast_to", "cbrt", "cdist", "copy", "correlation_matrix", "cosh", "covariance",
    "cumprod", "cumsum", "diff", "distance", "div_array_elementwise", "dot", "dot_vec",
    "dropout", "elu", "exp2", "expand_dims", "expm1", "fma", "fract", "get_col", "get_row",
    "gram_matrix", "hardswish", "head", "hypot_scalar", "layer_norm", "lazy", "lerp_scalar",
    "log10", "log1p", "mT", "matmul_trans", "max_axis0", "max_axis1", "max_no_axis",
    "max_pool2d", "mean_axis0", "mean_axis1", "mean_no_axis", "median", "min_axis0",
    "min_axis1", "min_no_axis", "mish", "mul_array_elementwise", "nanmax", "nanmean",
    "nanmin", "nanprod", "nanstd", "nansum", "nanvar", "normalize", "pad", "percentile",
    "pow_scalar", "prod", "pseudo_inv", "ptp", "reverse", "selu", "slice_rows", "softmax_jvp",
    "softplus", "sinh", "sort", "sort_axis", "sort_desc", "sort_inplace", "squeeze",
    "standardize", "std_axis0", "std_axis1", "std_no_axis", "sub_array", "sum_all",
    "sum_axis0", "sum_axis1", "sum_range", "swapaxes", "tail", "take", "tan", "var_axis0",
    "var_axis1", "var_no_axis", "var_two_pass", "where_bool", "where_scalar",
];

// ── API aliases & quality-of-life helpers ──────────────────────────────

/// A one-element result array in the requested dtype.
fn scalar_out(v: f64, f32: bool) -> Array {
    let a = Array::from_flat(vec![v], vec![1]);
    if f32 {
        match a.to_f32() {
            Ok(x) => x,
            Err(_) => a,
        }
    } else {
        a
    }
}

/// Accept both numpy-style `axis=` and torch-style `dim=` for reductions.
fn merge_axis_dim(axis: Option<isize>, dim: Option<isize>) -> PyResult<Option<isize>> {
    match (axis, dim) {
        (Some(a), Some(d)) if a != d => Err(pyo3::exceptions::PyValueError::new_err(
            "specify only one of axis= or dim= (they are aliases)")),
        (Some(a), _) => Ok(Some(a)),
        (None, d) => Ok(d),
    }
}

impl Tensor {
    /// Wrap the result of an operation. Inside `no_grad()` results never
    /// require grad, so `backward()` on one raises instead of doing nothing.
    fn from_op(arr: Array, requires_grad: bool) -> Self {
        Tensor::from_array(arr, requires_grad && is_grad_enabled_internal())
    }

    /// Result of a single-input operation, linked into the graph when needed.
    fn record(&self, out: Array, op: OpType) -> Self {
        let mut res = Tensor::from_op(out, self.requires_grad);
        if res.requires_grad {
            res.node = Some(Arc::new(GraphNode::new(op, vec![self.clone()])));
        }
        res
    }

    fn version(&self) -> u64 {
        self.version.load(Ordering::SeqCst)
    }

    /// Call after writing to the data in place.
    pub(crate) fn bump_version(&self) {
        self.version.fetch_add(1, Ordering::SeqCst);
    }

    fn is_f32_data(&self) -> bool {
        self.data_ptr.read().unwrap().is_f32()
    }

    /// Wrap a reduction result: keep the input dtype and record the operation so that
    /// `backward()` flows through it. kind: 0 sum, 1 mean, 2 std, 3 var, 4 max, 5 min.
    fn finish_reduction(&self, res_data: Array, kind: u8, axis: Option<usize>, keepdims: bool) -> PyResult<Self> {
        let res_data = if self.is_f32_data() && !res_data.is_f32() { res_data.to_f32()? } else { res_data };
        let requires_grad = self.requires_grad;
        let mut res = Tensor::from_op(res_data, requires_grad);
        if is_grad_enabled_internal() && requires_grad {
            res.node = Some(Arc::new(GraphNode::new(OpType::Reduce { kind, axis, keepdims }, vec![self.clone()])));
        }
        Ok(res)
    }

    /// Reduction over one axis of an array with any number of dimensions.
    fn reduce_axis(&self, axis: isize, keepdims: bool, kind: u8) -> PyResult<Self> {
        let d = self.data_ptr.read().unwrap().clone();
        let ax = match resolve_axis(Some(axis), d.ndim())? {
            Some(a) => a,
            None => return Err(pyo3::exceptions::PyValueError::new_err("axis out of range")),
        };
        let out = reduce_nd_axis(&d, ax, keepdims, kind)?;
        // A 1-D input reduced over its only axis is a one-element Tensor, like the whole-array reductions.
        let out = if out.shape.is_empty() { out.reshape(vec![1])? } else { out };
        self.finish_reduction(out, kind, Some(ax), keepdims)
    }

    /// Backward of `Reduce`: the gradient of the reduced values, spread back over the input.
    ///
    /// The input is viewed as `outer x len x inner`, with `len` the reduced axis (or every element
    /// when `axis` is None); `grad` holds one value per `(outer, inner)` pair.
    fn reduce_backward(&self, grad: &Array, kind: u8, axis: Option<usize>) -> PyResult<()> {
        let x = self.data_ptr.read().unwrap().clone();
        let in_f32 = x.is_f32();
        let values = x.to_vec_f64();
        let (outer, len, inner) = match axis {
            Some(a) => (
                x.shape[..a].iter().product::<usize>(),
                x.shape[a],
                x.shape[a + 1..].iter().product::<usize>(),
            ),
            None => (1, values.len(), 1),
        };
        let g = grad.to_vec_f64();
        if g.len() != outer * inner || values.len() != outer * len * inner {
            return Err(pyo3::exceptions::PyValueError::new_err("reduction gradient has an unexpected shape"));
        }
        let nf = len as f64;
        let mut out = vec![0.0_f64; values.len()];
        for o in 0..outer {
            for i in 0..inner {
                let gv = g[o * inner + i];
                let at = |k: usize| o * len * inner + k * inner + i;
                match kind {
                    0 => (0..len).for_each(|k| out[at(k)] = gv),
                    1 => (0..len).for_each(|k| out[at(k)] = gv / nf),
                    2 | 3 => {
                        let mean = (0..len).map(|k| values[at(k)]).sum::<f64>() / nf;
                        let var = (0..len).map(|k| (values[at(k)] - mean).powi(2)).sum::<f64>() / (nf - 1.0);
                        for k in 0..len {
                            let centred = values[at(k)] - mean;
                            out[at(k)] = if kind == 3 {
                                gv * 2.0 * centred / (nf - 1.0)
                            } else if var > 0.0 {
                                gv * centred / ((nf - 1.0) * var.sqrt())
                            } else {
                                0.0 // a constant slice has a zero (sub)gradient
                            };
                        }
                    }
                    _ => {
                        // max / min: the gradient is shared equally between tied extreme values.
                        let pick = |a: f64, b: f64| if kind == 4 { a.max(b) } else { a.min(b) };
                        let init = if kind == 4 { f64::NEG_INFINITY } else { f64::INFINITY };
                        let extreme = (0..len).map(|k| values[at(k)]).fold(init, pick);
                        let ties = (0..len).filter(|&k| values[at(k)] == extreme).count().max(1) as f64;
                        for k in 0..len {
                            if values[at(k)] == extreme {
                                out[at(k)] = gv / ties;
                            }
                        }
                    }
                }
            }
        }
        let ig = Array::from_flat(out, x.shape.clone());
        let ig = if in_f32 { ig.to_f32()? } else { ig };
        self.accumulate_grad(&ig);
        Ok(())
    }

    /// Reshape a reduction result so the reduced axis stays as size 1
    /// (numpy/torch `keepdims=True`).
    fn apply_keepdims(&self, arr: Array, axis: Option<usize>, keepdims: bool) -> PyResult<Array> {
        if !keepdims {
            return Ok(arr);
        }
        let in_shape = self.data_ptr.read().unwrap().shape.clone();
        let target: Vec<usize> = match axis {
            Some(a) => in_shape.iter().enumerate().map(|(i, &s)| if i == a { 1 } else { s }).collect(),
            None => vec![1; in_shape.len()],
        };
        // reshape() rejects 0-size dims; empty results are rebuilt directly.
        if target.contains(&0) {
            return Ok(Array::from_flat(Vec::new(), target));
        }
        arr.reshape(target.iter().map(|&s| s as isize).collect())
    }
}

#[pymethods]
impl Tensor {
    /// Alias of `std_dev` (numpy-style name).
    #[pyo3(signature = (axis = None, dim = None, keepdims = false))]
    pub fn std(&self, _py: Python<'_>, axis: Option<isize>, dim: Option<isize>, keepdims: bool) -> PyResult<Self> {
        self.std_dev(_py, axis, dim, keepdims)
    }

    /// Alias of `variance` (numpy-style name).
    #[pyo3(signature = (axis = None, dim = None, keepdims = false))]
    pub fn var(&self, _py: Python<'_>, axis: Option<isize>, dim: Option<isize>, keepdims: bool) -> PyResult<Self> {
        self.variance(_py, axis, dim, keepdims)
    }

    /// Elementwise power with a scalar exponent (same as `**`).
    #[pyo3(name = "pow")]
    pub fn pow_scalar(&self, py: Python<'_>, exp: f64) -> PyResult<Self> {
        let e = pyo3::types::PyFloat::new(py, exp).into_any();
        let modulo = py.None().into_bound(py);
        self.__pow__(&e, &modulo)
    }

    /// Number of elements in the first dimension (numpy/torch `len`).
    pub fn __len__(&self) -> usize {
        let d = self.data_ptr.read().unwrap();
        d.shape.first().copied().unwrap_or(0)
    }

    /// Alias of `recip` (the name used by Array/Vector).
    pub fn reciprocal(&self) -> Self {
        let result = self.data_ptr.read().unwrap().recip();
        self.record(result, OpType::Pow(-1.0))
    }

    /// Alias of `abs` (the name used by Array/Vector).
    pub fn absolute(&self) -> Self {
        self.abs()
    }

    /// Alias of `sign`.
    pub fn signum(&self) -> Self {
        self.sign()
    }

    /// Alias of `reciprocal`.
    pub fn recip(&self) -> Self {
        self.reciprocal()
    }

    /// Full transpose: reverses all axes (numpy `.T` rule). Grad-tracked
    /// at any rank.
    #[getter]
    #[pyo3(name = "T")]
    pub fn get_t(&self) -> PyResult<Self> {
        let nd = self.data_ptr.read().unwrap().ndim();
        if nd <= 2 {
            return Ok(self.transpose());
        }
        let t = self.data_ptr.read().unwrap().transpose_full_internal();
        Ok(self.record(t, OpType::ReverseAxes))
    }
}
