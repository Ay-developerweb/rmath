# rmath.nn

Neural network building blocks: activations, loss functions, optimizers, and weight initialization.

```python
import rmath as rm
import rmath.nn.optim as optim

W = rm.Tensor(rm.Array.randn(4, 3), requires_grad=True)
b = rm.Tensor(rm.Array.zeros(3), requires_grad=True)
opt = optim.Adam([W, b], lr=1e-3)

x = rm.Tensor(rm.Array.randn(32, 4), requires_grad=False)
logits = x.matmul(W) + b

target = rm.Tensor(rm.Array.randn(32, 3), requires_grad=False)
loss = logits.mse_loss(target)
loss.backward()

opt.step()
opt.zero_grad()
```

## Optimizers

Access via `rmath.nn.optim` (PyTorch-style), `rmath.Adam` (shortcut), or `rmath.array.Adam` (original).

| Class | Signature | Description |
|-------|-----------|-------------|
| `SGD` | `(params, lr, momentum=0.0, weight_decay=0.0, nesterov=False)` | Stochastic Gradient Descent with optional momentum, Nesterov momentum and L2 weight decay |
| `Adam` | `(params, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, betas=None)` | Adam optimizer (`betas=(b1, b2)` is accepted as in PyTorch) |
| `AdamW` | `(params, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01, betas=None)` | Adam with decoupled weight decay |

Every optimizer exposes `lr` for reading and assignment, so it can be changed during training.

### Learning-rate schedulers

| Class | Signature | Schedule |
|-------|-----------|----------|
| `StepLR` | `(optimizer, step_size, gamma=0.1)` | multiply `lr` by `gamma` every `step_size` epochs |
| `ExponentialLR` | `(optimizer, gamma)` | multiply `lr` by `gamma` every epoch |
| `CosineAnnealingLR` | `(optimizer, t_max, eta_min=0.0)` | cosine decay from the starting `lr` to `eta_min` over `t_max` epochs |

Call `scheduler.step()` once per epoch, after `optimizer.step()`. `get_last_lr()` returns the current rate as a one-element list.

### Gradient clipping

`clip_grad_norm_(params, max_norm, norm_type=2.0)` rescales the gradients in place so their combined norm is at most `max_norm` and returns the norm before clipping; `clip_grad_value_(params, clip_value)` clamps every gradient element to `[-clip_value, clip_value]`. Both live in `rmath.nn.optim`. Call them after `loss.backward()` and before `optimizer.step()`.

```python
import rmath as rm
import rmath.nn.optim as optim

W = rm.Tensor(rm.Array.randn(2, 16), requires_grad=True)
b = rm.Tensor(rm.Array.zeros(16), requires_grad=True)

# Three equivalent ways:
opt = optim.Adam([W, b], lr=1e-3)    # canonical
opt = rm.Adam([W, b], lr=1e-3)       # shortcut
opt = rm.array.Adam([W, b], lr=1e-3) # original

x = rm.Tensor(rm.Array.randn(32, 2), requires_grad=False)
target = rm.Tensor(rm.Array.randn(32, 16), requires_grad=False)

for epoch in range(1000):
    pred = x.matmul(W) + b
    loss = pred.mse_loss(target)
    loss.backward()
    opt.step()
    opt.zero_grad()
```

| Method | Description |
|--------|-------------|
| `step()` | Apply one optimization step (update parameters in-place) |
| `zero_grad()` | Reset all parameter gradients to None |

## Activation Functions

Available on `Array` objects and as `rmath.nn` functions.

```python
import rmath as rm

x = rm.Array([-2.0, -1.0, 0.0, 1.0, 2.0])

print(rm.nn.relu(x))
print(rm.nn.sigmoid(x))
print(rm.nn.gelu(x))
print(rm.nn.leaky_relu(x, 0.01))

# As Array methods (same result)
print(x.relu())
print(x.sigmoid())
```

| Function | Signature | Description |
|----------|-----------|-------------|
| `relu` | `(a) -> Array` | ReLU: max(0, x) |
| `leaky_relu` | `(a, alpha=0.01) -> Array` | Leaky ReLU |
| `sigmoid` | `(a) -> Array` | Sigmoid: 1 / (1 + e^(-x)) |
| `gelu` | `(a) -> Array` | Gaussian Error Linear Unit |
| `softmax` | `(a) -> Array` | Softmax (sums to 1.0) |

## Loss Functions (Array)

Functional API on `Array`, returns a scalar `float`. For differentiable losses, see Tensor Losses.

```python
import rmath as rm

pred = rm.Array([0.9, 0.1, 0.8])
target = rm.Array([1.0, 0.0, 1.0])

print(rm.nn.mse_loss(pred, target))

# cross_entropy_loss takes (N, C) logits and N class labels
logits = rm.Array([[0.9, 0.1], [0.1, 0.8], [0.2, 0.7]])
print(rm.nn.cross_entropy_loss(logits, [1, 1, 0]))
```

| Function | Signature | Description |
|----------|-----------|-------------|
| `mse_loss` | `(a, target, reduction='mean') -> float` | Mean Squared Error |
| `cross_entropy_loss` | `(a, target, reduction='mean', ignore_index=..., weight=None) -> float` | Cross-Entropy |
| `l1_loss` | `(a, target, reduction="mean")` | Mean Absolute Error |
| `smooth_l1_loss` | `(a, target, beta=1.0, reduction="mean")` | Smooth L1 / Huber |
| `huber_loss` | `(a, target, delta=1.0, reduction="mean")` | Alias of `smooth_l1_loss` |
| `bce_with_logits_loss` | `(a, target, reduction="mean")` | BCE, numerically stable |
| `binary_cross_entropy_with_logits` | `(a, target, reduction="mean")` | Alias of the above |
| `kl_div` | `(a, target, reduction="batchmean")` | Kullback–Leibler divergence |
| `nll_loss` | `(a, labels, ignore_index=..., weight=None, reduction="mean")` | Negative log-likelihood |

::: warning These take `Array`, not `Vector`
Unlike most of rmath, the loss functions require `Array` or `Tensor`
arguments. Passing a `Vector` raises `TypeError: Expected Array or Tensor`.
:::

### l1_loss

```text
nn.l1_loss(a, target, reduction="mean") -> float | Array
```

Mean absolute error. `reduction` may be `"mean"`, `"sum"` or `"none"`
(`"none"` returns a per-element `Array`).

```python
import rmath.array as ra
import rmath.nn as nn

a = ra.Array([0.2, 0.7, 0.9, -0.3])
t = ra.Array([0.0, 1.0, 1.0,  0.0])
for red in ('none', 'sum', 'mean'):
    print(f'l1_loss reduction={red!r:8}', nn.l1_loss(a, t, reduction=red))
```

```
l1_loss reduction='none'   Array([0.2, 0.3, 0.1, 0.3], dtype=float64)
l1_loss reduction='sum'    0.8999999999999999
l1_loss reduction='mean'   0.22499999999999998
```

### smooth_l1_loss / huber_loss

```text
nn.smooth_l1_loss(a, target, beta=1.0, reduction="mean") -> float | Array
nn.huber_loss(a, target, delta=1.0, reduction="mean") -> float | Array
```

These are the **same function** — `huber_loss`'s `delta` plays
`smooth_l1_loss`'s `beta`. Both follow the **PyTorch** definition:

```
0.5 * e^2 / beta    when |e| < beta
|e| - 0.5 * beta    otherwise
```

```python
import rmath.array as ra
import rmath.nn as nn

a = ra.Array([0.2, 0.7, 0.9, -0.3])
t = ra.Array([0.0, 1.0, 1.0,  0.0])
print('smooth_l1_loss        ', nn.smooth_l1_loss(a, t))
print('huber_loss            ', nn.huber_loss(a, t))
```

```
smooth_l1_loss         0.028750000000000005
huber_loss             0.028750000000000005
```

### bce_with_logits_loss

```text
nn.bce_with_logits_loss(a, target, reduction="mean") -> float
```

Binary cross-entropy computed from **logits** (not probabilities), using the
log-sum-exp trick for numerical stability. `binary_cross_entropy_with_logits`
is an alias — both names return the same value.

```python
import rmath.array as ra
import rmath.nn as nn

a = ra.Array([0.2, 0.7, 0.9, -0.3])
t = ra.Array([0.0, 1.0, 1.0,  0.0])
print('bce_with_logits_loss            ', nn.bce_with_logits_loss(a, t))
print('binary_cross_entropy_with_logits', nn.binary_cross_entropy_with_logits(a, t))
```

```
bce_with_logits_loss             0.5242085093669161
binary_cross_entropy_with_logits 0.5242085093669161
```

### kl_div

```text
nn.kl_div(a, target, reduction="batchmean") -> float
```

Kullback–Leibler divergence. Note the default reduction is `"batchmean"`,
not `"mean"`.

```python
import rmath.array as ra
import rmath.nn as nn

a = ra.Array([0.2, 0.7, 0.9, -0.3])
t = ra.Array([0.0, 1.0, 1.0,  0.0])
print('kl_div', nn.kl_div(a, t))
```

```
kl_div -0.4
```

### nll_loss

```text
nn.nll_loss(a, labels, ignore_index=-100, weight=None, reduction="mean") -> float | Array
```

Negative log-likelihood.

::: danger Input must be log-probabilities
`nll_loss` expects **log-probabilities**, the output of `log_softmax` — not
raw logits. Passing raw logits returns a mathematically meaningless number
without any error. Use `cross_entropy_loss` if you have logits.
:::

`a` must be 2-D with shape `(N, C)`, and `labels` must be an **integer**
vector (`VectorInt`) of length `N`. `Array` has no integer dtype, so
`Array([...])` produces floats and will be rejected.

```python
import math
import rmath.array as ra
import rmath.vector as rv
import rmath.nn as nn

def log_softmax(row):
    m = max(row)
    shifted = [math.exp(x - m) for x in row]
    s = math.log(sum(shifted))
    return [x - m - s for x in row]

logits = [[-2.0, -1.0, 0.5], [-0.3, -3.0, 1.2]]
logp = ra.Array([log_softmax(r) for r in logits])
labels = rv.VectorInt([2, 0])

print('reduction=mean ', nn.nll_loss(logp, labels))
print('reduction=sum  ', nn.nll_loss(logp, labels, reduction='sum'))
print('reduction=none ', nn.nll_loss(logp, labels, reduction='none'))
print('ignore_index=0 ', nn.nll_loss(logp, labels, ignore_index=0))
```

```
reduction=mean  0.9899833167537221
reduction=sum   1.9799666335074442
reduction=none  Array([0.266368, 1.713599], dtype=float64)
ignore_index=0  0.26636789980713366
```

With `ignore_index=0` the second row is dropped, so only row 0 contributes.
Note `reduction="none"` returns **positive** per-element losses, consistent
with the `mean`/`sum` results.

## Differentiable Losses (Tensor)

Loss methods on `Tensor`, return a `Tensor` that participates in autograd.

```python
import rmath as rm
import rmath.nn.optim as optim

W = rm.Tensor(rm.Array.randn(4, 3), requires_grad=True)
x = rm.Tensor(rm.Array.randn(32, 4), requires_grad=False)
target = rm.Tensor(rm.Array.randn(32, 3), requires_grad=False)
opt = optim.Adam([W], lr=1e-3)

pred = x.matmul(W)
loss = pred.mse_loss(target)
loss.backward()
opt.step()
opt.zero_grad()

# Huber Loss
loss = pred.huber_loss(target, delta=1.0)

# MAE Loss
loss = pred.mae_loss(target)

# Binary Cross-Entropy
probs = pred.sigmoid()
loss = probs.binary_cross_entropy(target)

# Cross-Entropy from logits (one label per row of pred)
labels = [i % 3 for i in range(32)]
loss = pred.cross_entropy_loss(labels)
```

| Method | Signature | Returns | Description |
|--------|-----------|---------|-------------|
| `mse_loss` | `(target) -> Tensor` | Tensor (scalar) | Mean Squared Error |
| `mae_loss` | `(target) -> Tensor` | Tensor (scalar) | Mean Absolute Error |
| `huber_loss` | `(target, delta=1.0) -> Tensor` | Tensor (scalar) | Huber loss |
| `binary_cross_entropy` | `(target) -> Tensor` | Tensor (scalar) | Binary cross-entropy |
| `cross_entropy_loss` | `(labels) -> Tensor` | Tensor (scalar) | Cross-entropy from logits |

All Tensor loss methods accept `Tensor`, `Array`, `Vector`, scalar, or Python list as the target.

## Normalization

```python
import rmath as rm

x = rm.Array.rand(32, 64)

mean = rm.Vector.zeros(64)
var = rm.Vector.ones(64)
gamma = rm.Vector.ones(64)
beta = rm.Vector.zeros(64)
normed = rm.nn.batch_norm(x, mean, var, gamma, beta)

normed = rm.nn.layer_norm(x, 1e-5)
dropped = rm.nn.dropout(x, 0.5)
```

| Function | Signature | Description |
|----------|-----------|-------------|
| `batch_norm` | `(a, mu, sigma, gamma, beta) -> Array` | Batch normalization |
| `layer_norm` | `(a, eps=1e-05) -> Array` | Layer normalization |
| `dropout` | `(a, p) -> Array` | Dropout regularization |

## Weight Initializers

Access via `rmath.nn.initializers`.

```python
import rmath as rm

W = rm.nn.initializers.glorot_uniform(64, 32)
W = rm.nn.initializers.he_normal(128, 64)
```

| Function | Signature | Description |
|----------|-----------|-------------|
| `glorot_uniform` | `(*shape) -> Array` | Glorot uniform (Xavier) |
| `glorot_normal` | `(*shape) -> Array` | Glorot normal (Xavier) |
| `he_uniform` | `(*shape) -> Array` | He uniform (Kaiming) |
| `he_normal` | `(*shape) -> Array` | He normal (Kaiming) |

---

## Full Example: XOR

2-layer net (2 → 4 → 1) solving XOR with manual backprop:

```python
import rmath as rm
import rmath.array as ra

# Pin the initial weights — without this the outcome varies per run and
# training can stall (e.g. seed=1 fails to learn XOR).
ra.manual_seed(42)

# Data
X = rm.Tensor([
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0],
])
y = rm.Tensor([
    [0.0],
    [1.0],
    [1.0],
    [0.0],
])

# Model (2 → 4 → 1)
W1 = rm.Tensor.randn(2, 4, requires_grad=True)
b1 = rm.Tensor.zeros(1, 4, requires_grad=True)
W2 = rm.Tensor.randn(4, 1, requires_grad=True)
b2 = rm.Tensor.zeros(1, 1, requires_grad=True)

lr = 1.0

for epoch in range(20000):
    # Forward
    h1 = X.matmul(W1).add(b1).relu()
    y_pred = h1.matmul(W2).add(b2).sigmoid()

    # Loss
    loss = y_pred.mse_loss(y)

    # Backward
    loss.backward()

    # Update
    with rm.no_grad():
        W1 -= W1.grad * lr
        b1 -= b1.grad * lr
        W2 -= W2.grad * lr
        b2 -= b2.grad * lr
        W1.grad = None
        b1.grad = None
        W2.grad = None
        b2.grad = None

# Predictions
h1 = X.matmul(W1).add(b1).relu()
probs = h1.matmul(W2).add(b2).sigmoid()
print("Probabilities:", probs.data.to_flat_list())
print("Classes:", [1 if p > 0.5 else 0 for p in probs.data.to_flat_list()])
# Probabilities: [0.0036522374508186745, 0.9973201996167744, 0.9916261841095831, 0.0031954845878343317]
# Classes: [0, 1, 1, 0]
```

---

## Full Example: 8-bit Parity

3-layer net (8 → 16 → 16 → 1) solving 8-bit parity with SGD + momentum. All 256 patterns, zero numpy.

```python
import rmath as rm
import time

start = time.time()

# Generate all 256 8-bit patterns
n = rm.VectorInt.range(0, 256)
cols = []
for i in range(8):
    col = ((n >> (7 - i)) & 1).to_f64()
    cols.append(col.to_list())

X_raw = []
for row_idx in range(256):
    X_raw.append([cols[col_idx][row_idx] for col_idx in range(8)])

X_arr = rm.Array(X_raw)

total = cols[0]
for c in cols[1:]:
    total = [t + ci for t, ci in zip(total, c)]
y_arr = rm.Array([[t % 2.0] for t in total])

X = rm.Tensor(X_arr, requires_grad=False)
y = rm.Tensor(y_arr, requires_grad=False)

# Model: 8 -> 16 -> 16 -> 1
W1 = rm.Tensor(rm.nn.initializers.he_uniform(8, 16, seed=1), requires_grad=True)
b1 = rm.Tensor(rm.Array.zeros_nd((1, 16)), requires_grad=True)
W2 = rm.Tensor(rm.nn.initializers.he_uniform(16, 16, seed=2), requires_grad=True)
b2 = rm.Tensor(rm.Array.zeros_nd((1, 16)), requires_grad=True)
W3 = rm.Tensor(rm.nn.initializers.glorot_uniform(16, 1, seed=3), requires_grad=True)
b3 = rm.Tensor(rm.Array.zeros_nd((1, 1)), requires_grad=True)

def forward(x):
    z1 = x @ W1 + b1
    a1 = z1.relu()
    z2 = a1 @ W2 + b2
    a2 = z2.relu()
    z3 = a2 @ W3 + b3
    return z3.sigmoid()

# SGD + momentum
lr = 0.05
epochs = 5000
momentum = 0.9

vw1 = rm.Array.zeros_nd(W1.data.shape)
vb1 = rm.Array.zeros_nd(b1.data.shape)
vw2 = rm.Array.zeros_nd(W2.data.shape)
vb2 = rm.Array.zeros_nd(b2.data.shape)
vw3 = rm.Array.zeros_nd(W3.data.shape)
vb3 = rm.Array.zeros_nd(b3.data.shape)

for epoch in range(epochs):
    y_pred = forward(X)
    diff = y_pred - y
    loss = (diff * diff).mean()
    loss.backward()

    vw1 = vw1 * momentum + W1.grad * lr
    W1.update_data(W1.data - vw1); W1.zero_grad()
    vb1 = vb1 * momentum + b1.grad * lr
    b1.update_data(b1.data - vb1); b1.zero_grad()
    vw2 = vw2 * momentum + W2.grad * lr
    W2.update_data(W2.data - vw2); W2.zero_grad()
    vb2 = vb2 * momentum + b2.grad * lr
    b2.update_data(b2.data - vb2); b2.zero_grad()
    vw3 = vw3 * momentum + W3.grad * lr
    W3.update_data(W3.data - vw3); W3.zero_grad()
    vb3 = vb3 * momentum + b3.grad * lr
    b3.update_data(b3.data - vb3); b3.zero_grad()

elapsed = time.time() - start

y_pred = forward(X)
pred_data = y_pred.data.to_list()
correct = sum(
    1 for i in range(256)
    if (pred_data[i][0] >= 0.5) == (y_arr[i].to_list()[0] >= 0.5)
)

print(f"Accuracy: {correct}/256 ({correct/256*100:.1f}%)")
print(f"Time: {elapsed:.2f}s")
# Accuracy: 256/256 (100.0%)
# Time: ~3-5s
```
