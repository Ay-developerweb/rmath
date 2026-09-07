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
| `SGD` | `(params, lr, momentum=0.0)` | Stochastic Gradient Descent with optional momentum |
| `Adam` | `(params, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8)` | Adam optimizer |

```python
import rmath as rm
import rmath.nn.optim as optim

W = rm.Tensor(rm.Array.randn(2, 16), requires_grad=True)
b = rm.Tensor(rm.Array.zeros(16), requires_grad=True)

# Three equivalent ways:
opt = optim.Adam([W, b], lr=1e-3)    # canonical
opt = rm.Adam([W, b], lr=1e-3)       # shortcut
opt = rm.array.Adam([W, b], lr=1e-3) # original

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
| `relu` | `(x) -> Array` | ReLU: max(0, x) |
| `leaky_relu` | `(x, alpha=0.01) -> Array` | Leaky ReLU |
| `sigmoid` | `(x) -> Array` | Sigmoid: 1 / (1 + e^(-x)) |
| `gelu` | `(x) -> Array` | Gaussian Error Linear Unit |
| `softmax` | `(x) -> Array` | Softmax (sums to 1.0) |

## Loss Functions (Array)

Functional API on `Array`, returns a scalar `float`. For differentiable losses, see Tensor Losses.

```python
import rmath as rm

pred = rm.Array([0.9, 0.1, 0.8])
target = rm.Array([1.0, 0.0, 1.0])

print(rm.nn.mse_loss(pred, target))
print(rm.nn.cross_entropy_loss(pred, [0, 1, 0]))
```

| Function | Signature | Description |
|----------|-----------|-------------|
| `mse_loss` | `(pred, target) -> float` | Mean Squared Error |
| `cross_entropy_loss` | `(pred, labels) -> float` | Cross-Entropy |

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

# Cross-Entropy from logits
labels = [0, 2, 1, 1]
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

x = rm.Array.random((32, 64))

mean = rm.Vector.zeros(64)
var = rm.Vector.ones(64)
gamma = rm.Vector.ones(64)
beta = rm.Vector.zeros(64)
normed = rm.nn.batch_norm(x, mean, var, gamma, beta)

normed = rm.nn.layer_norm(x)
dropped = rm.nn.dropout(x, p=0.5)
```

| Function | Signature | Description |
|----------|-----------|-------------|
| `batch_norm` | `(x, mu, sigma, gamma, beta) -> Array` | Batch normalization |
| `layer_norm` | `(x, eps=1e-5) -> Array` | Layer normalization |
| `dropout` | `(x, p=0.5) -> Array` | Dropout regularization |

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
