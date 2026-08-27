# rmath.nn

Neural network primitives — 10 functions.

```python
import rmath.nn as nn
```

## Activation Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `relu` | `(x) -> Array` | ReLU: max(0, x) |
| `leaky_relu` | `(x, alpha=0.01) -> Array` | Leaky ReLU |
| `sigmoid` | `(x) -> Array` | Sigmoid: 1 / (1 + e^(-x)) |
| `gelu` | `(x) -> Array` | Gaussian Error Linear Unit |
| `softmax` | `(x, axis=-1) -> Array` | Softmax normalization |

## Normalization

| Function | Signature | Description |
|----------|-----------|-------------|
| `batch_norm` | `(x, gamma, beta, eps=1e-5) -> Array` | Batch normalization |
| `layer_norm` | `(x, gamma, beta, eps=1e-5) -> Array` | Layer normalization |
| `dropout` | `(x, p=0.5, training=True) -> Array` | Dropout regularization |

## Loss Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `mse_loss` | `(pred, target) -> float` | Mean squared error |
| `cross_entropy_loss` | `(pred, target) -> float` | Cross-entropy loss |

## Submodule: rmath.nn.initializers

Weight initialization functions.

## Usage

```python
from rmath import Array
import rmath.nn as nn

# Activations
x = Array([-2.0, -1.0, 0.0, 1.0, 2.0])
print(nn.relu(x))         # [0.0, 0.0, 0.0, 1.0, 2.0]
print(nn.sigmoid(x))      # sigmoid values
print(nn.gelu(x))         # GELU values

# Softmax
logits = Array([1.0, 2.0, 3.0])
probs = nn.softmax(logits)  # sums to 1.0

# Loss
pred = Array([0.9, 0.1, 0.0])
target = Array([1.0, 0.0, 0.0])
loss = nn.cross_entropy_loss(pred, target)
```
