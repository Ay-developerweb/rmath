# Tensor (class)

Autodiff-enabled array with forward and reverse mode automatic differentiation.

## Import

```python
import rmath as rm                # root
import rmath.array as ra         # module

rm.Tensor is ra.Tensor           # same class
```

## Example

```python
import rmath as rm

a = rm.Tensor(rm.Array([[1.0, 2.0], [3.0, 4.0]]), requires_grad=True)
b = rm.Tensor(rm.Array([[5.0, 6.0], [7.0, 8.0]]), requires_grad=True)

c = a.matmul(b)
loss = c.sum()
loss.backward()

print(a.grad)  # gradient w.r.t. a
print(b.grad)  # gradient w.r.t. b
```

## Construction

| Method | Signature | Description |
|--------|-----------|-------------|
| `__init__` | `(data, requires_grad=False)` | Wrap Array as Tensor |
| `from_array` | `(arr, requires_grad=False)` | Safe wrapper from existing Array |

```python
import rmath as rm

# from Array
t = rm.Tensor(rm.Array.rand(3, 3), requires_grad=True)

# zeros, ones, randn
t = rm.Tensor.zeros(3, 3)
t = rm.Tensor.ones(3, 3)
t = rm.Tensor.randn(4, 3)
```

## Attributes

| Attribute | Description |
|-----------|-------------|
| `data` | Underlying `Array` |
| `grad` | Gradient (None if not computed) |
| `requires_grad` | Whether this Tensor tracks gradients |
| `shape` | Dimensions |
| `ndim` | Number of dimensions |
| `dtype` | Data type |

## Autograd

| Method | Signature | Description |
|--------|-----------|-------------|
| `backward` | `() -> None` | Compute gradients via reverse-mode autodiff |
| `zero_grad` | `() -> None` | Set all gradients to zero |
| `requires_grad_` | `(flag) -> Tensor` | In-place toggle gradient tracking |

```python
import rmath as rm

a = rm.Tensor(rm.Array.randn(3, 3), requires_grad=True)
b = rm.Tensor(rm.Array.randn(3, 3), requires_grad=True)

loss = (a * b).sum()
loss.backward()      # compute gradients

print(a.grad)        # d(loss)/d(a)
print(b.grad)        # d(loss)/d(b)

a.zero_grad()        # reset gradients
```

## Arithmetic

`+` `-` `*` `/` (via `truediv`)

```python
a = rm.Tensor(rm.Array.rand(3, 3), requires_grad=True)
b = rm.Tensor(rm.Array.rand(3, 3), requires_grad=True)

c = a + b
c = a - b
c = a * b
c = a / b
```

## In-place Arithmetic

Modifies the Tensor in place — no new Tensor created, no gradient graph node.

```python
a = rm.Tensor(rm.Array.rand(3, 3), requires_grad=True)
b = rm.Tensor(rm.Array.rand(3, 3))

a.add_(b)    # a = a + b
a.sub_(b)    # a = a - b
a.mul_(b)    # a = a * b
a.div_(b)    # a = a / b
```

## Reductions

| Method | Returns | Description |
|--------|---------|-------------|
| `sum()` | `Tensor` | Sum all elements |
| `mean()` | `Tensor` | Mean of all elements |
| `max()` | `Tensor` | Max element |
| `min()` | `Tensor` | Min element |
| `std_dev()` | `Tensor` | Standard deviation |
| `variance()` | `Tensor` | Variance |

```python
a = rm.Tensor(rm.Array.rand(8, 3), requires_grad=True)
loss = a.sum()
loss.backward()
print(a.grad)  # ones(8, 3)
```

## Shape

| Method | Description |
|--------|-------------|
| `reshape(new_shape)` | Reshape |
| `t()` | Transpose |
| `transpose()` | Transpose the last two axes (Tensor autograd keeps matrix-transpose semantics; `Array.transpose()` reverses all axes) |

```python
import rmath as rm

a = rm.Tensor(rm.Array.rand(4, 3))
print(a.shape)          # (4, 3)

b = a.reshape([3, 4])
print(b.shape)          # (3, 4)

c = a.t()
print(c.shape)          # (3, 4)

d = a.transpose()
print(d.shape)          # (3, 4)
```

## Linear Algebra

On a gradient-tracking Tensor, these record the operation and work with `backward()`.
Otherwise they return the same plain values as `Array`.

| Method | Result when tracking |
|---|---|
| `trace()`, `det()`, `norm()`, `norm_frobenius()` | one-element `Tensor` |
| `inv()`, `cholesky()` | `Tensor` |
| `solve(b)` | `Tensor`; gradients flow to both `A` and `b` |
| `slogdet()` | `(sign, Tensor)` |

The gradient of `det` and `slogdet` at a singular matrix is `nan`.
`qr`, `svd` and `eigh` are not differentiable yet and raise
`NotImplementedError`; call `detach()` first.

```python
a = rm.Tensor([[4.0, 1.0], [1.0, 3.0]], requires_grad=True)
_, logdet = a.slogdet()
logdet.backward()
a.grad   # the transpose of the inverse of a
```

## Differentiable Loss Methods

These return a new `Tensor` — gradients flow through them.

| Method | Signature | Description |
|--------|-----------|-------------|
| `mse_loss` | `(target) -> Tensor` | Mean squared error |
| `mae_loss` | `(target) -> Tensor` | Mean absolute error |
| `huber_loss` | `(target, delta) -> Tensor` | Huber loss |
| `binary_cross_entropy` | `(target) -> Tensor` | Binary cross-entropy |
| `cross_entropy_loss` | `(labels) -> Tensor` | Cross-entropy from logits |

Accepts `Tensor`, `Array`, `Vector`, scalar, or Python list as `target`.

```python
import rmath as rm

pred = rm.Tensor(rm.Array.randn(8, 3), requires_grad=True)
target = rm.Tensor(rm.Array.randn(8, 3))

# all differentiable
loss1 = pred.mse_loss(target)
loss2 = pred.mae_loss(target)
loss3 = pred.huber_loss(target, 1.0)

# binary cross-entropy (sigmoid outputs)
pred_sig = pred.sigmoid()
loss4 = pred_sig.binary_cross_entropy(target.sigmoid())

# cross-entropy (raw logits)
labels = [0, 1, 2, 0, 1, 2, 0, 1]
loss5 = pred.cross_entropy_loss(labels)

# all support backward()
loss1.backward()
print(pred.grad)
```

## Differentiable Activations

All return a `Tensor` — gradients flow through them.

| Method | Description |
|--------|-------------|
| `relu()` | ReLU |
| `sigmoid()` | Sigmoid |
| `tanh()` | Tanh |
| `gelu()` | GELU |
| `swish()` | Swish |
| `leaky_relu(alpha)` | Leaky ReLU |
| `softmax()` | Softmax |
| `log_softmax()` | Log softmax |
| `exp()` | Exponential |
| `log()` | Natural log |
| `sqrt()` | Square root |
| `abs()` | Absolute value |
| `clamp(min, max)` | Clamp values |

```python
import rmath as rm

x = rm.Tensor(rm.Array([-2.0, -1.0, 0.0, 1.0, 2.0]), requires_grad=True)
y = x.relu().sum()
y.backward()
print(x.grad)  # [0, 0, 0, 1, 1]
```

### Additional element-wise ops

| Method | Signature | Description |
|--------|-----------|-------------|
| `clamp_min(min)` | `(min) -> Tensor` | Lower-bound clamp |
| `clamp_max(max)` | `(max) -> Tensor` | Upper-bound clamp |
| `rsqrt()` | `() -> Tensor` | Reciprocal square root (`1 / sqrt(x)`) |
| `logical_and(other)` | `(other) -> Tensor` | Elementwise AND (nonzero is true) |
| `logical_or(other)` | `(other) -> Tensor` | Elementwise OR |
| `logical_not()` | `() -> Tensor` | Elementwise NOT |
| `detach()` | `() -> Tensor` | Detach from the autograd graph |

```python
x = rm.Tensor(rm.Array([-1.0, 0.0, 4.0]), requires_grad=True)

print(x.clamp_min(0.0).to_list())   # [0.0, 0.0, 4.0]
print(x.clamp_max(1.0).to_list())   # [-1.0, 0.0, 1.0]
print(rm.Tensor(rm.Array([4.0])).rsqrt().to_list())  # [0.5]
print(x.logical_not().to_list())    # [0.0, 1.0, 0.0]

y = x * 2
print(y.detach().requires_grad)     # False
```

## Manual Backprop Example

```python
import rmath as rm

# Simple net: y = sigmoid(x @ W + b)
x = rm.Tensor(rm.Array.randn(32, 4))
W = rm.Tensor(rm.Array.randn(4, 3), requires_grad=True)
b = rm.Tensor(rm.Array.zeros(1, 3), requires_grad=True)

logits = x.matmul(W) + b
probs = logits.sigmoid()
loss = probs.mse_loss(rm.Tensor(rm.Array.randn(32, 3)))

loss.backward()

print(W.grad.shape)  # (4, 3)
print(b.grad.shape)  # (1, 3)
```

## Optimization Loop

```python
import rmath as rm
import rmath.nn.optim as optim

W = rm.Tensor(rm.Array.randn(4, 3), requires_grad=True)
b = rm.Tensor(rm.Array.zeros(1, 3), requires_grad=True)
opt = optim.Adam([W, b], lr=1e-3)

for epoch in range(100):
    x = rm.Tensor(rm.Array.randn(32, 4))
    target = rm.Tensor(rm.Array.randn(32, 3))

    pred = x.matmul(W) + b
    loss = pred.mse_loss(target)

    loss.backward()
    opt.step()
    opt.zero_grad()

print(f"final loss: {loss.item():.4f}")
```

## Conversion

| Method | Description |
|--------|-------------|
| `item()` | Scalar value (single-element Tensor) |
| `data` | Get underlying `Array` |
| `update_data(new_array)` | Replace underlying Array |
| `to_f32()` | Cast to f32 |
| `to_f64()` | Cast to f64 |

```python
loss = rm.Tensor(rm.Array([4.2]))
print(loss.item())  # 4.2 (Python float)

# replace data in place
t = rm.Tensor(rm.Array([1.0, 2.0, 3.0]))
t.update_data(rm.Array([10.0, 20.0, 30.0]))
print(t.data.to_list())  # [10.0, 20.0, 30.0]
```
