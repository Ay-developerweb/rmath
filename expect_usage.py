
### XOR data

import rmath as rm

# Inputs (4 samples, 2 features)
X = rm.Tensor([
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0],
])

# Targets (4 samples, 1 output)
y = rm.Tensor([
    [0.0],
    [1.0],
    [1.0],
    [0.0],
])


### 2-layer neural net (2 → 4 → 1)

# Model parameters
W1 = rm.Tensor.randn(2, 4, requires_grad=True)
b1 = rm.Tensor.zeros(1, 4, requires_grad=True)

W2 = rm.Tensor.randn(4, 1, requires_grad=True)
b2 = rm.Tensor.zeros(1, 1, requires_grad=True)

lr = 1.0
epochs = 20000


### Train loop (sigmoid + MSE loss)

def sigmoid(t):
    # If your rmath.sigmoid exists for Tensor, you can replace this.
    return (1.0 / (1.0 + (-t).exp()))

for epoch in range(epochs):
    # Forward
    z1 = X.matmul(W1).add(b1)          # (4,2) @ (2,4) -> (4,4)
    h1 = z1.relu()                      # hidden layer activation

    z2 = h1.matmul(W2).add(b2)         # (4,4) @ (4,1) -> (4,1)
    y_pred = sigmoid(z2)               # probabilities in (0,1)

    # Loss (MSE)
    diff = y_pred.sub(y)
    loss = (diff * diff).mean()

    # Backward
    loss.backward()

    # Gradient descent step (manual)
    with rm.no_grad():
        W1 = W1.sub(W1.grad.mul(lr))
        b1 = b1.sub(b1.grad.mul(lr))
        W2 = W2.sub(W2.grad.mul(lr))
        b2 = b2.sub(b2.grad.mul(lr))

        # Clear gradients for next step
        W1.grad = None
        b1.grad = None
        W2.grad = None
        b2.grad = None

    if epoch % 500 == 0:
        print(epoch, float(loss.data.to_flat_list()[0]))


### Check predictions

# Forward pass
z1 = X.matmul(W1).add(b1)
h1 = z1.relu()
z2 = h1.matmul(W2).add(b2)
y_pred = (1.0 / (1.0 + (-z2).exp()))

print("Predicted probabilities:", y_pred.data.to_flat_list())
print("Predicted classes:", [(1 if p > 0.5 else 0) for p in y_pred.data.to_flat_list()])
